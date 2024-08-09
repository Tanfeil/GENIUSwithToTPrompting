"""
This script is the main entry point for optimizing text generation using a language model (LLM) with various prompt templates.
It initializes and configures the LLM, sets up prompt templates based on user input, and uses the ToTOptimizer to find the
best configuration for text generation.

Imports:
- `sys` for system-specific parameters and functions.
- `ArgumentParser`, `MetavarTypeHelpFormatter` from `argparse` for command-line argument parsing.
- `ChatPromptTemplate` from `langchain_core.prompts` for managing prompt templates.
- Functions from `llm`, `training.retina_mnist_training`, and `optimizer.tot_optimization` for LLM setup, model training,
  and optimization.
- Various prompt templates from `prompts.evaluation`, `prompts.modification`, and `prompts.generation` for different stages of
  text generation and evaluation.

Functions:
- `example_use_llm`: Provides an example of how to use the Ollama LLM with a chat template to generate responses.
"""
import random
import sys
from argparse import ArgumentParser, MetavarTypeHelpFormatter
from pathlib import Path

import numpy as np
import torch
from langchain_core.prompts import ChatPromptTemplate  # requires python >=3.9
from torch.utils.data import DataLoader

from dataset.datasets import load_dataset
from llm import init_ollama, generate_llm_response
from optimizer.tot_optimization import ToTOptimizer
from prompts.evaluation import evaluation_prompt_restricted, evaluation_prompt_unrestricted, \
    continuous_evaluation_prompt_restricted, continuous_evaluation_prompt_unrestricted
from prompts.generation import generation_prompt_template1, generation_prompt_template2
from prompts.modification import modification_prompt_template_restricted, modification_prompt_template_unrestricted, \
    modification_prompt_template_operators
from prompts.repair import repair_evaluation_prompt_unrestricted, repair_evaluation_prompt_restricted
from training.retina_mnist_training import train_model_with_fidelities, train_model


def example_use_llm():
    """
    Demonstrates how to use the Ollama language model (LLM) with a defined chat template to generate responses.

    This function sets up a simple prompt template, initializes the LLM,
    and generates responses based on the provided inputs.
    It serves as an example of how to integrate and use the LLM in a practical scenario.

    Example usage:
        - Defines a prompt template with a system message and user prompt.
        - Initializes the LLM with default parameters.
        - Generates and prints responses for different topics.
    """
    # define a prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant"),
        ("user", "tell me a joke about {topic}")
    ])

    # initialize the llm
    llm = init_ollama()

    # define the prompt inputs
    prompt_inputs = [
        {"topic": "chickens"},
        {"topic": "penguins"},
    ]

    # generate responses
    responses = generate_llm_response(prompt_inputs, prompt_template, llm)
    print(responses)


if __name__ == "__main__":
    argparser = ArgumentParser(
        prog='main',
        formatter_class=MetavarTypeHelpFormatter
    )
    argparser.add_argument("--llm", type=str, default="mistral", help="Language model to use.")
    argparser.add_argument(
        "--temperature", type=float, default=None,
        help="""Temperature value to control randomness in text generation. Lower values make the output more
         deterministic, while higher values increase diversity."""
    )
    argparser.add_argument(
        "--top_k", type=int, default=None,
        help="""Limits the number of words considered to the top-k most probable ones. Higher values allow more
         diversity, while lower values make predictions more conservative."""
    )
    argparser.add_argument(
        "--top_p", type=float, default=None,
        help="""Nucleus sampling: limits the selection to the top-p cumulative probabilities. Values between 0 and 1,
         with smaller values being more conservative and larger values allowing more diversity."""
    )
    argparser.add_argument(
        "--num_ctx", type=int, default=None,
        help="Number of tokens in the context window that the model can process at once."
    )
    argparser.add_argument(
        "--num_predict", type=int, default=None,
        help="Number of tokens the model should generate."
    )
    argparser.add_argument(
        "-g", "--generation_prompt", type=str, choices=["specific_persona", "general_persona"],
        default="general_persona", help="Input prompt that defines the starting text for generation."
    )
    argparser.add_argument(
        "-e", "--evaluation_prompt", type=str, choices=["restricted", "unrestricted"],
        default="unrestricted", help="Prompt for the evaluation of the generated texts."
    )
    argparser.add_argument(
        "-m", "--modification_prompt", type=str,
        choices=["restricted", "unrestricted", "operator_modifications"], default="unrestricted",
        help="Prompt that encourages modifications to the initially generated texts."
    )
    argparser.add_argument(
        "-f", "--fidelity_type", type=str, default="epochs", choices=["epochs", "batch_size", "dataset_size"],
        help="Type of fidelity evaluation, e.g., 'epochs' for the number of training runs."
    )
    argparser.add_argument(
        "--fidelity_levels", type=str, default=None,
        help="Specifies different fidelity levels, e.g., as comma-separated values. Need to be at least two."
    )
    argparser.add_argument(
        "--population_sizes", type=str, default=None,
        help="""Specifies different population sizes for evaluation, e.g., as comma-separated values. Need to be at
         least two."""
    )
    argparser.add_argument(
        "--candidates_to_generate", type=str, default=None,
        help="Number of candidate texts to generate, e.g., as comma-separated values. Need to be at least two."
    )
    argparser.add_argument(
        "--num_parents_to_use", type=int, default=3,
        help="Number of parents to use for generating new candidates."
    )
    argparser.add_argument(
        "--ablation", type=str, default=None, choices=["no_ranking"],
        help="""Choose an ablation for ablation studies.If you choose no_ranking, ranking and filtering is removed.
             Therefore only candidates_to_generate[0] has an effect. Other indices are ignored"""
    )
    argparser.add_argument(
        "--val_split", type=int, default=0, help="""Choose how many samples should be moved from the training data
         set to the validation data set."""
    )
    argparser.add_argument(
        "--early_stopping_type", type=str, default="val_acc", choices=["val_acc", "val_loss"],
        help="""Choose whether the early stopping should be based on which metric."""
    )
    argparser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = argparser.parse_args()

    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)
    random.seed(seed)

    llm_params = {
        "model": args.llm,
    }
    if args.temperature is not None:
        llm_params["temperature"] = args.temperature
    if args.top_k is not None:
        llm_params["top_k"] = args.top_k
    if args.top_p is not None:
        llm_params["top_p"] = args.top_p
    if args.num_ctx is not None:
        llm_params["num_ctx"] = args.num_ctx
    if args.num_predict is not None:
        llm_params["num_predict"] = args.num_predict

    # initialize the prompt templates
    if args.generation_prompt == "specific_persona":
        generation_prompt_template = generation_prompt_template1
    else:
        generation_prompt_template = generation_prompt_template2

    if args.evaluation_prompt == "restricted":
        initial_evaluation_prompt_template = evaluation_prompt_restricted
        continous_evaluation_prompt_template = continuous_evaluation_prompt_restricted
        evaluation_repair_template = repair_evaluation_prompt_restricted
    else:
        initial_evaluation_prompt_template = evaluation_prompt_unrestricted
        continous_evaluation_prompt_template = continuous_evaluation_prompt_unrestricted
        evaluation_repair_template = repair_evaluation_prompt_unrestricted

    if args.modification_prompt == "restricted":
        modification_prompt_template = modification_prompt_template_restricted
    elif args.modification_prompt == "unrestricted":
        modification_prompt_template = modification_prompt_template_unrestricted
    elif args.modification_prompt == "operator_modifications":
        modification_prompt_template = modification_prompt_template_operators
    else:
        sys.exit("Invalid modification prompt type")

    optional_args = {}
    if args.fidelity_levels is not None:
        optional_args["fidelity_levels"] = tuple(map(int, args.fidelity_levels.split(",")))
    if args.population_sizes is not None:
        optional_args["population_sizes"] = tuple(map(int, args.population_sizes.split(",")))
    if args.candidates_to_generate is not None:
        optional_args["candidates_to_generate"] = tuple(map(int, args.candidates_to_generate.split(",")))

    optimizer = ToTOptimizer(
        llm_params=llm_params,
        generation_prompt_template=generation_prompt_template,
        initial_evaluation_prompt_template=initial_evaluation_prompt_template,
        initial_evaluation_prompt_type=args.evaluation_prompt,
        modification_prompt_template=modification_prompt_template,
        modification_prompt_type="change_operators" if args.modification_prompt == "operator_modifications" else "full_config",
        continous_evaluation_prompt_template=continous_evaluation_prompt_template,
        continous_evaluation_prompt_type=args.evaluation_prompt,
        evaluation_repair_template=evaluation_repair_template,
        num_parents_to_use=args.num_parents_to_use,
        problem=train_model_with_fidelities,
        seed=args.seed,
        val_split=args.val_split,
        **optional_args
    )

    if args.ablation is None:
        optimizer.optimize()
    elif args.ablation == "no_ranking":
        optimizer.optimize_without_ranking()

    print(optimizer.best_configuration)

    model = optimizer.best_configuration.create_pytorch_model(input_size=(28, 28))
    model_optimizer = optimizer.best_configuration.create_optimizer(model)

    i, b, train_set, val_set, test_set = load_dataset(Path("./data"), "retinamnist")

    # train the model using the best configuration
    model, val_acc, train_acc = train_model(model, model_optimizer, train_set, val_set, 20, return_best_model=True,
                                            early_stopping_type=args.early_stopping_type)

    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    # Validation
    model.eval()
    test_acc = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to("cpu"), labels.to("cpu")

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            test_acc += (predicted == labels.squeeze()).sum().item()
    test_acc = test_acc / len(test_set)

    print(f"Best configuration: {optimizer.best_configuration}")
    print(f"Training accuracy: {train_acc}")
    print(f"Validation accuracy: {val_acc}")
    print(f"Test accuracy: {test_acc}")

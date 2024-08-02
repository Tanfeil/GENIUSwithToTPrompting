import sys
from argparse import ArgumentParser, MetavarTypeHelpFormatter

from langchain_core.prompts import ChatPromptTemplate #requires python >=3.9

from llm import init_ollama, generate_llm_response
from retina_mnist_training import train_model
from optimizer.tot_optimization import ToTOptimizer

from prompts.evaluation import evaluation_prompt_restricted, evaluation_prompt_unrestricted, \
    continuous_evaluation_prompt_restricted, continuous_evaluation_prompt_unrestricted
from prompts.modification import modification_prompt_template_restricted, modification_prompt_template_unrestricted, \
    modification_prompt_template_operators
from prompts.generation import generation_prompt_template1, generation_prompt_template2


def example_use_llm():
    """
    This is an example of how to use the ollama llm with a chat template.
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
    argparser.add_argument(
        "--temperature", type=float, default=None,
        help="Temperature value to control randomness in text generation. Lower values make the output more deterministic, while higher values increase diversity."
    )
    argparser.add_argument(
        "--top_k", type=int, default=None,
        help="Limits the number of words considered to the top-k most probable ones. Higher values allow more diversity, while lower values make predictions more conservative."
    )
    argparser.add_argument(
        "--top_p", type=float, default=None,
        help="Nucleus sampling: limits the selection to the top-p cumulative probabilities. Values between 0 and 1, with smaller values being more conservative and larger values allowing more diversity."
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
        "-g", "--generation_prompt", type=str, required=True, choices=["specific_persona", "general_persona"],
        default="general_persona", help="Input prompt that defines the starting text for generation."
    )
    argparser.add_argument(
        "-i", "--initial_evaluation_prompt", type=str, required=True, choices=["restricted", "unrestricted"],
        default="unrestricted", help="Prompt for the initial evaluation of the generated texts."
    )
    argparser.add_argument(
        "-m", "--modification_prompt", type=str, required=True,
        choices=["restricted", "unrestricted", "operator_modifications"], default="unrestricted",
        help="Prompt that encourages modifications to the initially generated texts."
    )
    argparser.add_argument(
        "-c", "--continous_evaluation_prompt", type=str, required=True, default="unrestricted",
        help="Prompt for continuous evaluation of the modified texts.", choices=["restricted", "unrestricted"]
    )
    argparser.add_argument(
        "-f", "--fidelity_type", type=str, default="epochs", choices=["epochs", "batch_size", "dataset_size"],
        help="Type of fidelity evaluation, e.g., 'epochs' for the number of training runs."
    )
    argparser.add_argument(
        "--fidelity_levels", type=str, default=None,
        help="Specifies different fidelity levels, e.g., as comma-separated values."
    )
    argparser.add_argument(
        "--population_sizes", type=str, default=None,
        help="Specifies different population sizes for evaluation, e.g., as comma-separated values."
    )
    argparser.add_argument(
        "--candidates_to_generate", type=str, default=None,
        help="Number of candidate texts to generate, e.g., as comma-separated values."
    )
    args = argparser.parse_args()

    llm_params = {}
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

    if args.initial_evaluation_prompt == "restricted":
        initial_evaluation_prompt_template = evaluation_prompt_restricted
    else:
        initial_evaluation_prompt_template = evaluation_prompt_unrestricted

    if args.modification_prompt == "restricted":
        modification_prompt_template = modification_prompt_template_restricted
    elif args.modification_prompt == "unrestricted":
        modification_prompt_template = modification_prompt_template_unrestricted
    elif args.modification_prompt == "operator_modifications":
        modification_prompt_template = modification_prompt_template_operators
    else:
        sys.exit("Invalid modification prompt type")

    if args.continous_evaluation_prompt == "restricted":
        continous_evaluation_prompt_template = continuous_evaluation_prompt_restricted
    else:
        continous_evaluation_prompt_template = continuous_evaluation_prompt_unrestricted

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
        initial_evaluation_prompt_type=args.initial_evaluation_prompt,
        modification_prompt_template=modification_prompt_template,
        modification_prompt_type="change_operators" if args.modification_prompt == "operator_modifications" else "full_config",
        continous_evaluation_prompt_template=continous_evaluation_prompt_template,
        continous_evaluation_prompt_type=args.continous_evaluation_prompt,
        problem=train_model,
        **optional_args
    )

    optimizer.optimize()

    print(optimizer.best_configuration)

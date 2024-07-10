from langchain_core.prompts import ChatPromptTemplate

from llm import init_ollama, generate_llm_response
from tot_optimization import ToTOptimizer
from argparse import ArgumentParser
from retina_mnist_training import train_model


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
    argparser = ArgumentParser()
    argparser.add_argument("--temperature", type=float, default=None)
    argparser.add_argument("--top_k", type=int, default=None)
    argparser.add_argument("--top_p", type=float, default=None)
    argparser.add_argument("--num_ctx", type=int, default=None)
    argparser.add_argument("--num_predict", type=int, default=None)
    argparser.add_argument("--generation_prompt", type=str, required=True)
    argparser.add_argument("--initial_evaluation_prompt", type=str, required=True)
    argparser.add_argument("--modification_prompt", type=str, required=True)
    argparser.add_argument("--continous_evaluation_prompt", type=str, required=True)
    argparser.add_argument("--fidelity_type", type=str, default="epochs")
    argparser.add_argument("--fidelity_levels", type=str, default=None)
    argparser.add_argument("--population_sizes", type=str, default=None)
    argparser.add_argument("--candidates_to_generate", type=str, default=None)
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
    generation_prompt_template = ...
    initial_evaluation_prompt_template = ...
    modification_prompt_template = ...
    continous_evaluation_prompt_template = ...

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
        modification_prompt_template=modification_prompt_template,
        continous_evaluation_prompt_template=continous_evaluation_prompt_template,
        problem=train_model,
        **optional_args
    )

    optimizer.optimize()

    print(optimizer.best_configuration)

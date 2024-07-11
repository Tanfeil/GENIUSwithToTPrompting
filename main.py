from langchain_core.prompts import ChatPromptTemplate #requires python >=3.9

from llm import init_ollama, generate_llm_response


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
    example_use_llm()

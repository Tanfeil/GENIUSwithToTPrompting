# this file contains the code to access the LLM with is a ChatModel from langchain using the adapter for Ollama
# instructions for the setup can be found in the readme
import json
import re
from typing import List, Dict

from langchain_community.chat_models.ollama import ChatOllama
from langchain_core.output_parsers.json import JsonOutputParser
from langchain_core.output_parsers.list import NumberedListOutputParser
from langchain_core.prompts import ChatPromptTemplate
from utils.helpers import function_calls_to_str
from parsers import OperatorParser


def init_ollama(
        model: str = "llama3.1",
        temperature: float = 0,
        top_k: int = 40,
        top_p: float = 0.9,
        num_ctx: int = 8192,
        num_predict: int = -1,
) -> ChatOllama:
    return ChatOllama(
        model=model,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )


def generate_llm_response(prompt_inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                          chat_model: ChatOllama, parser: JsonOutputParser = None) -> List[str]:
    prompts = prompt_template.batch(prompt_inputs)
    responses = chat_model.batch(prompts)
    if parser is not None:
        responses = parser.batch(responses)
    return [response.content for response in responses]


def generate_chained_llm_response(prompt_inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                                  chat_model: ChatOllama, parser: JsonOutputParser | OperatorParser) -> List[
    dict]:
    """
    Generates the responses where the previous responses are inputted to the next prompt as "history" field.

    :param prompt_inputs (List[Dict[str, str]]): List of prompt inputs
    :param prompt_template (ChatPromptTemplate): Prompt template
    :param chat_model (ChatOllama): Chat model
    :param parser (JsonOutputParser): Output parser
    """
    responses = []
    history = ""
    for prompt_input in prompt_inputs:
        prompt_input["history"] = history
        prompt = prompt_template.invoke(prompt_input)
        response = chat_model.invoke(prompt)

        # either parse the response directly or try to remove comments from the json block
        if isinstance(parser, JsonOutputParser):
            response = remove_comments_in_json(response.content)
            response = parser.invoke(response)
            history += json.dumps(response) + "\n\n"
        else:
            response = parser.invoke(response)
            history += function_calls_to_str(response) + "\n\n"

        responses.append(response)

    return responses


def remove_comments_in_json(string):
    """
    Remove the comments in a json string.
    Example:
    ```json
    {
        "Anohter key": 3, // this is a comment
        "Overall": 2
    }
    ```
    Removes the comment after the "Another key" key.
    :param string:
    :return:
    """
    lines = string.split("\n")
    # try to match the line to "key": value_without_quotes pattern
    pattern = r'(\s*".*?":\s*?)(.*)(\s*?)(//.*)'
    for i in range(len(lines)):
        match = re.match(pattern, lines[i])
        if match is not None:
            lines[i] = match.group(1) + match.group(2) + match.group(3)
    return "\n".join(lines)

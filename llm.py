# this file contains the code to access the LLM with is a ChatModel from langchain using the adapter for Ollama
# instructions for the setup can be found in the readme
import ast
import json
import re
from typing import List, Dict, Tuple, Any

from langchain_community.chat_models.ollama import ChatOllama
from langchain_core.output_parsers.json import JsonOutputParser
from langchain_core.output_parsers.list import NumberedListOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm import tqdm


class OperatorParser:
    def __init__(self, max_number_of_operators: int = 5):
        self.numbered_list_parser = NumberedListOutputParser()
        self.max_number_of_operators = max_number_of_operators

    def invoke(self, response) -> List[Tuple[str, List[Any], Dict[str, Any]]]:
        """
        Extracts the function calls from the response which is expected in the form of a numbered list with the function calls at the end seperated by a hypen -.
        """
        items = self.numbered_list_parser.invoke(response)[-self.max_number_of_operators:]

        function_calls = []

        for item in items:
            try:
                # extract function call from item
                match = re.search(r'- (.+)', item)

                if match:
                    func_call = match.group(1)
                    function_call = ast.parse(func_call)
                    func_name = function_call.body[0].value.func.id
                    raw_args = [arg for arg in function_call.body[0].value.args]
                    args = []
                    for arg in raw_args:
                        if isinstance(arg, ast.Constant):
                            args.append(arg.value)
                        elif isinstance(arg, ast.List):
                            args.append([elt.value for elt in arg.elts])
                        elif isinstance(arg, ast.Dict):
                            args.append({key.value: value.value for key, value in zip(arg.keys, arg.values)})
                    kwargs = {kw.arg: kw.value for kw in function_call.body[0].value.keywords}

                    function_calls.append((func_name, (args, kwargs)))
            except AttributeError:
                continue
        return function_calls


def init_ollama(
        model: str = "mistral",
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
                          chat_model: ChatOllama, parser: JsonOutputParser = None, use_tqdm=True) -> List[str]:
    prompts = prompt_template.batch(prompt_inputs)
    responses = []
    tq = tqdm if use_tqdm else lambda x: x
    for prompt in tq(prompts):
        response = chat_model.invoke(prompt)
        response = remove_comments_in_json(response.content)
        response = lowercase_true_false(response)
        response = remove_final_comma_in_json(response)
        if parser is not None:
            response = parser.invoke(response)
            responses.append(response)
        else:
            responses.append(response)

    return responses


def generate_chained_llm_response(prompt_inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                                  chat_model: ChatOllama, parser: JsonOutputParser | OperatorParser, use_tqdm=True) -> \
        List[
            dict]:
    """
    Generates the responses where the previous responses are inputted to the next prompt as "history" field.

    :param prompt_inputs (List[Dict[str, str]]): List of prompt inputs
    :param prompt_template (ChatPromptTemplate): Prompt template
    :param chat_model (ChatOllama): Chat model
    :param parser (JsonOutputParser): Output parser
    :param use_tqdm (bool): Whether to use tqdm for progress bar
    """
    responses = []
    history = ""
    tq = tqdm if use_tqdm else lambda x: x
    for prompt_input in tq(prompt_inputs):
        prompt_input["history"] = history
        prompt = prompt_template.invoke(prompt_input)
        response = chat_model.invoke(prompt)

        # either parse the response directly or try to remove comments from the json block
        if isinstance(parser, JsonOutputParser):
            response = remove_comments_in_json(response.content)
            response = lowercase_true_false(response)
            response = remove_final_comma_in_json(response)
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


def lowercase_true_false(string: str) -> str:
    """
    Lowercases the "true" and "false" strings in the JSON.
    """
    return string.replace("True", "true").replace("False", "false")


def remove_final_comma_in_json(string):
    """
    Remove the final comma in a json string, but only for the last row.
    Example:
    ```json
    {
        "Anohter key": 3,
        "Overall": 2,
    }
    ```
    Removes only the comma after the "Overall" key.
    :param string:
    :return:
    """
    pattern = r',\s*}\s*$'
    return re.sub(pattern, "\n}", string)


def function_calls_to_str(function_calls: List[Tuple[str, Any]]) -> str:
    """
    Converts the function calls to a string representation.
    """
    return "\n".join(
        [f"{i + 1}. {func_name}({format_args(args)}{format_kwargs(kwargs)})" for i, (func_name, (args, kwargs)) in
         enumerate(function_calls)])


def format_args(args: List[Any]) -> str:
    """
    Formats the arguments to a string.
    """
    if not args:
        return ""
    return ", ".join([str(arg) for arg in args])


def format_kwargs(kwargs: Dict[str, Any]) -> str:
    """
    Formats the keyword arguments to a string.
    """
    if not kwargs:
        return ""
    return ", ".join([f"{key}={value}" for key, value in kwargs.items()])

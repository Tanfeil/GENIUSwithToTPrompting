"""
This module contains classes and functions for parsing and extracting function calls from a response.

Classes:
- `OperatorParser`: Parses responses to extract function calls formatted in a specific way.

Functions:
- `convert_ast_list_to_python_list`: Converts an AST List node to a Python list.
- `convert_ast_node_to_value`: Converts an AST node to its corresponding Python value.

Imports:
- `ast`: Provides access to Python's abstract syntax tree for parsing function calls.
- `re`: Provides regular expression matching operations.
- `NumberedListOutputParser` from `langchain_core.output_parsers`: Parses responses formatted as numbered lists.
"""

from __future__ import annotations

import ast
import re
from typing import List, Tuple, Any, Dict

from langchain_core.output_parsers import NumberedListOutputParser


class OperatorParser:
    """
    Parses responses to extract function calls formatted in a specific way.

    Attributes:
        numbered_list_parser (NumberedListOutputParser): An instance of NumberedListOutputParser for parsing numbered lists.
        max_number_of_operators (int): The maximum number of function calls to extract from the response.

    Methods:
        invoke(response: str) -> List[Tuple[str, List[Any], Dict[str, Any]]]: Extracts function calls from the response.
    """

    def __init__(self, max_number_of_operators: int = 5):
        """
        Initializes an OperatorParser instance.

        Args:
            max_number_of_operators (int, optional): The maximum number of function calls to extract from the response (default is 5).
        """
        self.numbered_list_parser = NumberedListOutputParser()
        self.max_number_of_operators = max_number_of_operators

    def invoke(self, response: str) -> List[Tuple[str, List[Any], Dict[str, Any]]]:
        """
        Extracts function calls from the response, which is expected to be formatted as a numbered list with function calls
        separated by a hyphen.

        Args:
            response (str): The response string containing the function calls.

        Returns:
            List[Tuple[str, List[Any], Dict[str, Any]]]: A list of tuples where each tuple contains the function name,
            a list of positional arguments, and a dictionary of keyword arguments.
        """
        # Parse the response using NumberedListOutputParser to get a list of items
        items = self.numbered_list_parser.invoke(response)[-self.max_number_of_operators:]

        function_calls = []

        for item in items:
            try:
                # Extract the function call part from the item
                match = re.search(r'- (.+)', item)

                if match:
                    func_call = match.group(1)
                    # Parse the function call string into an AST
                    function_call = ast.parse(func_call)
                    func_name = function_call.body[0].value.func.id
                    raw_args = [arg for arg in function_call.body[0].value.args]
                    args = []

                    # Extract arguments from the AST
                    for arg in raw_args:
                        if isinstance(arg, ast.Constant):
                            args.append(arg.value)
                        elif isinstance(arg, ast.List):
                            args.append(convert_ast_list_to_python_list(arg))
                        elif isinstance(arg, ast.Dict):
                            args.append({key.value: value.value for key, value in zip(arg.keys, arg.values)})

                    # Extract keyword arguments from the AST
                    kwargs = {kw.arg: kw.value for kw in function_call.body[0].value.keywords}

                    function_calls.append((func_name, (args, kwargs)))
            except AttributeError:
                continue

        return function_calls


def convert_ast_list_to_python_list(ast_node: ast.List) -> List:
    """
    Converts an AST List node to a Python list.

    Args:
        ast_node (ast.List): The AST List node to convert.

    Returns:
        List: The Python list corresponding to the AST List node.

    Raises:
        ValueError: If the provided node is not an AST List.
    """
    if isinstance(ast_node, ast.List):
        return [convert_ast_node_to_value(element) for element in ast_node.elts]
    else:
        raise ValueError("Provided node is not an AST List")


def convert_ast_node_to_value(ast_node: ast.AST) -> Any:
    """
    Converts an AST node to its corresponding Python value.

    Args:
        ast_node (ast.AST): The AST node to convert.

    Returns:
        Any: The Python value corresponding to the AST node.

    Raises:
        TypeError: If the AST node type is unsupported.
    """
    if isinstance(ast_node, ast.Constant):
        return ast_node.value
    elif isinstance(ast_node, ast.Num):  # For older Python versions
        return ast_node.n
    elif isinstance(ast_node, ast.Str):  # For older Python versions
        return ast_node.s
    elif isinstance(ast_node, ast.List):
        return convert_ast_list_to_python_list(ast_node)
    else:
        raise TypeError(f"Unsupported AST node type: {type(ast_node)}")

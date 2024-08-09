"""
This module provides utility functions for formatting, converting, and processing function call information,
performance metrics, and JSON data. These utilities are designed to enhance the readability and usability of function
call logs, performance reports, and JSON data handling.

Functions:
- `function_calls_to_str`: Converts a list of function calls to a formatted string representation.
- `format_args`: Formats a list of positional arguments into a comma-separated string.
- `format_kwargs`: Formats a dictionary of keyword arguments into a comma-separated string.
- `performances_to_str`: Converts a list of performance metrics and their associated fidelity values to a formatted
 string.
- `remove_comments_in_json`: Removes comments from a JSON string to ensure it is valid JSON.

Imports:
- `List`, `Tuple`, `Any`, `Dict` from `typing` for type annotations.
"""

from __future__ import annotations

import random
import re
from typing import List, Tuple, Any, Dict

import numpy as np
import torch


def function_calls_to_str(function_calls: List[Tuple[str, Any]]) -> str:
    """
    Converts a list of function calls into a string representation.

    Each function call is represented by its name and its arguments. The list of function calls is enumerated 
    for easier readability.

    Args:
        function_calls (List[Tuple[str, Any]]): A list of tuples, where each tuple contains:
            - A string representing the function name.
            - A tuple with two elements:
                - A list of positional arguments (`args`).
                - A dictionary of keyword arguments (`kwargs`).

    Returns:
        str: A string representation of the function calls, each formatted as "N. function_name(args, kwargs)".
    """
    return "\n".join(
        [f"{i + 1}. {func_name}({format_args(args)}{format_kwargs(kwargs)})"
         for i, (func_name, (args, kwargs)) in enumerate(function_calls)]
    )


def format_args(args: List[Any]) -> str:
    """
    Formats a list of positional arguments into a string.

    The arguments are joined into a comma-separated string.

    Args:
        args (List[Any]): A list of positional arguments.

    Returns:
        str: A comma-separated string representation of the positional arguments.
    """
    if not args:
        return ""
    return ", ".join([str(arg) for arg in args])


def format_kwargs(kwargs: Dict[str, Any]) -> str:
    """
    Formats a dictionary of keyword arguments into a string.

    The keyword arguments are formatted as "key=value" pairs and joined into a comma-separated string.

    Args:
        kwargs (Dict[str, Any]): A dictionary of keyword arguments.

    Returns:
        str: A comma-separated string representation of the keyword arguments.
    """
    if not kwargs:
        return ""
    return ", ".join([f"{key}={value}" for key, value in kwargs.items()])


def performances_to_str(performances: List[Tuple[float, int]], fidelity_type) -> str:
    """
    Converts a list of performance metrics to a formatted string.

    Each performance metric is paired with a fidelity value and the fidelity type is included in the output.

    Args:
        performances (List[Tuple[float, int]]): A list of tuples, where each tuple contains:
            - A float representing the performance metric (e.g., accuracy).
            - An integer representing the fidelity value.
        fidelity_type: The type of fidelity (e.g., "level", "setting") to include in the output.

    Returns:
        str: A string representation of the performances, each formatted as "Train Accuracy: fidelity,
         Validation Accuracy: performance at fidelity: fidelity fidelity_type".
    """
    return "\n".join(
        [
            f"""Train Accuracy: {performance[1]}, Validation Accuracy: {performance[0]} at
             fidelity: {fidelity} {fidelity_type}"""
            for performance, fidelity in performances]
    )


def remove_comments_in_json(string: str) -> str:
    """
    Removes comments from a JSON string to ensure it is valid JSON.

    JSON does not support comments, so this function removes them to make the string valid JSON.

    Args:
        string (str): The JSON string containing comments.

    Returns:
        str: The JSON string with comments removed.

    Example:
    Input:
    ```json
    {
        "Another key": 3, // this is a comment
        "Overall": 2
    }
    ```
    Output:
    ```json
    {
        "Another key": 3,
        "Overall": 2
    }
    ```
    """
    lines = string.split("\n")
    pattern = r'(\s*".*?":\s*?)(.*)(\s*?)(//.*)'
    for i in range(len(lines)):
        match = re.match(pattern, lines[i])
        if match is not None:
            lines[i] = match.group(1) + match.group(2) + match.group(3)
    return "\n".join(lines)


def lowercase_true_false(string: str) -> str:
    """
    Lowercases the "True" and "False" strings in a JSON-formatted string.

    Args:
        string (str): The JSON string containing "True" and "False" strings.

    Returns:
        str: The JSON string with "True" and "False" replaced by "true" and "false" respectively.
    """
    return string.replace("True", "true").replace("False", "false")


def remove_final_comma_in_json(string: str) -> str:
    """
    Removes the final comma in a JSON string, but only if it is in the last row.

    Example:
    Input:
    ```json
    {
        "Another key": 3,
        "Overall": 2,
    }
    ```
    Output:
    ```json
    {
        "Another key": 3,
        "Overall": 2
    }
    ```

    Args:
        string (str): The JSON string containing a final comma.

    Returns:
        str: The JSON string with the final comma removed.
    """
    pattern = r',\s*}\s*'
    return re.sub(pattern, "\n}", string)


def set_seed(seed: int) -> None:
    """
    Sets the random seed for various libraries to ensure reproducibility.

    This includes setting the seed for PyTorch, NumPy, and the Python random module. It also configures
    PyTorch to be deterministic, which can further enhance reproducibility at the cost of performance.

    Args:
        seed (int): The seed value to use for random number generation.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

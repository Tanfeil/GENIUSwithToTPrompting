"""
This module provides utility functions for formatting and converting function call information and performance metrics 
into string representations. These utilities can be used to enhance the readability of function call logs and performance 
reports.

Functions:
- `function_calls_to_str`: Converts a list of function calls to a formatted string.
- `format_args`: Formats a list of positional arguments into a string.
- `format_kwargs`: Formats a dictionary of keyword arguments into a string.
- `performances_to_str`: Converts a list of performance metrics to a formatted string.

Imports:
- `List`, `Tuple`, `Any`, `Dict` from `typing` for type annotations.
"""

from __future__ import annotations

from typing import List, Tuple, Any, Dict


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
        str: A string representation of the performances, each formatted as "Accuracy performance at fidelity: fidelity fidelity_type".
    """
    return "\n".join(
        [f"Accuracy {performance} at fidelity: {fidelity} {fidelity_type}" 
         for performance, fidelity in performances]
    )

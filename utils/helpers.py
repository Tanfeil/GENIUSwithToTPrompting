from __future__ import annotations

from typing import List, Tuple, Any, Dict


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


def performances_to_str(performances: List[Tuple[float, int]], fidelity_type) -> str:
    return "\n".join(
        [f"Accuracy {performance} at fidelity: {fidelity} {fidelity_type}" for performance, fidelity in performances])
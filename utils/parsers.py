from __future__ import annotations

import ast
import re
from typing import List, Tuple, Any, Dict

from langchain_core.output_parsers import NumberedListOutputParser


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
"""
This module defines the `Evaluation` class, which represents an evaluation of a model based on various metrics.

The `Evaluation` class encapsulates performance metrics and their associated weights. It provides methods for calculating 
the weighted sum of these metrics, comparing evaluations, and converting the evaluation to and from dictionary or
 string formats.

The class includes:
- Initialization with metrics and optional weights.
- Methods for calculating performance based on weighted metrics.
- Methods for comparison of evaluations.
- Conversion to and from dictionary and string formats.

Imports:
- `json` for serialization.
"""

from __future__ import annotations

import json


class Evaluation:
    """
    Represents an evaluation of a model with various performance metrics.

    The Evaluation class holds metrics related to the performance of a model, such as performance potential, efficiency, 
    and robustness. It also supports weighted calculations of these metrics to derive an overall performance score.

    Attributes:
        performance_potential (float): The potential performance score of the model.
        efficiency (float): The efficiency score of the model.
        robustness (float): The robustness score of the model.
        weights (dict): A dictionary of weights to apply to each metric for performance calculation.
            Defaults to {"performance_potential": 0.6, "efficiency": 0.2, "robustness": 0.2} if not provided.
    """

    def __init__(self, eval_dict: dict, weights=None):
        """
        Initializes the Evaluation object with metrics and optional weights.

        Args:
            eval_dict (dict): Dictionary containing the evaluation metrics. Keys should include:
                "performance_potential", "efficiency", and "robustness".
            weights (dict, optional): Dictionary of weights for the metrics. If None, default weights are used.
        """
        self.performance_potential = eval_dict.get("performance_potential", 0.0)
        self.efficiency = eval_dict.get("efficiency", 0.0)
        self.robustness = eval_dict.get("robustness", 0.0)

        # fixing error that performance potential is sometimes a dictionary from the llm
        if isinstance(self.performance_potential, dict):
            self.performance_potential = 0.0

        if weights is not None:
            self.weights = weights
        else:
            self.weights = {
                "performance_potential": 0.6,
                "efficiency": 0.2,
                "robustness": 0.2
            }

    def to_dict(self) -> dict:
        """
        Converts the evaluation metrics to a dictionary.

        Returns:
            dict: Dictionary representation of the evaluation metrics.
        """
        return {
            "performance_potential": self.performance_potential,
            "efficiency": self.efficiency,
            "robustness": self.robustness
        }

    def __str__(self) -> str:
        """
        Returns a string representation of the evaluation in JSON format.

        Returns:
            str: JSON formatted string of the evaluation metrics.
        """
        return json.dumps(self.to_dict(), indent=4)

    def __repr__(self) -> str:
        """
        Returns a string representation of the evaluation for debugging purposes.

        Returns:
            str: Debug string representation of the evaluation.
        """
        return str(self)

    def __eq__(self, other: 'Evaluation') -> bool:
        """
        Compares two Evaluation objects for equality based on their metrics.

        Args:
            other (Evaluation): The other evaluation to compare with.

        Returns:
            bool: True if the evaluations are equal, otherwise False.
        """
        return self.to_dict() == other.to_dict()

    def __lt__(self, other: 'Evaluation') -> bool:
        """
        Compares two Evaluation objects to determine if the current object is less than the other.

        Args:
            other (Evaluation): The other evaluation to compare with.

        Returns:
            bool: True if the current evaluation's performance is less than the other's, otherwise False.
        """
        return self.performance() < other.performance()

    def __le__(self, other: 'Evaluation') -> bool:
        """
        Compares two Evaluation objects to determine if the current object is less than or equal to the other.

        Args:
            other (Evaluation): The other evaluation to compare with.

        Returns:
            bool: True if the current evaluation is less than or equal to the other, otherwise False.
        """
        return self == other or self < other

    def __gt__(self, other: 'Evaluation') -> bool:
        """
        Compares two Evaluation objects to determine if the current object is greater than the other.

        Args:
            other (Evaluation): The other evaluation to compare with.

        Returns:
            bool: True if the current evaluation's performance is greater than the other's, otherwise False.
        """
        return not self <= other

    def __ge__(self, other: 'Evaluation') -> bool:
        """
        Compares two Evaluation objects to determine if the current object is greater than or equal to the other.

        Args:
            other (Evaluation): The other evaluation to compare with.

        Returns:
            bool: True if the current evaluation is greater than or equal to the other, otherwise False.
        """
        return not self < other

    def performance(self) -> float:
        """
        Calculates the overall performance score based on the weighted sum of metrics.

        Returns:
            float: The weighted sum of performance metrics.
        """
        # Calculate the weighted sum
        weighted_sum = (
                self.performance_potential * self.weights.get("performance_potential", 0.0) +
                self.efficiency * self.weights.get("efficiency", 0.0) +
                self.robustness * self.weights.get("robustness", 0.0)
        )
        return weighted_sum

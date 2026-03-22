"""
This module provides classes for managing and storing the history of configurations and their associated evaluations and 
performance predictions.

Classes:
- `HistoryItem`: Represents a record of a configuration, its origin, and its performance metrics.
- `History`: Manages a collection of `HistoryItem` instances.

Imports:
- `Configuration` from `utils.configurations` for configuration handling.
"""

from __future__ import annotations

import json

from utils.configurations import Configuration


class HistoryItem:
    """
    Represents an individual record in the history, associated with a specific configuration and its evaluations.

    Attributes:
        configuration (Configuration): The configuration associated with this history item.
        origin (str): The origin or source of the configuration.
        parent (HistoryItem | None): The parent history item, if any, representing the previous state or version.
        performances (List[Tuple[float, int]]): A list of performance metrics and their corresponding fidelity values.
        performance_predictions (List[float]): A list of predicted performance metrics.

    Methods:
        add_evaluation(performance: float, fidelity: int): Adds a performance evaluation to the history item.
        add_performance_prediction(performance_prediction: float): Adds a performance prediction to the history item.
    """

    def __init__(self, configuration: Configuration, origin: str, parent: HistoryItem | None = None):
        """
        Initializes a HistoryItem instance.

        Args:
            configuration (Configuration): The configuration associated with this history item.
            origin (str): The origin or source of the configuration.
            parent (HistoryItem | None): The parent history item, if any.
        """
        self.configuration = configuration
        self.origin = origin
        self.parent = parent
        self.performances = []
        self.performance_predictions = []

    def add_evaluation(self, performance: float, fidelity: int):
        """
        Adds a performance evaluation to the history item.

        Args:
            performance (float): The performance metric (e.g., accuracy).
            fidelity (int): The fidelity value associated with the performance metric.
        """
        self.performances.append((performance, fidelity))

    def add_performance_prediction(self, performance_prediction: float):
        """
        Adds a performance prediction to the history item.

        Args:
            performance_prediction (float): The predicted performance metric.
        """
        self.performance_predictions.append(performance_prediction)


class History:
    """
    Manages a collection of `HistoryItem` instances.

    Attributes:
        history (Dict[Configuration, HistoryItem]): A dictionary mapping configurations to their corresponding
         history items.

    Methods:
        add_item(configuration: Configuration, origin: str, parent: HistoryItem | None = None): Adds a new history item.
        __getitem__(item: Configuration) -> HistoryItem: Retrieves a history item by its associated configuration.
    """

    def __init__(self):
        """
        Initializes a History instance.
        """
        self.history = {}

    def __getitem__(self, item: Configuration) -> HistoryItem:
        """
        Retrieves a history item by its associated configuration.

        Args:
            item (Configuration): The configuration associated with the desired history item.

        Returns:
            HistoryItem: The history item corresponding to the provided configuration.
        """
        return self.history[item]

    def __contains__(self, item: Configuration) -> bool:
        """
        Checks if a configuration is present in the history.

        Args:
            item (Configuration): The configuration to check.

        Returns:
            bool: True if the configuration is present in the history, False otherwise.
        """
        return item in self.history

    def add_item(self, configuration: Configuration, origin: str, parent: HistoryItem | None = None):
        """
        Adds a new history item to the collection.

        Args:
            configuration (Configuration): The configuration associated with the new history item.
            origin (str): The origin or source of the configuration.
            parent (HistoryItem | None): The parent history item, if any.
        """
        self.history[configuration] = HistoryItem(configuration, origin, parent)

    def save(self, path: str) -> None:
        """
        Saves the history to a JSON file.

        Args:
            path (str): The path to save the history to.
        """
        history_dict = {
            str(config): {
                "origin": item.origin,
                "parent": str(item.parent) if item.parent else None,
                "performances": item.performances,
                "performance_predictions": item.performance_predictions
            }
            for config, item in self.history.items()
        }
        with open(path, "w") as f:
            json.dump(history_dict, f, indent=4)

class ChatHistory:
    def __init__(self):
        self.entries = []

    def add(self, prompt: str, response: str):
        self.entries.append({
            "prompt": prompt,
            "response": response
        })

    def to_dict(self):
        return {"chat_history": self.entries}

    def save_json(self, filename: str):
        import json
        with open(filename, "w") as f:
            json.dump(self.to_dict(), f, indent=4)
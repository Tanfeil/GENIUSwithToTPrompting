from __future__ import annotations

from utils.configurations import Configuration


class HistoryItem:
    def __init__(self, configuration: Configuration, origin: str, parent: HistoryItem | None = None):
        self.configuration = configuration
        self.origin = origin
        self.parent = parent
        self.performances = []
        self.performance_predictions = []

    def add_evaluation(self, performance: float, fidelity: int):
        self.performances.append((performance, fidelity))

    def add_performance_prediction(self, performance_prediction: float):
        self.performance_predictions.append(performance_prediction)


class History:
    def __init__(self):
        self.history = {}

    def add_item(self, configuration: Configuration, origin: str, parent: HistoryItem | None = None):
        self.history[configuration] = HistoryItem(configuration, origin, parent)

    def __getitem__(self, item):
        return self.history[item]
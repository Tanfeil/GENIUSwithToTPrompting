from __future__ import annotations

import json


class Evaluation:
    def __init__(self, eval_dict: dict, weights=None):
        self.performance_potential = eval_dict.get("performance_potential", 0.0)
        self.efficiency = eval_dict.get("efficiency", 0.0)
        self.robustness = eval_dict.get("robustness", 0.0)

        if weights is not None:
            self.weights = weights
        else:
            self.weights = {
                "performance_potential": 0.6,
                "efficiency": 0.2,
                "robustness": 0.2
            }

    def to_dict(self) -> dict:
        return {
            "performance_potential": self.performance_potential,
            "efficiency": self.efficiency,
            "robustness": self.robustness
        }

    def __str__(self) -> str:
        return json.dumps(self.to_dict(), indent=4)

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: 'Evaluation') -> bool:
        return self.to_dict() == other.to_dict()

    def performance(self) -> float:
        # Calculate the weighted sum
        weighted_sum = (
                self.performance_potential * self.weights.get("performance_potential", 0.0) +
                self.efficiency * self.weights.get("efficiency", 0.0) +
                self.robustness * self.weights.get("robustness", 0.0)
        )
        return weighted_sum

    def __lt__(self, other: 'Evaluation') -> bool:
        return self.performance() < other.performance()

    def __le__(self, other: 'Evaluation') -> bool:
        return self == other or self < other

    def __gt__(self, other: 'Evaluation') -> bool:
        return not self <= other

    def __ge__(self, other: 'Evaluation') -> bool:
        return not self < other
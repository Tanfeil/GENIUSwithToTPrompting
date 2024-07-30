from __future__ import annotations

import json
from typing import Dict, Any, List, Tuple, Callable

import wandb
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm import init_ollama, generate_chained_llm_response, generate_llm_response


class Configuration:
    def __init__(self, config_dict: dict):
        self.conv_layer_channels = config_dict["conv_layer_channels"]
        self.conv_layer_kernel_sizes = config_dict["conv_layer_kernel_sizes"]
        self.conv_layer_batch_norm = config_dict["conv_layer_batch_norm"]
        self.pooling_type = config_dict["pooling_type"]
        self.pooling_size = config_dict["pooling_size"]
        self.fc_layer_units = config_dict["fc_layer_units"]
        self.learning_rate = config_dict["learning_rate"]
        self.batch_size = config_dict["batch_size"]
        self.optimizer = config_dict["optimizer"]
        if self.optimizer in ["adam", "adamw"]:
            self.beta1 = config_dict["beta1"]
            self.beta2 = config_dict["beta2"]
            self.adamgrad = config_dict["adamgrad"]
        elif self.optimizer == "sgd":
            self.momentum = config_dict["momentum"]
            self.nesterov = config_dict["nesterov"]

        self.weight_decay = config_dict["weight_decay"]

    def to_dict(self) -> dict:
        return {
            "conv_layer_channels": self.conv_layer_channels,
            "conv_layer_kernel_sizes": self.conv_layer_kernel_sizes,
            "conv_layer_batch_norm": self.conv_layer_batch_norm,
            "pooling_type": self.pooling_type,
            "pooling_size": self.pooling_size,
            "fc_layer_units": self.fc_layer_units,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "adamgrad": self.adamgrad,
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "weight_decay": self.weight_decay
        }

    def __str__(self) -> str:
        return json.dumps(self.to_dict())

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: Configuration) -> bool:
        return self.to_dict() == other.to_dict()

    def create_pytorch_model(self):
        raise NotImplementedError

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


class ToTOptimizer:
    def __init__(
            self,
            llm_params: Dict[str, Any],
            generation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_template: ChatPromptTemplate,
            modification_prompt_template: ChatPromptTemplate,
            continous_evaluation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_type: str,
            problem: Callable[[Configuration, int], float],
            fidelity_type: str = "epochs",
            fidelity_levels: Tuple[int] | List[int] = (2, 5, 10, 20),
            population_sizes: Tuple[int] | List[int] = (100, 40, 10, 5),
            candidates_to_generate: Tuple[int] | List[int] = (150, 60, 20, 10),
    ):
        """
        Args:
            llm_params: Dictionary containing the parameters to initialize the LLM model.
            generation_prompt_template: ChatPromptTemplate that is used to generate the initial candidates.
            initial_evaluation_prompt_template: ChatPromptTemplate that is used to evaluate the initial candidates.
            modification_prompt_template: ChatPromptTemplate that is used to generate modifications for the candidates.
            continous_evaluation_prompt_template: ChatPromptTemplate that is used to evaluate the candidates at different fidelity levels
            initial_evaluation_prompt_type: Type of evaluation prompt to use for the optimization (either "restricted" or "unrestricted").
            problem: Function that takes a configuration and a fidelity level and returns the performance of the configuration on the problem.
            fidelity_type: The type of fidelity to use for the optimization.
            fidelity_levels: List of integers representing the budget at each fidelity level.
            population_sizes: List of integers representing the population size at each fidelity level.
            candidates_to_generate: List of integers representing the number of candidates to generate at each fidelity level.
        """
        # save the parameters
        self.fidelity_type = fidelity_type
        self.initial_fidelity = fidelity_levels[0]
        self.remaining_fidelities = fidelity_levels[1:]
        self.initial_population_size = population_sizes[0]
        self.remaining_population_sizes = population_sizes[1:]
        self.initial_candidates_to_generate = candidates_to_generate[0]
        self.remaining_candidates_to_generate = candidates_to_generate[1:]
        self.initial_evaluation_prompt_type = evaluation_prompt_type
        self.generation_prompt_template = generation_prompt_template
        self.initial_evaluation_prompt_template = initial_evaluation_prompt_template
        self.modification_prompt_template = modification_prompt_template
        self.continous_evaluation_prompt_template = continous_evaluation_prompt_template
        self.problem = problem

        # initialize the LLM model
        self.llm = init_ollama(**llm_params)

        # initialize the history which keeps track of the performance of the candidates and how they were generated
        self.history = History()

        # initialize wandb
        wandb.init(project="tot-optimization")

        raise NotImplementedError

    @staticmethod
    def create_candidate_from_dict(candidate_dict: Dict[str, Any]) -> Configuration:
        return Configuration(candidate_dict)

    def generate_initial_candidates(self) -> List[Configuration]:
        """
        Calls the LLM to generate the initial candidates for the optimization.
        """
        # generate self.initial_candidates_to_generate candidates
        parser = JsonOutputParser()
        candidates = generate_chained_llm_response(
            [{} for _ in range(self.initial_candidates_to_generate)],
            self.generation_prompt_template,
            self.llm,
            parser
        )

        # convert the candidates to Configuration objects
        candidates = [self.create_candidate_from_dict(candidate) for candidate in candidates]

        # add the candidates to the history
        for candidate in candidates:
            self.history.add_item(candidate, "initial_generation")

        return candidates

    def generate_modifications_for_candidates(self, candidates: List[Configuration], candidates_to_generate: int) -> \
            List[Configuration]:
        """
        Uses the LLM to generate modifications for the given candidates.

        Args:
            candidates: List of configurations to generate modifications for.
            candidates_to_generate: Number of modifications to generate in total.

        Returns:
            List of modified configurations.
        """
        raise NotImplementedError
        # generate modifications for the candidates
        modifications = ...

        modified_candidates = ...  # list of tuples containing the modified candidates and their parent

        # add the modifications to the history
        for candidate, parent in modified_candidates:
            self.history.add_item(candidate, "modification", parent)

        return modifications

    def predict_performance_for_candidates(self, candidates: List[Configuration]) -> List[float]:
        """
               Evaluates the candidates by calling the LLM to predict the performance of the given candidates.

               Args:
                   candidates: List of configurations to evaluate.

               Returns:
                   List of predicted performance metrics for the given candidates.
               """
        # Evaluate candidates using the LLM
        parser = JsonOutputParser()
        evaluations = generate_llm_response(
            [{"candidate": str(candidate)} for candidate in candidates],
            self.initial_evaluation_prompt_template,
            self.llm,
            parser=parser
        )

        if self.initial_evaluation_prompt_type == "unrestricted":
            evaluations = [Evaluation(e, weights={"performance_potential": 1.0}) for e in evaluations]
        else:
            evaluations = [Evaluation(e) for e in evaluations]
        predicted_performances = [e.performance() for e in evaluations]

        # Add performance predictions to the history
        for candidate, performance_prediction in zip(candidates, predicted_performances):
            if candidate not in self.history:
                self.history[candidate] = []
            self.history[candidate].append(performance_prediction)

        return predicted_performances

    def evaluate_candidates(self, candidates: List[Configuration], fidelity: int) -> List[float]:
        """
        Evaluate the candidates using the given fidelity level on the problem.
        """
        performances = [self.problem(candidate, fidelity) for candidate in candidates]

        # add the evaluations to the history
        for candidate, performance in zip(candidates, performances):
            self.history[candidate].add_evaluation(performance, fidelity)

        # log the performance of the candidates to wandb
        for candidate, performance in zip(candidates, performances):
            wandb.log({str(candidate): performance})

        return performances

    def optimize(self):
        """
        This function optimizes the architecture and the hyperparameters of the given model based on the performance
        metrics for the given problem.
        """
        # generate inital configuration candidates
        candidate_configurations = self.generate_initial_candidates()

        # evaluate and rank the candidates using the LLM model
        predicted_performances = self.predict_performance_for_candidates(candidate_configurations)

        # filter out the candidates and train the model on the remaining candidates using the lowest fidelity
        sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1])
        population = sorted_candidates[:self.initial_population_size]
        evaluation_results = self.evaluate_candidates([candidate for candidate, _ in population], self.initial_fidelity)

        # go through the different fidelity levels, ask the LLM to modify the candidates, filter them and train on the
        # next fidelity level
        for fidelity, population_size, candidates_to_generate in zip(
                self.remaining_fidelities,
                self.remaining_population_sizes,
                self.remaining_candidates_to_generate
        ):
            # generate modifications for candidates
            candidate_configurations = self.generate_modifications_for_candidates(population, candidates_to_generate)

            # evaluate and rank the candidates using the LLM model/BO
            predicted_performances = self.predict_performance_for_candidates(candidate_configurations)

            # filter out the candidates and train the model on the remaining candidates using the next fidelity
            sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1])
            population = sorted_candidates[:population_size]
            evaluation_results = self.evaluate_candidates([candidate for candidate, _ in population], fidelity)

        # save the best configuration and return it
        ordered_population = sorted(
            [(candidate, evaluation) for candidate, evaluation in zip(population, evaluation_results)],
            key=lambda x: x[1])
        self.best_configuration = ordered_population[0][0]

        return self.best_configuration

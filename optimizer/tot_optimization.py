"""
This module defines the `ToTOptimizer` class, which implements an optimization algorithm for tuning machine learning models.

The `ToTOptimizer` class utilizes a language model (LLM) to generate and modify candidate configurations for a given problem.
It performs optimization by evaluating these configurations at different fidelity levels and selecting the best-performing
configuration based on performance metrics.

The module includes methods for:
- Generating initial candidate configurations.
- Generating modifications for existing candidates.
- Evaluating candidate configurations at different fidelity levels.
- Predicting performance metrics for configurations using the LLM.
- Maintaining history of configurations and their performance.

Imports:
- Various utility functions and classes such as `Configuration`, `Evaluation`, `History`, and `OperatorParser`.
- Functions for generating LLM responses and initializing the LLM from the `llm` module.
- `wandb` for logging performance metrics.
"""

from __future__ import annotations

from typing import Dict, Any, List, Tuple, Callable

import wandb
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm import init_ollama, generate_chained_llm_response, generate_llm_response
from utils.configurations import Configuration
from utils.evaluations import Evaluation
from utils.helpers import performances_to_str
from utils.history import History
from utils.parsers import OperatorParser


class ToTOptimizer:
    """
    An optimizer that uses a language model (LLM) to generate and refine configurations for a given problem.

    This class performs optimization by generating initial configurations, modifying them, evaluating their performance
    at different fidelity levels, and selecting the best configuration based on the performance metrics.

    Attributes:
        llm_params (Dict[str, Any]): Parameters to initialize the LLM model.
        generation_prompt_template (ChatPromptTemplate): Template for generating initial candidates.
        initial_evaluation_prompt_template (ChatPromptTemplate): Template for evaluating initial candidates.
        modification_prompt_template (ChatPromptTemplate): Template for generating modifications.
        modification_prompt_type (str): Type of modification prompt ('full_config' or 'change_operators').
        continous_evaluation_prompt_template (ChatPromptTemplate): Template for evaluating candidates at various fidelity levels.
        initial_evaluation_prompt_type (str): Type of evaluation prompt for initial optimization ('restricted' or 'unrestricted').
        continous_evaluation_prompt_type (str): Type of evaluation prompt for continuous optimization ('restricted' or 'unrestricted').
        problem (Callable[[Configuration, int], float]): Function to evaluate the performance of configurations.
        fidelity_type (str): Type of fidelity used for optimization ('epochs' or other).
        fidelity_levels (Tuple[int] | List[int]): Fidelity levels for optimization.
        population_sizes (Tuple[int] | List[int]): Population sizes at each fidelity level.
        candidates_to_generate (Tuple[int] | List[int]): Number of candidates to generate at each fidelity level.
        llm (LLMType): Initialized LLM model instance.
        history (History): History object to keep track of candidate performance and generation.
        best_configuration (Configuration | None): The best configuration found after optimization.
    """

    def __init__(
            self,
            llm_params: Dict[str, Any],
            generation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_template: ChatPromptTemplate,
            modification_prompt_template: ChatPromptTemplate,
            modification_prompt_type: str,
            continous_evaluation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_type: str,
            continous_evaluation_prompt_type: str,
            problem: Callable[[Configuration, int], float],
            fidelity_type: str = "epochs",
            fidelity_levels: Tuple[int] | List[int] = (2, 5, 10, 20),
            population_sizes: Tuple[int] | List[int] = (100, 40, 10, 5),
            candidates_to_generate: Tuple[int] | List[int] = (150, 60, 20, 10),
    ):
        """
        Initializes the ToTOptimizer with the provided parameters and configurations.

        Args:
            llm_params (Dict[str, Any]): Parameters to initialize the LLM model.
            generation_prompt_template (ChatPromptTemplate): Template for generating initial candidates.
            initial_evaluation_prompt_template (ChatPromptTemplate): Template for evaluating initial candidates.
            modification_prompt_template (ChatPromptTemplate): Template for generating modifications.
            modification_prompt_type (str): Type of modification prompt ('full_config' or 'change_operators').
            continous_evaluation_prompt_template (ChatPromptTemplate): Template for evaluating candidates at various fidelity levels.
            initial_evaluation_prompt_type (str): Type of evaluation prompt for initial optimization ('restricted' or 'unrestricted').
            continous_evaluation_prompt_type (str): Type of evaluation prompt for continuous optimization ('restricted' or 'unrestricted').
            problem (Callable[[Configuration, int], float]): Function to evaluate the performance of configurations.
            fidelity_type (str, optional): Type of fidelity used for optimization. Defaults to "epochs".
            fidelity_levels (Tuple[int] | List[int], optional): Fidelity levels for optimization. Defaults to (2, 5, 10, 20).
            population_sizes (Tuple[int] | List[int], optional): Population sizes at each fidelity level. Defaults to (100, 40, 10, 5).
            candidates_to_generate (Tuple[int] | List[int], optional): Number of candidates to generate at each fidelity level. Defaults to (150, 60, 20, 10).
        """
        # save the parameters
        self.fidelity_type = fidelity_type
        self.initial_fidelity = fidelity_levels[0]
        self.remaining_fidelities = fidelity_levels[1:]
        self.initial_population_size = population_sizes[0]
        self.remaining_population_sizes = population_sizes[1:]
        self.initial_candidates_to_generate = candidates_to_generate[0]
        self.remaining_candidates_to_generate = candidates_to_generate[1:]
        self.initial_evaluation_prompt_type = initial_evaluation_prompt_type
        self.generation_prompt_template = generation_prompt_template
        self.initial_evaluation_prompt_template = initial_evaluation_prompt_template
        self.continous_evaluation_prompt_type = continous_evaluation_prompt_type
        self.modification_prompt_template = modification_prompt_template
        self.modification_prompt_type = modification_prompt_type
        self.continous_evaluation_prompt_template = continous_evaluation_prompt_template
        self.problem = problem
        self.best_configuration = None

        # initialize the LLM model
        self.llm = init_ollama(**llm_params)

        # initialize the history which keeps track of the performance of the candidates and how they were generated
        self.history = History()

        # initialize wandb
        wandb.init(project="tot-optimization")

        raise NotImplementedError

    @staticmethod
    def create_candidate_from_dict(candidate_dict: Dict[str, Any]) -> Configuration:
        """
        Creates a Configuration object from a dictionary representation of a candidate.

        Args:
            candidate_dict (Dict[str, Any]): Dictionary containing candidate configuration.

        Returns:
            Configuration: The corresponding Configuration object.
        """
        return Configuration(candidate_dict)

    def generate_initial_candidates(self) -> List[Configuration]:
        """
        Generates initial candidate configurations using the LLM.

        Returns:
            List[Configuration]: List of initial candidate configurations.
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
        Generates modifications for given candidates using the LLM.

        Args:
            candidates (List[Configuration]): List of configurations to modify.
            candidates_to_generate (int): Number of modifications to generate.

        Returns:
            List[Configuration]: List of modified configurations.
        """
        # Use the LLM to generate modifications
        if self.modification_prompt_type == "full_config":
            parser = JsonOutputParser()
        elif self.modification_prompt_type == "change_operators":
            parser = OperatorParser()
        else:
            raise ValueError(f"Invalid modification prompt type: {self.modification_prompt_type}")

        inputs = []
        number_of_modifications_per_candidate = candidates_to_generate // len(candidates)
        generated_modified_configurations = []
        for candidate in candidates:
            history = self.collect_history_for_candidate(candidate)

            trace = self.build_trace_string_from_history(history)

            for _ in range(number_of_modifications_per_candidate):
                inputs.append({"trace": trace})

            modifications = generate_chained_llm_response(
                inputs,
                self.modification_prompt_template,
                self.llm,
                parser
            )

            # build the new configurations from the modifications
            if self.modification_prompt_type == "full_config":
                modified_candidates = [self.create_candidate_from_dict(modification) for modification in modifications]
            elif self.modification_prompt_type == "change_operators":
                modified_candidates = ToTOptimizer.apply_operators(modifications, candidate)

            generated_modified_configurations += modified_candidates

            # add the modified candidates to the history with their parent configurations
            for modified_candidate in modified_candidates:
                self.history.add_item(modified_candidate, "modification", candidate)

        return generated_modified_configurations

    def build_trace_string_from_history(self, history):
        """
        Builds a string representation of the trace from the history of a candidate.

        Args:
            history: List of tuples containing candidate and its performance history.

        Returns:
            str: String representation of the trace.
        """
        return performances_to_str(history)

    def collect_history_for_candidate(self, candidate):
        """
        Collects the history of a candidate, including its parent configurations and their performance.

        Args:
            candidate (Configuration): The candidate configuration to collect history for.

        Returns:
            List[Tuple[Configuration, Any]]: List of tuples containing candidate and its performance history.
        """
        history = []
        current_candidate = candidate

        while current_candidate:
            performance = self.history.get_performance_for_candidate(current_candidate)
            history.append((current_candidate, performance))
            current_candidate = self.history.get_parent_for_candidate(current_candidate)

        return history

    @staticmethod
    def apply_operators(modifications: List[Tuple[str, List[Any], Dict[str, Any]]], candidate: Configuration) -> \
            List[Configuration]:
        """
        Applies a list of modification operators to a candidate configuration.

        Args:
            modifications (List[Tuple[str, List[Any], Dict[str, Any]]]): List of modifications to apply.
            candidate (Configuration): The configuration to apply modifications to.

        Returns:
            List[Configuration]: List of modified configurations.
        """
        modified_candidates = []

        for modification in modifications:
            operator, values, params = modification
            modified_candidates.extend(operator(candidate, values, **params))

        return modified_candidates

    def predict_performance_for_candidates(self, candidates: List[Configuration]) -> List[float]:
        """
        Predicts the performance of given candidates using the LLM.

        Args:
            candidates (List[Configuration]): List of configurations to evaluate.

        Returns:
            List[float]: List of predicted performance metrics for the configurations.
        """
        inputs = [{"configuration": candidate.to_dict()} for candidate in candidates]
        return self.predict_performance(inputs, self.continous_evaluation_prompt_template, self.continous_evaluation_prompt_type)

    def predict_performance(self, inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                            evaluation_type: str) -> List[float]:
        """
        Predicts the performance metrics for given inputs using the LLM.

        Args:
            inputs (List[Dict[str, str]]): List of inputs for the LLM.
            prompt_template (ChatPromptTemplate): Template for the evaluation prompt.
            evaluation_type (str): Type of evaluation prompt ('restricted' or 'unrestricted').

        Returns:
            List[float]: List of predicted performance metrics for the inputs.
        """
        parser = JsonOutputParser()
        predicted_performances = generate_llm_response(
            inputs,
            prompt_template,
            self.llm,
            parser
        )

        if evaluation_type == "restricted":
            # Ensure the predicted performances are within a reasonable range
            predicted_performances = [max(0.0, min(1.0, performance)) for performance in predicted_performances]

        return predicted_performances

    def add_performance_predictions_to_history(self, candidates, predicted_performances):
        """
        Adds the predicted performance metrics for candidates to the history.

        Args:
            candidates (List[Configuration]): List of candidate configurations.
            predicted_performances (List[float]): List of predicted performance metrics.
        """
        for candidate, performance in zip(candidates, predicted_performances):
            self.history.add_performance(candidate, performance)

    def predict_performance_for_candidates_with_history(self, candidates: List[Configuration]) -> List[float]:
        """
        Predicts the performance of given candidates by considering their history.

        Args:
            candidates (List[Configuration]): List of configurations to evaluate.

        Returns:
            List[float]: List of predicted performance metrics for the configurations.
        """
        predicted_performances = self.predict_performance_for_candidates(candidates)
        self.add_performance_predictions_to_history(candidates, predicted_performances)
        return predicted_performances

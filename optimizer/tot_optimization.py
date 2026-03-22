"""
This module provides the implementation of the ToTOptimizer class, which is designed for optimizing configurations
based on performance metrics predicted by a language model. The ToTOptimizer class utilizes various prompt templates
to generate initial candidates, modify them, and evaluate their performance at different fidelity levels. The optimization
process involves iterative refinement and performance evaluation to find the best configuration for a given problem.

Dependencies:
- langchain_core: For prompt templates and output parsing.
- wandb: For logging performance metrics.
- llm: For interacting with the language model.
- utils: For configuration, evaluation, history, and helper functions.
"""

from __future__ import annotations

import math
from typing import Dict, Any, List, Tuple, Callable

import wandb
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm import tqdm

from llm import init_ollama, generate_chained_llm_response, generate_llm_response
from utils.configurations import Configuration
from utils.evaluations import Evaluation
from utils.helpers import performances_to_str
from utils.history import History, ChatHistory
from utils.parsers import OperatorParser


class ToTOptimizer:
    """
    The ToTOptimizer class manages the optimization of configurations using a language model. It generates initial candidates,
    modifies them iteratively, and evaluates their performance at various fidelity levels to find the optimal configuration
    for a given problem.

    Attributes:
        fidelity_type (str): Type of fidelity used for optimization (e.g., 'epochs').
        initial_fidelity (int): Initial fidelity level.
        remaining_fidelities (List[int]): List of remaining fidelity levels.
        initial_population_size (int): Initial population size.
        remaining_population_sizes (List[int]): List of remaining population sizes.
        initial_candidates_to_generate (int): Number of initial candidates to generate.
        remaining_candidates_to_generate (List[int]): List of numbers of candidates to generate at each fidelity level.
        initial_evaluation_prompt_type (str): Type of initial evaluation prompt (e.g., 'restricted' or 'unrestricted').
        generation_prompt_template (ChatPromptTemplate): Template for generating initial candidates.
        initial_evaluation_prompt_template (ChatPromptTemplate): Template for initial evaluation of candidates.
        continous_evaluation_prompt_type (str): Type of continuous evaluation prompt (e.g., 'restricted' or 'unrestricted').
        modification_prompt_template (ChatPromptTemplate): Template for modifying candidates.
        modification_prompt_type (str): Type of modification prompt (e.g., 'full_config' or 'change_operators').
        continous_evaluation_prompt_template (ChatPromptTemplate): Template for continuous evaluation of candidates.
        problem (Callable[[Configuration, int], float]): Function to evaluate the performance of a configuration.
        best_configuration (Configuration | None): The best configuration found during optimization.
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
            evaluation_repair_template: ChatPromptTemplate,
            problem: Callable[[Configuration, int, str, int, int], float],
            fidelity_type: str = "epochs",
            fidelity_levels: Tuple[int] | List[int] = (2, 5, 10, 20),
            population_sizes: Tuple[int] | List[int] = (100, 40, 10, 5),
            candidates_to_generate: Tuple[int] | List[int] = (150, 60, 20, 10),
            num_parents_to_use: int = 1,
            epochs: int = 20,
            seed: int = 42,
            val_split: int = 0
    ):
        """
        Initializes the ToTOptimizer with the given parameters.

        Args:
            llm_params (Dict[str, Any]): Dictionary containing the parameters to initialize the LLM model.
            generation_prompt_template (ChatPromptTemplate): Template used to generate the initial candidates.
            initial_evaluation_prompt_template (ChatPromptTemplate): Template used to evaluate the initial candidates.
            modification_prompt_template (ChatPromptTemplate): Template used to generate modifications for the
             candidates.
            modification_prompt_type (str): Type of the modification prompt (either 'full_config' or 'change_operators').
            continous_evaluation_prompt_template (ChatPromptTemplate): Template used for continuous evaluation of
             candidates.
            initial_evaluation_prompt_type (str): Type of evaluation prompt for the initial optimization
             (either "restricted" or "unrestricted").
            continous_evaluation_prompt_type (str): Type of evaluation prompt for continuous optimization
             (either "restricted" or "unrestricted").
            evaluation_repair_template (ChatPromptTemplate): Template used for the JSON output repair of the
             performance evaluation.
            problem (Callable[[Configuration, int, str, int, int], float]): Function that evaluates the performance of
             a configuration at a given fidelity level.
            fidelity_type (str, optional): Type of fidelity for the optimization. Defaults to "epochs".
            fidelity_levels (Tuple[int] | List[int], optional): List of fidelity levels to use for the optimization
             process. Defaults to (2, 5, 10, 20).
            population_sizes (Tuple[int] | List[int], optional): List of population sizes to use at each fidelity level.
             Defaults to (100, 40, 10, 5).
            candidates_to_generate (Tuple[int] | List[int], optional): List of numbers of candidates to generate at
             each fidelity level. Defaults to (150, 60, 20, 10).
            num_parents_to_use (int, optional): Number of parents to use for generating modifications. Defaults to 1.
            epochs (int, optional): Number of epochs to train the model for if the fidelity type is not 'epochs'.
             Defaults to 20.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
            val_split (int, optional): Validation split. Defaults to 0.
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
        self.evaluation_repair_template = evaluation_repair_template
        self.num_parents_to_use = num_parents_to_use
        self.problem = problem
        self.epochs = epochs
        self.seed = seed
        self.val_split = val_split
        self.top_3_candidates = []

        # initialize the LLM model
        self.llm = init_ollama(**llm_params, model_kwargs={"seed": seed})

        # initialize the history which keeps track of the performance of the candidates and how they were generated
        self.history = History()

        self.chat_history = ChatHistory()

        wandb.config.update({
            "llm_params": llm_params,
            "generation_prompt_template": generation_prompt_template,
            "initial_evaluation_prompt_template": initial_evaluation_prompt_template,
            "modification_prompt_template": modification_prompt_template,
            "modification_prompt_type": modification_prompt_type,
            "continous_evaluation_prompt_template": continous_evaluation_prompt_template,
            "initial_evaluation_prompt_type": initial_evaluation_prompt_type,
            "continous_evaluation_prompt_type": continous_evaluation_prompt_type,
            "problem": problem,
            "fidelity_type": fidelity_type,
            "fidelity_levels": fidelity_levels,
            "population_sizes": population_sizes,
            "candidates_to_generate": candidates_to_generate,
            "epochs": epochs,
            "num_parents_to_use": num_parents_to_use,
            "seed": seed,
        })

        # print information about the configuration
        print("Initialized ToTOptimizer with the following configuration:")
        print(f"LLM parameters: {llm_params}")
        print(f"Modification prompt type: {modification_prompt_type}")
        print(f"Initial evaluation prompt type: {initial_evaluation_prompt_type}")
        print(f"Continous evaluation prompt type: {continous_evaluation_prompt_type}")
        print(f"Problem: {problem}")
        print(f"Fidelity type: {fidelity_type}")
        print(f"Fidelity levels: {fidelity_levels}")
        print(f"Population sizes: {population_sizes}")
        print(f"Candidates to generate: {candidates_to_generate}")
        print(f"Number of parents to use: {num_parents_to_use}")
        print(f"Epochs: {epochs}")
        print(f"Seed: {seed}")

    def create_candidate_from_dict(self, candidate_dict: Dict[str, Any]) -> Configuration:
        """
        Creates a Configuration object from a dictionary.

        Args:
            candidate_dict (Dict[str, Any]): Dictionary containing the configuration parameters.

        Returns:
            Configuration: The created Configuration object.
        """
        return Configuration(candidate_dict, seed=self.seed)

    def add_to_chat_history(self, prompts: List[str], responses: List[str]):
        for input_dict, response in zip(prompts, responses):
            self.chat_history.add(
                prompt=str(self.generation_prompt_template.format(**input_dict)),
                response=str(response)
            )

    def generate_initial_candidates(self) -> List[Configuration]:
        """
        Generates the initial candidates using the LLM.

        Returns:
            List[Configuration]: List of initial candidate configurations.
        """
        # generate self.initial_candidates_to_generate candidates
        parser = JsonOutputParser()

        llm_inputs = [{} for _ in range(self.initial_candidates_to_generate)]

        candidates, responses = generate_chained_llm_response(
            llm_inputs,
            self.generation_prompt_template,
            self.llm,
            parser
        )

        self.add_to_chat_history(llm_inputs, responses)

        # convert the candidates to Configuration objects
        candidates = [self.create_candidate_from_dict(candidate) for candidate in candidates]

        # add the candidates to the history
        for candidate in candidates:
            self.history.add_item(candidate, "initial_generation")

        return candidates

    def generate_modifications_for_candidates(self, candidates: List[Configuration], candidates_to_generate: int) -> \
            List[Configuration]:
        """
        Generates modifications for the given candidates using the LLM.

        Args:
            candidates (List[Configuration]): List of configurations to modify.
            candidates_to_generate (int): Number of modifications to generate in total.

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

        number_of_modifications_per_candidate = math.ceil(candidates_to_generate / self.num_parents_to_use)
        generated_modified_configurations = []
        for candidate in candidates[:self.num_parents_to_use]:
            inputs = []
            history = self.collect_history_for_candidate(candidate)

            trace = self.build_trace_string_from_history(history)

            for _ in range(number_of_modifications_per_candidate):
                inputs.append({"trace": trace})

            modifications, responses = generate_chained_llm_response(
                inputs,
                self.modification_prompt_template,
                self.llm,
                parser
            )

            self.add_to_chat_history(inputs, responses)

            # build the new configurations from the modifications
            if self.modification_prompt_type == "full_config":
                modified_candidates = [self.create_candidate_from_dict(modification) for modification in modifications]
            elif self.modification_prompt_type == "change_operators":
                modified_candidates = ToTOptimizer.apply_operators(modifications, candidate)

            generated_modified_configurations += modified_candidates

            # add the modified candidates to the history with their parent configurations
            for modified_candidate in modified_candidates:
                self.history.add_item(modified_candidate, "modification", candidate)

            if len(generated_modified_configurations) >= candidates_to_generate:
                break

        return generated_modified_configurations

    def build_trace_string_from_history(self, history: List[Tuple[Configuration, Any]]) -> str:
        """
        Builds a trace string representation from the candidate's history.

        Args:
            history (List[Tuple[Configuration, Any]]): List of history entries, where each entry
             is a tuple of a candidate and its performances.

        Returns:
            str: String representation of the trace.
        """
        # build the string representation of the trace from oldest to newest
        trace = "\n".join(
            [f"{candidate}\n Performances: {performances_to_str(performances, self.fidelity_type)}" for
             candidate, performances in history[::-1]])
        return trace

    def collect_history_for_candidate(self, candidate: Configuration) -> List[Tuple[Configuration, Any]]:
        """
        Collects the history of a candidate including its parent configurations and performance.

        Args:
            candidate (Configuration): The candidate configuration to collect history for.

        Returns:
            List[Tuple[Configuration, Any]]: List of tuples containing configurations and their performances.
        """
        # produce a trace string from the candidate including its parent configurations and performance
        history = []
        current_candidate = candidate
        while current_candidate is not None:
            history.append((current_candidate, self.history[current_candidate].performances))
            current_candidate = self.history[current_candidate].parent
        return history

    @staticmethod
    def apply_operators(modifications: List[Tuple[str, List[Any], Dict[str, Any]]], candidate: Configuration) -> \
            List[Configuration]:
        """
        Applies the given modifications to a candidate configuration to generate modified configurations.

        Args:
            modifications (List[Tuple[str, List[Any], Dict[str, Any]]]): List of modifications to apply.
            candidate (Configuration): The candidate configuration to apply the modifications to.

        Returns:
            List[Configuration]: List of modified configurations.
        """
        modified_configurations = []
        for modification in modifications:
            modified_configurations.append(Configuration.apply_change_operators(candidate, modification))
        return modified_configurations

    def predict_performance_for_candidates(self, candidates: List[Configuration]) -> List[float]:
        """
        Predicts the performance of the given candidates using the LLM.

        Args:
            candidates (List[Configuration]): List of configurations to evaluate.

        Returns:
            List[float]: List of predicted performance metrics for the configurations.
        """
        inputs = [{"candidate": str(candidate)} for candidate in candidates]
        predicted_performances = self.predict_performance(inputs, self.initial_evaluation_prompt_template,
                                                          evaluation_type=self.initial_evaluation_prompt_type)

        self.add_performance_predictions_to_history(candidates, predicted_performances)

        return predicted_performances

    def predict_performance(self, inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                            evaluation_type: str) -> List[float]:
        """
        Predicts the performance of given inputs using the LLM.

        Args:
            inputs (List[Dict[str, str]]): List of inputs for the LLM.
            prompt_template (ChatPromptTemplate): Template used for evaluating the performance.
            evaluation_type (str): Type of evaluation (either "restricted" or "unrestricted").

        Returns:
            List[float]: List of predicted performance metrics.
        """
        # Evaluate candidates using the LLM
        parser = JsonOutputParser()
        evaluations, responses = generate_llm_response(
            inputs,
            prompt_template,
            self.llm,
            parser=parser
        )

        self.add_to_chat_history(inputs, responses)

        for i in range(len(evaluations)):
            e = evaluations[i]
            if isinstance(e, tuple):
                response = \
                    generate_llm_response([{"output": e[0]}], self.evaluation_repair_template, self.llm, parser=parser)[
                        0][0]
                if not isinstance(response, dict):
                    evaluations[i] = {"performance": 0.0}
                else:
                    evaluations[i] = response

        if evaluation_type == "unrestricted":
            evaluations = [Evaluation(e, weights={"performance_potential": 1.0}) for e in evaluations]
        else:
            evaluations = [Evaluation(e) for e in evaluations]
        predicted_performances = [e.performance() for e in evaluations]

        return predicted_performances

    def add_performance_predictions_to_history(self, candidates: List[Configuration],
                                               predicted_performances: List[float]):
        """
        Adds performance predictions to the history.

        Args:
            candidates (List[Configuration]): List of configurations for which predictions were made.
            predicted_performances (List[float]): List of predicted performance metrics.
        """
        for candidate, performance_prediction in zip(candidates, predicted_performances):
            if candidate not in self.history:
                self.history[candidate] = []
            self.history[candidate].add_performance_prediction(performance_prediction)

    def predict_performance_for_candidates_with_history(self, candidates: List[Configuration]) -> List[float]:
        """
        Predicts the performance of the given candidates considering their history.

        Args:
            candidates (List[Configuration]): List of configurations to evaluate.

        Returns:
            List[float]: List of predicted performance metrics for the configurations.
        """
        # build the inputs by generating a history for each candidate and its performance
        inputs = []
        for candidate in candidates:
            history = self.collect_history_for_candidate(candidate)
            trace = self.build_trace_string_from_history(history)
            inputs.append({"trace": trace, "candidate": str(candidate)})

        predicted_performances = self.predict_performance(inputs, self.continous_evaluation_prompt_template,
                                                          evaluation_type=self.continous_evaluation_prompt_type)

        self.add_performance_predictions_to_history(candidates, predicted_performances)

        return predicted_performances

    def evaluate_candidates(self, candidates: List[Configuration], fidelity: int) -> List[float]:
        """
        Evaluates the performance of candidates using a given fidelity level.

        Args:
            candidates (List[Configuration]): List of configurations to evaluate.
            fidelity (int): Fidelity level to use for evaluation.

        Returns:
            List[float]: List of performance metrics for the configurations.
        """
        performances = []
        for candidate in tqdm(candidates):
            performance = self.problem(candidate, fidelity, self.fidelity_type, self.val_split, self.epochs)
            performances.append(performance)

        # add the evaluations to the history
        for candidate, performance in zip(candidates, performances):
            self.history[candidate].add_evaluation(performance, fidelity)

        # log the performance of the candidates to wandb
        for candidate, performance in zip(candidates, performances):
            # log
            wandb.log(
                {"training_acc": performance[1], "validation_acc": performance[0]})

            # log per model
            # wandb.log(
            #     {f"training_acc_{str(candidate)}": performance[1], f"validation_acc_{str(candidate)}": performance[0]})

        # update the top 3 candidates
        for candidate, performance in zip(candidates, performances):
            if len(self.top_3_candidates) < 3:
                self.top_3_candidates.append((candidate, performance))
                self.top_3_candidates = sorted(self.top_3_candidates, key=lambda x: x[1], reverse=True)
            else:
                if performance[0] > self.top_3_candidates[0][1][0]:
                    self.top_3_candidates[0] = (candidate, performance)
                elif performance[0] > self.top_3_candidates[1][1][0]:
                    self.top_3_candidates[1] = (candidate, performance)
                elif performance[0] > self.top_3_candidates[2][1][0]:
                    self.top_3_candidates[2] = (candidate, performance)

        # remove the train accuracy
        performances = [p[0] for p in performances]

        print(f"Top 3 candidates: {self.top_3_candidates}")

        return performances

    def optimize(self) -> Configuration:
        """
        Optimizes configurations based on performance metrics using iterative refinement at various fidelity levels.

        Returns:
            Configuration: The best configuration found during optimization.
        """
        # generate initial configuration candidates
        print("Starting optimization by generating initial candidates.")
        candidate_configurations = self.generate_initial_candidates()
        print(f"Generated {len(candidate_configurations)} initial candidates.")

        # evaluate and rank the candidates using the LLM model
        print("Predicting performance of initial candidates.")
        predicted_performances = self.predict_performance_for_candidates(candidate_configurations)
        print("Predicted performances for initial candidates.")

        # filter out the candidates and train the model on the remaining candidates using the lowest fidelity
        sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1],
                                   reverse=True)
        population = sorted_candidates[:self.initial_population_size]
        population = [candidate for candidate, _ in population]
        print(f"Filtered out the best {len(population)} candidates.")
        print(f"""Training on the best {len(population)} candidates using the lowest fidelity of {self.initial_fidelity}
         {self.fidelity_type}.""")

        evaluation_results = self.evaluate_candidates(population, self.initial_fidelity)
        print("Evaluation done.")

        # go through the different fidelity levels, ask the LLM to modify the candidates, filter them and train on the
        # next fidelity level
        for fidelity, population_size, candidates_to_generate in zip(
                self.remaining_fidelities,
                self.remaining_population_sizes,
                self.remaining_candidates_to_generate
        ):
            print(f"Starting optimization for fidelity level {fidelity} {self.fidelity_type}.")

            # generate modifications for candidates
            print(f"Generating {candidates_to_generate} modifications.")
            candidate_configurations = self.generate_modifications_for_candidates(population, candidates_to_generate)
            print(f"Generated {len(candidate_configurations)} modifications.")

            # evaluate and rank the candidates using the LLM model/BO
            print("Predicting performances for the modifications.")
            predicted_performances = self.predict_performance_for_candidates_with_history(candidate_configurations)
            print("Predicted performances for modifications.")

            # filter out the candidates and train the model on the remaining candidates using the next fidelity
            sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1],
                                       reverse=True)
            population = sorted_candidates[:population_size]
            population = [candidate for candidate, _ in population]
            print(f"Filtered out the best {len(population)} candidates.")
            print(f"""Training on the best {len(population)} candidates using the fidelity of {fidelity}
             {self.fidelity_type}.""")
            print(population)
            evaluation_results = self.evaluate_candidates(population, fidelity)

        # evaluate the top 3 candidates on the highest fidelity level
        print("Evaluating the top 3 candidates on the highest fidelity level.")
        best_candidates = [candidate for candidate, _ in self.top_3_candidates]
        print(best_candidates)
        best_performances = self.evaluate_candidates(best_candidates, fidelity)

        # find the best configuration from the best candidates
        ordered_population = sorted(zip(best_candidates, best_performances), key=lambda x: x[1], reverse=True)
        self.best_configuration = ordered_population[0][0]
        print(f"Optimization finished. Best configuration: {self.best_configuration}.")
        print(f"Performance: {ordered_population[0][1]}")

        # save the history as a json file for further analysis
        self.history.save("history.json")

        # log the test performance and the top 3 candidate performances (validation)
        wandb.log({"test_acc": ordered_population[0][1]})
        for i, (candidate, performance) in enumerate(self.top_3_candidates):
            wandb.log({f"top_{i + 1}_validation_acc": performance})

        return self.best_configuration

    def optimize_without_ranking(self) -> Configuration:
        """
        Optimizes configurations using iterative refinement at various fidelity levels without ranking and filtering.

        Returns:
            Configuration: The best configuration found during optimization.
        """
        # generate initial configuration candidates
        print("Starting optimization by generating initial candidates.")
        candidate_configurations = self.generate_initial_candidates()
        print(f"Generated {len(candidate_configurations)} initial candidates.")

        # Directly evaluate the initial candidates without predicting performances
        print(f"""Training on {len(candidate_configurations)} initial candidates using the lowest fidelity of
         {self.initial_fidelity} {self.fidelity_type}.""")
        evaluation_results = self.evaluate_candidates(candidate_configurations, self.initial_fidelity)
        print("Initial evaluation done.")

        # go through the different fidelity levels, ask the LLM to modify the candidates,
        # and train on the next fidelity level
        for fidelity, population_size in zip(
                self.remaining_fidelities,
                self.remaining_population_sizes,
        ):
            print(f"Starting optimization for fidelity level {fidelity} {self.fidelity_type}.")

            # generate modifications for candidates
            print(f"Generating modifications.")
            candidate_configurations = self.generate_modifications_for_candidates(candidate_configurations,
                                                                                  self.initial_candidates_to_generate)
            print(f"Generated {len(candidate_configurations)} modifications.")

            # Directly evaluate the modifications without predicting performances
            print(f"""Training on {len(candidate_configurations)} candidates using the fidelity of {fidelity}
             {self.fidelity_type}.""")
            evaluation_results = self.evaluate_candidates(candidate_configurations, fidelity)
            print("Evaluation done.")

        # evaluate all candidates on the highest fidelity level to find the best configuration
        print("Evaluating all candidates on the highest fidelity level.")
        best_performances = self.evaluate_candidates(candidate_configurations, fidelity)

        # find the best configuration from all candidates
        ordered_population = sorted(zip(candidate_configurations, best_performances), key=lambda x: x[1], reverse=True)
        self.best_configuration = ordered_population[0][0]
        print(f"Optimization finished. Best configuration: {self.best_configuration}.")
        print(f"Performance: {ordered_population[0][1]}")

        # save the history as a json file for further analysis
        self.history.save("history.json")

        return self.best_configuration

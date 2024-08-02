from __future__ import annotations

import json
from typing import Dict, Any, List, Tuple, Callable

import torch
import torch.nn as nn
import torch.optim as optim
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from tqdm import tqdm

import wandb
from llm import init_ollama, generate_chained_llm_response, generate_llm_response, OperatorParser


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
        self.dropout_rate = config_dict["dropout_rate"]

        # initialize the optimizer specific parameters
        self.beta1 = None
        self.beta2 = None
        self.amsgrad = None
        self.momentum = None
        self.nesterov = None

        # set the optimizer specific parameters for the chosen optimizer
        if self.optimizer in ["adam", "adamw"]:
            self.beta1 = config_dict["beta1"]
            self.beta2 = config_dict["beta2"]
            self.amsgrad = config_dict["amsgrad"]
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
            "droput_rate": self.dropout_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "amsgrad": self.amsgrad,
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "weight_decay": self.weight_decay
        }

    def __str__(self) -> str:
        return json.dumps(self.to_dict())

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other):
        if not isinstance(other, Configuration):
            return False
        return (
            self.conv_layer_channels == other.conv_layer_channels and
            self.conv_layer_kernel_sizes == other.conv_layer_kernel_sizes and
            self.conv_layer_batch_norm == other.conv_layer_batch_norm and
            self.pooling_type == other.pooling_type and
            self.pooling_size == other.pooling_size and
            self.fc_layer_units == other.fc_layer_units and
            self.learning_rate == other.learning_rate and
            self.batch_size == other.batch_size and
            self.optimizer == other.optimizer and
            self.dropout_rate == other.dropout_rate and
            self.beta1 == other.beta1 and
            self.beta2 == other.beta2 and
            self.amsgrad == other.amsgrad and
            self.momentum == other.momentum and
            self.nesterov == other.nesterov and
            self.weight_decay == other.weight_decay
        )

    def __hash__(self):
        # Convert lists to tuples for hashing, since lists are mutable and not hashable
        return hash((
            tuple(self.conv_layer_channels),
            tuple(self.conv_layer_kernel_sizes),
            self.conv_layer_batch_norm,
            self.pooling_type,
            self.pooling_size,
            tuple(self.fc_layer_units),
            self.learning_rate,
            self.batch_size,
            self.optimizer,
            self.dropout_rate,
            self.beta1,
            self.beta2,
            self.amsgrad,
            self.momentum,
            self.nesterov,
            self.weight_decay
        ))

    def create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        if self.optimizer == "adam":
            return optim.Adam(model.parameters(), lr=self.learning_rate, betas=(self.beta1, self.beta2),
                              weight_decay=self.weight_decay, amsgrad=self.amsgrad)
        elif self.optimizer == "adamw":
            return optim.AdamW(model.parameters(), lr=self.learning_rate, betas=(self.beta1, self.beta2),
                               weight_decay=self.weight_decay, amsgrad=self.amsgrad)
        elif self.optimizer == "sgd":
            return optim.SGD(model.parameters(), lr=self.learning_rate, momentum=self.momentum, nesterov=self.nesterov,
                             weight_decay=self.weight_decay)
        else:
            raise ValueError(f"Invalid optimizer: {self.optimizer}")

    def create_pytorch_model(self, input_size=(28, 28)):
        layers = []
        input_channels = 3  # Assuming RGB images as input

        current_height, current_width = input_size

        # Add convolutional layers
        for out_channels, kernel_size in zip(self.conv_layer_channels, self.conv_layer_kernel_sizes):
            layers.append(nn.Conv2d(input_channels, out_channels, kernel_size))
            if self.conv_layer_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            if self.pooling_type == "max":
                layers.append(nn.MaxPool2d(self.pooling_size))
                current_height = (current_height - self.pooling_size) // self.pooling_size + 1
                current_width = (current_width - self.pooling_size) // self.pooling_size + 1
            elif self.pooling_type == "avg":
                layers.append(nn.AvgPool2d(self.pooling_size))
                current_height = (current_height - self.pooling_size) // self.pooling_size + 1
                current_width = (current_width - self.pooling_size) // self.pooling_size + 1
            input_channels = out_channels

        # Flatten layer
        layers.append(nn.Flatten())

        # Add fully connected layers
        input_dim = input_channels * current_height * current_width
        for units in self.fc_layer_units:
            layers.append(nn.Linear(input_dim, units))
            layers.append(nn.Dropout(self.dropout_rate))
            layers.append(nn.ReLU())
            input_dim = units

        # Add final output layer (assuming classification task with 10 classes)
        layers.append(nn.Linear(input_dim, 5))

        # Create the model
        model = nn.Sequential(*layers)
        return model

    def change_number_of_filters(self, new_filter_sizes: List[int],
                                 **kwargs):  # kwargs to allow for additional arguments that are just ignored for stability
        # check if the number of filters is the same (otherwise the number of kernel sizes would not match anymore)
        if len(new_filter_sizes) != len(self.conv_layer_kernel_sizes):
            return  # do nothing and ignore the change
        self.conv_layer_channels = new_filter_sizes

    def change_kernel_sizes(self, new_kernel_sizes: List[int], **kwargs):
        # check if the number of kernel sizes is the same (otherwise the number of filters would not match anymore)
        if len(new_kernel_sizes) != len(self.conv_layer_channels):
            return
        self.conv_layer_kernel_sizes = new_kernel_sizes

    def add_conv_layer(self, number_of_filters: int, kernel_size: int, **kwargs):
        self.conv_layer_channels.append(number_of_filters)
        self.conv_layer_kernel_sizes.append(kernel_size)

    def remove_conv_layer(self, index_of_layer_to_remove: int, **kwargs):
        # check if the index is valid and ignore the change otherwise
        if index_of_layer_to_remove >= len(self.conv_layer_channels):
            return
        self.conv_layer_channels.pop(index_of_layer_to_remove)
        self.conv_layer_kernel_sizes.pop(index_of_layer_to_remove)

    def remove_batch_normalization(self, **kwargs):
        self.conv_layer_batch_norm = False

    def add_batch_normalization(self, **kwargs):
        self.conv_layer_batch_norm = True

    def switch_pooling_type(self, **kwargs):
        if self.pooling_type == "max":
            self.pooling_type = "avg"
        elif self.pooling_type == "avg":
            self.pooling_type = "max"

    def change_hidden_units(self, list_of_unit_numbers: List[int], **kwargs):
        self.fc_layer_units = list_of_unit_numbers

    def add_fully_conntected_layer(self, number_of_units: int, **kwargs):
        self.fc_layer_units.append(number_of_units)

    def remove_fully_connected_layer(self, index_of_layer: int, **kwargs):
        if index_of_layer >= len(self.fc_layer_units):
            return
        self.fc_layer_units.pop(index_of_layer)

    def change_dropout_rate(self, new_dropout_rate: float, **kwargs):
        self.dropout_rate = new_dropout_rate

    def change_learning_rate(self, new_learning_rate: float, **kwargs):
        self.learning_rate = new_learning_rate

    def change_batch_size(self, new_batch_size: int, **kwargs):
        self.batch_size = new_batch_size

    def change_optimizer(self, new_optimizer: str, dict_of_hyperparameters_of_optimizer: Dict[str, Any], **kwargs):
        self.optimizer = new_optimizer
        if new_optimizer in ["adam", "adamw"]:
            self.beta1 = dict_of_hyperparameters_of_optimizer["beta1"]
            self.beta2 = dict_of_hyperparameters_of_optimizer["beta2"]
            self.amsgrad = dict_of_hyperparameters_of_optimizer["amsgrad"]
        elif new_optimizer == "sgd":
            self.momentum = dict_of_hyperparameters_of_optimizer["momentum"]
            self.nesterov = dict_of_hyperparameters_of_optimizer["nesterov"]

    @staticmethod
    def apply_change_operators(config: Configuration, change_operators: List[Tuple[str, List[Any], Dict[str, Any]]]):
        """
        Applies the change operators to the configuration. It does not modify the configuration in place but returns a new configuration.
        """
        new_config = Configuration(config.to_dict())
        for operator, args, kwargs in change_operators:
            getattr(new_config, operator)(*args, **kwargs)
        return new_config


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

    def __getitem__(self, item: Configuration):
        return self.history[item]

    def __contains__(self, item: Configuration):
        return item in self.history


def performances_to_str(performances: List[Tuple[float, int]], fidelity_type) -> str:
    return "\n".join(
        [f"Accuracy {performance} at fidelity: {fidelity} {fidelity_type}" for performance, fidelity in performances])


class ToTOptimizer:
    def __init__(
            self,
            llm_params: Dict[str, Any],
            generation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_template: ChatPromptTemplate,
            modification_prompt_template: ChatPromptTemplate,
            modification_prompt_type: str,
            continous_evaluation_prompt_template: ChatPromptTemplate,
            initial_evaluation_prompt_type: str,
            problem: Callable[[Configuration, int, str, int], float],
            continous_evaluation_prompt_type: str,
            fidelity_type: str = "epochs",
            fidelity_levels: Tuple[int] | List[int] = (2, 5, 10, 20),
            population_sizes: Tuple[int] | List[int] = (100, 40, 10, 5),
            candidates_to_generate: Tuple[int] | List[int] = (150, 60, 20, 10),
            epochs: int = 20,
    ):
        """
        Args:
            llm_params: Dictionary containing the parameters to initialize the LLM model.
            generation_prompt_template: ChatPromptTemplate that is used to generate the initial candidates.
            initial_evaluation_prompt_template: ChatPromptTemplate that is used to evaluate the initial candidates.
            modification_prompt_template: ChatPromptTemplate that is used to generate modifications for the candidates.
            modification_prompt_type: Type of the modification prompt (either 'full_config' or 'change_operators')
            continous_evaluation_prompt_template: ChatPromptTemplate that is used to evaluate the candidates at different fidelity levels
            initial_evaluation_prompt_type: Type of evaluation prompt to use for the optimization (either "restricted" or "unrestricted").
            continous_evaluation_prompt_type: Type of evaluation prompt to use for the optimization (either "restricted" or "unrestricted").
            problem: Function that takes a configuration and a fidelity level and returns the performance of the configuration on the problem.
            fidelity_type: The type of fidelity to use for the optimization.
            fidelity_levels: List of integers representing the budget at each fidelity level.
            population_sizes: List of integers representing the population size at each fidelity level.
            candidates_to_generate: List of integers representing the number of candidates to generate at each fidelity level.
            epochs: Number of epochs to train the model for if the fidelity is not set to epochs. Default is 20.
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
        self.epochs = epochs
        self.best_configuration = None

        # initialize the LLM model
        self.llm = init_ollama(**llm_params)

        # initialize the history which keeps track of the performance of the candidates and how they were generated
        self.history = History()

        # initialize wandb
        wandb.init(project="tot-optimization")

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
            "epochs": epochs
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
        print(f"Epochs: {epochs}")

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
        # build the string representation of the trace from oldest to newest
        trace = "\n".join(
            [f"{candidate}\n Performances: {performances_to_str(performances, self.fidelity_type)} for " for
             candidate, performances in history[::-1]])
        return trace

    def collect_history_for_candidate(self, candidate):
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
        Applies the operators to the candidate configuration to generate the modified configurations.

        Args:
            modifications: List of modifications to apply to the candidate configuration.
            candidate: The candidate configuration to apply the modifications to.

        Returns:
            List of modified configurations.
        """
        modified_configurations = []
        for modification in modifications:
            modified_configurations.append(Configuration.apply_change_operators(candidate, modification))
        return modified_configurations

    def predict_performance_for_candidates(self, candidates: List[Configuration]) -> List[float]:
        """
        Evaluates the candidates by calling the LLM to predict the performance of the given candidates.

        Args:
            candidates: List of configurations to evaluate.

        Returns:
            List of predicted performance metrics for the given candidates.
        """
        inputs = [{"candidate": str(candidate)} for candidate in candidates]
        predicted_performances = self.predict_performance(inputs, self.initial_evaluation_prompt_template,
                                                          evaluation_type=self.initial_evaluation_prompt_type)

        self.add_performance_predictions_to_history(candidates, predicted_performances)

        return predicted_performances

    def predict_performance(self, inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                            evaluation_type: str) -> List[float]:
        """
               Evaluates the candidates by calling the LLM to predict the performance for the given inputs.

               Args:
                   inputs: List of inputs for the LLM.

               Returns:
                   List of predicted performance metrics for the given inputs.
               """
        # Evaluate candidates using the LLM
        parser = JsonOutputParser()
        evaluations = generate_llm_response(
            inputs,
            prompt_template,
            self.llm,
            parser=parser
        )

        if evaluation_type == "unrestricted":
            evaluations = [Evaluation(e, weights={"performance_potential": 1.0}) for e in evaluations]
        else:
            evaluations = [Evaluation(e) for e in evaluations]
        predicted_performances = [e.performance() for e in evaluations]

        return predicted_performances

    def add_performance_predictions_to_history(self, candidates, predicted_performances):
        # Add performance predictions to the history
        for candidate, performance_prediction in zip(candidates, predicted_performances):
            if candidate not in self.history:
                self.history[candidate] = []
            self.history[candidate].add_performance_prediction(performance_prediction)

    def predict_performance_for_candidates_with_history(self, candidates: List[Configuration]) -> List[float]:
        """
        Evaluates the candidates by calling the LLM to predict the performance of the given candidates.

        Args:
            candidates: List of configurations to evaluate.

        Returns:
            List of predicted performance metrics for the given candidates.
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
        Evaluate the candidates using the given fidelity level on the problem.
        """
        performances = []
        for candidate in tqdm(candidates):
            performance = self.problem(candidate, fidelity, self.fidelity_type, self.epochs)
            performances.append(performance)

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
        print("Starting optimization by generating initial candidates.")
        # generate inital configuration candidates
        candidate_configurations = self.generate_initial_candidates()

        print(f"Generated {len(candidate_configurations)} initial candidates.")
        print("Predicting performance of initial candidates.")
        # evaluate and rank the candidates using the LLM model
        predicted_performances = self.predict_performance_for_candidates(candidate_configurations)

        print("Predicted performances for initial candidates.")
        # filter out the candidates and train the model on the remaining candidates using the lowest fidelity
        sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1])
        population = sorted_candidates[:self.initial_population_size]
        print(f"Filtered out the best {len(population)} candidates.")
        print(
            f"Training on the best {len(population)} candidates using the lowest fidelity of {self.initial_fidelity} {self.fidelity_type}.")
        evaluation_results = self.evaluate_candidates([candidate for candidate, _ in population], self.initial_fidelity)
        print("Evaluation done.")

        # go through the different fidelity levels, ask the LLM to modify the candidates, filter them and train on the
        # next fidelity level
        for fidelity, population_size, candidates_to_generate in zip(
                self.remaining_fidelities,
                self.remaining_population_sizes,
                self.remaining_candidates_to_generate
        ):
            print(f"Starting optimization for fidelity level {fidelity} {self.fidelity_type}.")
            print(f"Generating {candidates_to_generate} modifications.")
            # generate modifications for candidates
            candidate_configurations = self.generate_modifications_for_candidates(population, candidates_to_generate)

            print(f"Generated {len(candidate_configurations)} modifications.")
            print("Predicting performances for the modifications.")
            # evaluate and rank the candidates using the LLM model/BO
            predicted_performances = self.predict_performance_for_candidates_with_history(candidate_configurations)

            print("Predicted performances for modifications.")
            # filter out the candidates and train the model on the remaining candidates using the next fidelity
            sorted_candidates = sorted(zip(candidate_configurations, predicted_performances), key=lambda x: x[1])
            population = sorted_candidates[:population_size]
            print(f"Filtered out the best {len(population)} candidates.")
            print(
                f"Training on the best {len(population)} candidates using the fidelity of {fidelity} {self.fidelity_type}.")
            evaluation_results = self.evaluate_candidates([candidate for candidate, _ in population], fidelity)

        # save the best configuration and return it
        ordered_population = sorted(
            [(candidate, evaluation) for candidate, evaluation in zip(population, evaluation_results)],
            key=lambda x: x[1])
        self.best_configuration = ordered_population[0][0]
        print(f"Optimization finished. Best configuration: {self.best_configuration}.")
        print(f"Performance: {ordered_population[0][1]}")

        return self.best_configuration

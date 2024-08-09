"""
This module defines the `Configuration` class, which represents a machine learning model configuration.

The `Configuration` class is used to encapsulate various hyperparameters and structural elements of a neural network. 
It provides methods for creating, modifying, and managing configurations, and supports conversion to and
from dictionary formats.

The class includes:
- Initialization with parameters from a dictionary.
- Conversion to a dictionary or string representation.
- Methods for creating a PyTorch model based on the configuration.
- Methods for modifying the configuration, such as adding or removing layers, changing hyperparameters, etc.

Imports:
- Various utilities from the `torch` library for building neural network layers.
- `json` for serialization.
- Typing utilities for type hints.
"""

from __future__ import annotations

import ast
import json
from typing import List, Dict, Any, Tuple

import torch
from torch import nn as nn, optim

from utils.helpers import set_seed
from utils.parsers import convert_ast_list_to_python_list

DEFAULT_CONFIG = {
    "conv_layer_channels": [64, 128, 256],
    "conv_layer_kernel_sizes": [3, 3, 3],
    "conv_layer_batch_norm": False,
    "pooling_type": "none",
    "fc_layer_units": [512, 128],
    "learning_rate": 0.001,
    "batch_size": 32,
    "optimizer": "adam",
    "dropout_rate": 0.5,
    "beta1": 0.9,
    "beta2": 0.999,
    "amsgrad": False,
    "momentum": 0.9,
    "nesterov": False,
    "weight_decay": 0
}


class Configuration:
    """
    Represents a machine learning model configuration.

    The Configuration class holds various hyperparameters and structural elements for a neural network. 
    It provides methods to modify the configuration and create a PyTorch model based on it.

    Attributes:
        conv_layer_channels (List[int]): Number of channels in each convolutional layer.
        conv_layer_kernel_sizes (List[int]): Kernel sizes for each convolutional layer.
        conv_layer_batch_norm (bool): Whether to use batch normalization in convolutional layers.
        pooling_type (str): Type of pooling ('max', 'avg', or 'none').
        fc_layer_units (List[int]): Number of units in each fully connected layer.
        learning_rate (float): Learning rate for the optimizer.
        batch_size (int): Batch size for training.
        optimizer (str): Optimizer type ('adam', 'adamw', 'sgd', etc.).
        dropout_rate (float): Dropout rate to be applied.
        beta1 (float | None): First beta parameter for 'adam' or 'adamw' optimizers.
        beta2 (float | None): Second beta parameter for 'adam' or 'adamw' optimizers.
        amsgrad (float | None): AMSGrad parameter for 'adam' or 'adamw' optimizers.
        momentum (float | None): Momentum parameter for 'sgd' optimizer.
        nesterov (bool | None): Whether to use Nesterov momentum for 'sgd' optimizer.
        weight_decay (float): Weight decay parameter.
        seed (int): Seed value for reproducibility.
    """

    def __init__(self, config_dict: dict, seed: int):
        """
        Initializes the Configuration object with parameters from a dictionary.

        Args:
            config_dict (dict): Dictionary containing configuration parameters.
            seed (int): Seed value for reproducibility.
        """

        if not isinstance(config_dict, dict):
            config_dict = {}

        # Access configuration values with defaults
        self.conv_layer_channels = config_dict.get("conv_layer_channels", DEFAULT_CONFIG["conv_layer_channels"])
        self.conv_layer_kernel_sizes = config_dict.get("conv_layer_kernel_sizes",
                                                       DEFAULT_CONFIG["conv_layer_kernel_sizes"])
        self.conv_layer_batch_norm = config_dict.get("conv_layer_batch_norm", DEFAULT_CONFIG["conv_layer_batch_norm"])
        self.pooling_type = config_dict.get("pooling_type", DEFAULT_CONFIG["pooling_type"])
        self.fc_layer_units = config_dict.get("fc_layer_units", DEFAULT_CONFIG["fc_layer_units"])
        self.learning_rate = config_dict.get("learning_rate", DEFAULT_CONFIG["learning_rate"])
        self.batch_size = config_dict.get("batch_size", DEFAULT_CONFIG["batch_size"])
        self.optimizer = config_dict.get("optimizer", DEFAULT_CONFIG["optimizer"])
        self.dropout_rate = config_dict.get("dropout_rate", DEFAULT_CONFIG["dropout_rate"])

        # Initialize optimizer-specific parameters
        self.beta1 = None
        self.beta2 = None
        self.amsgrad = None
        self.momentum = None
        self.nesterov = None

        # Set the optimizer-specific parameters based on the chosen optimizer
        if self.optimizer in ["adam", "adamw"]:
            self.beta1 = config_dict.get("beta1", DEFAULT_CONFIG["beta1"])
            self.beta2 = config_dict.get("beta2", DEFAULT_CONFIG["beta2"])
            self.amsgrad = config_dict.get("amsgrad", DEFAULT_CONFIG["amsgrad"])
        elif self.optimizer == "sgd":
            self.momentum = config_dict.get("momentum", DEFAULT_CONFIG["momentum"])
            self.nesterov = config_dict.get("nesterov", DEFAULT_CONFIG["nesterov"])

        self.weight_decay = config_dict.get("weight_decay", DEFAULT_CONFIG["weight_decay"])

        for key in DEFAULT_CONFIG:
            if not isinstance(getattr(self, key), type(DEFAULT_CONFIG[key])):
                setattr(self, key, DEFAULT_CONFIG[key])

        self.seed = seed

    def __str__(self) -> str:
        """
        Returns a string representation of the configuration.

        Returns:
            str: String representation of the configuration in JSON format.
        """
        return json.dumps(self.to_dict())

    def __repr__(self) -> str:
        """
        Returns a string representation of the configuration for debugging.

        Returns:
            str: Debug string representation of the configuration.
        """
        return str(self)

    def __eq__(self, other: Configuration) -> bool:
        """
        Compares two Configuration objects for equality.

        Args:
            other (Configuration): The other configuration to compare with.

        Returns:
            bool: True if the configurations are equal, otherwise False.
        """
        return self.to_dict() == other.to_dict()

    def __hash__(self):
        """
        Computes the hash value of the configuration.

        Returns:
            int: The hash value of the configuration
        """
        return hash((
            tuple(self.conv_layer_channels),
            tuple(self.conv_layer_kernel_sizes),
            self.conv_layer_batch_norm,
            self.pooling_type,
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

    def to_dict(self) -> dict:
        """
        Converts the configuration to a dictionary.

        Returns:
            dict: Dictionary representation of the configuration.
        """
        return {
            "conv_layer_channels": self.conv_layer_channels,
            "conv_layer_kernel_sizes": self.conv_layer_kernel_sizes,
            "conv_layer_batch_norm": self.conv_layer_batch_norm,
            "pooling_type": self.pooling_type,
            "fc_layer_units": self.fc_layer_units,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "dropout_rate": self.dropout_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "amsgrad": self.amsgrad,
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "weight_decay": self.weight_decay
        }

    def create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """
        Creates an optimizer for the given model based on the configuration.

        Args:
            model (nn.Module): The PyTorch model to optimize.

        Returns:
            torch.optim.Optimizer: The created optimizer.
        """
        if self.optimizer == "sgd":
            return optim.SGD(model.parameters(), lr=self.learning_rate, momentum=self.momentum, nesterov=self.nesterov,
                             weight_decay=self.weight_decay)
        elif self.optimizer == "adamw":
            return optim.AdamW(model.parameters(), lr=self.learning_rate, betas=(self.beta1, self.beta2),
                               weight_decay=self.weight_decay, amsgrad=self.amsgrad)
        else:
            return optim.Adam(model.parameters(), lr=self.learning_rate, betas=(self.beta1, self.beta2),
                              weight_decay=self.weight_decay, amsgrad=self.amsgrad)

    def create_pytorch_model(self, input_size=(28, 28)):
        """
        Creates a PyTorch model based on the configuration.

        Args:
            input_size (Tuple[int, int], optional): The size of the input images. Defaults to (28, 28).

        Returns:
            nn.Sequential: The constructed PyTorch model.
        """
        set_seed(self.seed)
        layers = []
        input_channels = 3  # Assuming RGB images as input

        # Calculate dimensions after convolutions and pooling
        current_size = input_size[0]  # Assume square input for simplicity

        # Add convolutional layers
        for out_channels, kernel_size in zip(self.conv_layer_channels, self.conv_layer_kernel_sizes):
            if kernel_size > current_size:
                break  # Skip if kernel size is larger than current size

            layers.append(nn.Conv2d(input_channels, out_channels, kernel_size))
            if self.conv_layer_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            input_channels = out_channels

            # Update size after convolution and max pooling
            current_size = (current_size - (kernel_size - 1)) // 2

        # Add adaptive average pooling layer
        if self.pooling_type == "avg":
            layers.append(nn.AdaptiveAvgPool2d(1))
            input_dim = input_channels
        else:
            # No adaptive pooling, calculate input_dim from current_size
            input_dim = input_channels * current_size * current_size

        # Flatten layer
        layers.append(nn.Flatten())

        # Add fully connected layers
        for units in self.fc_layer_units:
            layers.append(nn.Linear(input_dim, units))
            layers.append(nn.Dropout(self.dropout_rate))
            layers.append(nn.ReLU())
            input_dim = units

        # Add final output layer (assuming classification task with 5 classes)
        layers.append(nn.Linear(input_dim, 5))

        # Create the model
        model = nn.Sequential(*layers)
        return model

    def change_number_of_filters(self, new_filter_sizes: List[int], **kwargs):
        """
        Changes the number of filters in each convolutional layer.

        Args:
            new_filter_sizes (List[int]): List of new filter sizes for the convolutional layers.
            **kwargs: Additional arguments (ignored).
        """
        if isinstance(new_filter_sizes, ast.List):
            new_filter_sizes = convert_ast_list_to_python_list(new_filter_sizes)
        # handle nested list
        if isinstance(new_filter_sizes[0], list):
            new_filter_sizes = new_filter_sizes[0]
        if len(new_filter_sizes) != len(self.conv_layer_kernel_sizes):
            return  # Do nothing if the lengths do not match
        self.conv_layer_channels = new_filter_sizes

    def change_kernel_sizes(self, new_kernel_sizes: List[int], **kwargs):
        """
        Changes the kernel sizes for each convolutional layer.

        Args:
            new_kernel_sizes (List[int]): List of new kernel sizes for the convolutional layers.
            **kwargs: Additional arguments (ignored).
        """
        if isinstance(new_kernel_sizes, ast.List):
            new_kernel_sizes = convert_ast_list_to_python_list(new_kernel_sizes)
        if len(new_kernel_sizes) != len(self.conv_layer_channels):
            return  # Do nothing if the lengths do not match
        self.conv_layer_kernel_sizes = new_kernel_sizes

    def add_conv_layer(self, number_of_filters: int, kernel_size: int, **kwargs):
        """
        Adds a new convolutional layer with specified number of filters and kernel size.

        Args:
            number_of_filters (int): Number of filters for the new convolutional layer.
            kernel_size (int): Kernel size for the new convolutional layer.
            **kwargs: Additional arguments (ignored).
        """
        self.conv_layer_channels.append(number_of_filters)
        self.conv_layer_kernel_sizes.append(kernel_size)

    def remove_conv_layer(self, index_of_layer_to_remove: int, **kwargs):
        """
        Removes a convolutional layer at a specified index.

        Args:
            index_of_layer_to_remove (int): Index of the layer to remove.
            **kwargs: Additional arguments (ignored).
        """
        if index_of_layer_to_remove >= len(self.conv_layer_channels):
            return  # Do nothing if the index is out of range
        self.conv_layer_channels.pop(index_of_layer_to_remove)
        self.conv_layer_kernel_sizes.pop(index_of_layer_to_remove)

    def remove_batch_normalization(self, **kwargs):
        """
        Disables batch normalization in convolutional layers.

        Args:
            **kwargs: Additional arguments (ignored).
        """
        self.conv_layer_batch_norm = False

    def add_batch_normalization(self, **kwargs):
        """
        Enables batch normalization in convolutional layers.

        Args:
            **kwargs: Additional arguments (ignored).
        """
        self.conv_layer_batch_norm = True

    def switch_pooling_type(self, **kwargs):
        """
        Switches the type of pooling used in the convolutional layers.

        Args:
            **kwargs: Additional arguments (ignored).
        """
        if self.pooling_type == "none":
            self.pooling_type = "avg"
        elif self.pooling_type == "avg":
            self.pooling_type = "none"

    def change_hidden_units(self, list_of_unit_numbers: List[int], **kwargs):
        """
        Changes the number of units in fully connected layers.

        Args:
            list_of_unit_numbers (List[int]): List of new unit numbers for the fully connected layers.
            **kwargs: Additional arguments (ignored).
        """
        if isinstance(list_of_unit_numbers, ast.List):
            new_kernel_sizes = convert_ast_list_to_python_list(list_of_unit_numbers)
        self.fc_layer_units = list_of_unit_numbers

    def add_fully_connected_layer(self, number_of_units: int, **kwargs):
        """
        Adds a new fully connected layer with a specified number of units.

        Args:
            number_of_units (int): Number of units for the new fully connected layer.
            **kwargs: Additional arguments (ignored).
        """
        self.fc_layer_units.append(number_of_units)

    def remove_fully_connected_layer(self, index_of_layer: int, **kwargs):
        """
        Removes a fully connected layer at a specified index.

        Args:
            index_of_layer (int): Index of the layer to remove.
            **kwargs: Additional arguments (ignored).
        """
        if index_of_layer >= len(self.fc_layer_units):
            return  # Do nothing if the index is out of range
        self.fc_layer_units.pop(index_of_layer)

    def change_dropout_rate(self, new_dropout_rate: float, **kwargs):
        """
        Changes the dropout rate applied to the fully connected layers.

        Args:
            new_dropout_rate (float): New dropout rate.
            **kwargs: Additional arguments (ignored).
        """
        self.dropout_rate = new_dropout_rate

    def change_learning_rate(self, new_learning_rate: float, **kwargs):
        """
        Changes the learning rate for the optimizer.

        Args:
            new_learning_rate (float): New learning rate.
            **kwargs: Additional arguments (ignored).
        """
        self.learning_rate = new_learning_rate

    def change_batch_size(self, new_batch_size: int, **kwargs):
        """
        Changes the batch size for training.

        Args:
            new_batch_size (int): New batch size.
            **kwargs: Additional arguments (ignored).
        """
        self.batch_size = new_batch_size

    def change_optimizer(self, new_optimizer: str, dict_of_hyperparameters_of_optimizer: Dict[str, Any], **kwargs):
        """
        Changes the optimizer and updates the associated hyperparameters.

        Args:
            new_optimizer (str): The new optimizer to use ('adam', 'adamw', 'sgd', etc.).
            dict_of_hyperparameters_of_optimizer (Dict[str, Any]): Dictionary of hyperparameters for the new optimizer.
            **kwargs: Additional arguments (ignored).
        """
        self.optimizer = new_optimizer
        if new_optimizer in ["adam", "adamw"]:
            self.beta1 = dict_of_hyperparameters_of_optimizer.get("beta1", DEFAULT_CONFIG["beta1"])
            self.beta2 = dict_of_hyperparameters_of_optimizer.get("beta2", DEFAULT_CONFIG["beta2"])
            self.amsgrad = dict_of_hyperparameters_of_optimizer.get("amsgrad", DEFAULT_CONFIG["amsgrad"])
        elif new_optimizer == "sgd":
            self.momentum = dict_of_hyperparameters_of_optimizer.get("momentum", DEFAULT_CONFIG["momentum"])
            self.nesterov = dict_of_hyperparameters_of_optimizer.get("nesterov", DEFAULT_CONFIG["nesterov"])

    @staticmethod
    def apply_change_operators(config: Configuration, change_operators: List[Tuple[str, List[Any], Dict[str, Any]]]):
        """
        Applies a list of change operators to a configuration and returns a new configuration.

        Args:
            config (Configuration): The original configuration to modify.
            change_operators (List[Tuple[str, List[Any], Dict[str, Any]]]): List of tuples representing the change
             operators, where each tuple contains the name of the method to call, a list of positional arguments,
             and a dictionary of keyword arguments.

        Returns:
            Configuration: The new configuration with the applied changes.
        """
        new_config = Configuration(config.to_dict(), config.seed)
        for operator, (args, kwargs) in change_operators:
            getattr(new_config, operator)(*args, **kwargs)
        return new_config

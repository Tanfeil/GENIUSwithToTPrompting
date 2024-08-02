from __future__ import annotations

import json
from typing import List, Dict, Any, Tuple

from torch import nn as nn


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
        self.adamgrad = None
        self.momentum = None
        self.nesterov = None

        # set the optimizer specific parameters for the chosen optimizer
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
            "dropout_rate": self.dropout_rate,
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
            self.adamgrad = dict_of_hyperparameters_of_optimizer["adamgrad"]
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
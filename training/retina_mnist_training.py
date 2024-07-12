# this file contains the code to train a model given a configuration and return the performance of the model on the
# given fidelity level
from pathlib import Path

from ConfigSpace import Configuration
from training_multi_fidelities import train_with_fidelities, Fidelities
from dataset.datasets import load_dataset

def train_model(config: Configuration, fidelity: int) -> float:
    """
    Trains a model using the given configuration and returns the performance of the model on the given fidelity level.

    Args:
        config: Configuration to use for training the model.
        fidelity: Fidelity level to evaluate the model on.

    Returns:
        Performance of the model on the given fidelity level.
    """
    # train the model using the given configuration
    model = ...
    dimensions, num_classes, train_dataset, val_dataset, test_dataset = load_dataset(Path('./data'), 'RetinaMNIST')

    fidelities = Fidelities(1.0, 1.0, 1.0)
    performance = train_with_fidelities(model, train_dataset, val_dataset, fidelities)

    return performance


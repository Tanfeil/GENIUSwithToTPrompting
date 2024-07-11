# this file contains the code to train a model given a configuration and return the performance of the model on the
# given fidelity level
from ConfigSpace import Configuration


def train_model(config: Configuration, fidelity: int) -> float:
    """
    Trains a model using the given configuration and returns the performance of the model on the given fidelity level.

    Args:
        config: Configuration to use for training the model.
        fidelity: Fidelity level to evaluate the model on.

    Returns:
        Performance of the model on the given fidelity level.
    """
    raise NotImplementedError
    # train the model using the given configuration
    model = ...
    performance = ...

    return performance

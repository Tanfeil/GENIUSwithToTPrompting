"""
The `training` package contains functionalities for training and evaluating PyTorch models on the Retina MNIST dataset.

Modules:
- `retina_mnist_training`: Provides functions to train models with different fidelities and evaluate their performance.

Functions:
- `train_model_with_fidelities(config, fidelity, fidelity_type, val_split=0, epochs=None)`: Trains a model based on the provided configuration and evaluates its performance at the specified fidelity level.
- `train_model(model, optimizer, train_dataset, val_dataset, epochs, dataset_fraction=1.0, batch_size=32, return_best_model=False, early_stopping_type="val_acc")`: Trains the given model on the training dataset and evaluates it on validation and test datasets. Offers early stopping based on validation loss or accuracy.

This package is designed to support experiments with various model configurations and training strategies on the Retina MNIST dataset.
"""

# this file contains the code to train a model given a configuration and return the performance of the model on the
# given fidelity level
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset.datasets import load_dataset, load_and_move_val
from utils.configurations import Configuration


def train_model_with_fidelities(config: Configuration, fidelity: float, fidelity_type: str,
                                epochs: int = None) -> float:
    """
    Trains a model using the given configuration and returns the performance of the model on the given fidelity level.
    Args:
        config: Configuration to use for training the model.
        fidelity: Fidelity level to evaluate the model on. For fidelity_type epochs needs to be a whole number.
        For dataset_size a float dataset_fraction between 0.0 (even if that doesn't make sense) and 1.0
        fidelity_type: Type of fidelity to use (epochs, dataset_size).
        epochs: Number of epochs to train the model for.
    Returns:
        Performance of the model on the given fidelity level.
    """
    # _, _, train_dataset, val_dataset, _ = load_dataset(Path('./data'), 'retinamnist')
    _, _, train_dataset, val_dataset, _ = load_and_move_val(Path('./data'), 'retinamnist', val_split=200)

    wandb.config.update({"train_size": len(train_dataset), "val_size": len(val_dataset)})

    # train the model using the given configuration
    model = config.create_pytorch_model(input_size=(28, 28))
    batch_size = config.batch_size
    print(config)
    optimizer = config.create_optimizer(model)

    if fidelity_type == "epochs":
        if not isinstance(fidelity, int) and not fidelity.is_integer():
            raise ValueError("Epochs needs to be a whole number.")
        try:
            return train_model(model, optimizer, train_dataset, val_dataset, epochs=fidelity, batch_size=batch_size)
        except Exception as e:
            print(e)
            return 0.0, 0.0
    elif fidelity_type == "dataset_size":
        if not 0.0 <= fidelity <= 1.0:
            raise ValueError("dataset_fraction needs to be between 0.0 and 1.0")
        if epochs is None:
            raise ValueError("Number of epochs must be provided when using dataset size fidelity.")
        try:
            return train_model(model, optimizer, train_dataset, val_dataset, dataset_fraction=fidelity, epochs=epochs, batch_size=batch_size)
        except Exception as e:
            print(e)
            return 0.0, 0.0


def train_model(model, optimizer, train_dataset, val_dataset, epochs, dataset_fraction=1.0, batch_size=32,
                return_best_model=False):
    """
    Train the given model on the training dataset and evaluate it on the validation dataset.

    Args:
        model: PyTorch model to train.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        epochs: Number of epochs to train the model.
        dataset_fraction: Fraction of the training dataset to use for training.
        batch_size: Batch size for training.

    Returns:
        Accuracy of the model on the validation dataset.
    """
    _, _, _, _, test_set = load_dataset(Path("./data"), "retinamnist")
    # Create DataLoader for training and validation datasets
    subset_size = int(len(train_dataset) * dataset_fraction)
    train_subset = Subset(train_dataset, list(range(subset_size)))
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False)  #to understand the relation between the training
    # and validation accuracy not for optimization

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    # Training loop
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')  # only cpu training is allowed

    best_val_acc = 0
    training_acc_at_best_val = 0
    best_model = None
    for epoch in tqdm(range(epochs), desc="Training", unit="epoch"):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # One hot encoding for the labels
            one_hot_labels = nn.functional.one_hot(labels.to(torch.int64), num_classes=5).float().squeeze()

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, one_hot_labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.shape[0]
            correct += (predicted == labels.squeeze()).sum().item()

        # Calculate average loss and accuracy for the epoch
        train_loss /= len(train_loader)
        train_acc = 100 * correct / total

        # Validation
        model.eval()
        val_acc = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_acc += (predicted == labels.squeeze()).sum().item()

        val_acc = val_acc / len(val_loader.dataset)

        # Test
        model.eval()
        test_acc = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                test_acc += (predicted == labels.squeeze()).sum().item()

        test_acc = test_acc / len(test_loader.dataset)

        # Update the tqdm progress bar with epoch information
        tqdm.write(
            f'''Epoch {epoch + 1}/{epochs}, Training Loss: {train_loss:.4f}, Training Accuracy: {train_acc:.2f}%,
             Validation Accuracy: {val_acc * 100:.2f}%, Test Accuracy: {test_acc * 100:.2f}%''')

        # # log
        # wandb.log({str(model): test_acc, "training_acc": train_acc, "validation_acc": val_acc, "test_acc": test_acc})
        #
        # # log per model
        # wandb.log({f"training_acc_{str(model)}": train_acc, f"validation_acc_{str(model)}": val_acc,
        #            f"test_acc_{str(model)}": test_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            training_acc_at_best_val = train_acc / 100
            best_model = deepcopy(model.state_dict())

    if return_best_model:
        model.load_state_dict(best_model)
        return model, best_val_acc, training_acc_at_best_val

    print(f"Train Accuracy: {training_acc_at_best_val}, Validation Accuracy: {best_val_acc} at fidelity: {epochs}")
    return best_val_acc, training_acc_at_best_val

def train_model_loss(model, optimizer, train_dataset, val_dataset, epochs, dataset_fraction=1.0, batch_size=32,
                return_best_model=False):
    """
    Train the given model on the training dataset and evaluate it on the validation dataset.

    Args:
        model: PyTorch model to train.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        epochs: Number of epochs to train the model.
        dataset_fraction: Fraction of the training dataset to use for training.
        batch_size: Batch size for training.
        patience: Number of epochs to wait before early stopping if no improvement in validation loss.

    Returns:
        Accuracy of the model on the validation dataset.
    """
    _, _, _, _, test_set = load_dataset(Path("./data"), "retinamnist")
    subset_size = int(len(train_dataset) * dataset_fraction)
    train_subset = Subset(train_dataset, list(range(subset_size)))
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    device = torch.device('cpu')  # only cpu training is allowed

    best_val_loss = float('inf')
    best_val_acc = 0
    training_acc_at_best_val = 0
    best_model = None
    epochs_no_improve = 0

    for epoch in tqdm(range(epochs), desc="Training", unit="epoch"):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            one_hot_labels = nn.functional.one_hot(labels.to(torch.int64), num_classes=5).float().squeeze()

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, one_hot_labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.shape[0]
            correct += (predicted == labels.squeeze()).sum().item()

        train_loss /= len(train_loader)
        train_acc = 100 * correct / total

        # Validation
        model.eval()
        val_loss = 0
        val_acc = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs,
                                 nn.functional.one_hot(labels.to(torch.int64), num_classes=5).float().squeeze())
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_acc += (predicted == labels.squeeze()).sum().item()

        val_loss /= len(val_loader)
        val_acc = val_acc / len(val_loader.dataset)

        # Test
        test_acc = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                test_acc += (predicted == labels.squeeze()).sum().item()

        test_acc = test_acc / len(test_loader.dataset)

        tqdm.write(
            f'''Epoch {epoch + 1}/{epochs}, Training Loss: {train_loss:.4f}, Training Accuracy: {train_acc:.2f}%,
             Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc * 100:.2f}%, Test Accuracy: {test_acc * 100:.2f}%''')

        wandb.log(
            {str(model): test_acc, "training_acc": train_acc, "validation_acc": val_acc, "test_acc": test_acc})

        # Early Stopping based on Validation Loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            training_acc_at_best_val = train_acc / 100
            best_model = model.state_dict()

    if return_best_model:
        model.load_state_dict(best_model)
        return model, best_val_acc, training_acc_at_best_val

    print(f"Train Accuracy: {training_acc_at_best_val}, Validation Accuracy: {best_val_acc} at fidelity: {epochs}")
    return best_val_acc, training_acc_at_best_val


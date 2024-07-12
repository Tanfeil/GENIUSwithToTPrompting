from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from model.cnn import Model


@dataclass
class Fidelities:
    epochs: float  # Value between 0 and 1 indicating the fidelity level for epochs
    dataset_size: float  # Value between 0 and 1 indicating the fidelity level for dataset size
    batch_size: float  # Value between 0 and 1 indicating the fidelity level for batch size


def train_with_fidelities(
        model: Model,
        train_dataset: torch.utils.data.Dataset,
        val_dataset: torch.utils.data.Dataset,
        fidelities: Fidelities
) -> float:
    """
    Train the model with different fidelities.

    Parameters:
    - model: The already instantiated custom Model to train.
    - train_dataset: The training dataset.
    - val_dataset: The validation dataset.
    - fidelities: A Fidelities object with attributes 'epochs', 'dataset_size', 'batch_size'.

    Returns:
    - accuracy: The validation accuracy after training.
    """
    # Set maximum values for epochs and batch size
    max_epochs = 10
    max_batch_size = 128

    # Calculate training parameters based on fidelity levels
    epochs = int(max_epochs * fidelities.epochs)
    dataset_fraction = fidelities.dataset_size
    batch_size = int(max_batch_size * fidelities.batch_size)

    # Create DataLoader for training and validation datasets
    subset_size = int(len(train_dataset) * dataset_fraction)
    train_subset = Subset(train_dataset, list(range(subset_size)))
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for epoch in range(epochs):
        train_acc, train_loss = model.train_fn(optimizer, criterion, train_loader, device)
        print(f'Epoch {epoch + 1}/{epochs}, Training Loss: {train_loss:.4f}, Training Accuracy: {train_acc:.2f}%')

    # Validation
    accuracy = model.eval_fn(val_loader, device)
    return accuracy

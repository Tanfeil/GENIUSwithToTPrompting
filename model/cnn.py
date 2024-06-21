from typing import Any, Mapping
import time
import logging

from tqdm import tqdm
import torch
from torch import nn
from torch.nn import functional as F

from dask.distributed import get_worker
from torch.utils.data import DataLoader

from ConfigSpace import (
    ConfigurationSpace,
    Float,
    Integer,
    InCondition,
    Constant,
    Categorical,
)

from .utils import StatTracker, accuracy,get_output_shape, get_config_for_module
from .blocks import construct_conv_block, ConvBlock

logger = logging.getLogger(__name__)


def get_model_search_space(seed: int = 0):
    cs_model = ConfigurationSpace(
        {
            'n_conv_layers': Integer('n_conv_layers', (1, 3), default=3),
            'use_BN': Categorical('use_BN', [True, False], default=True),
            'global_avg_pooling': Categorical('global_avg_pooling', [True], default=True),
            'block1:__choice__': Constant('block1:__choice__', 'conv'),
            'block2:__choice__': Constant('block2:__choice__', 'conv'),
            'block3:__choice__': Constant('block3:__choice__', 'conv'),
            'n_fc_layers': Integer('n_fc_layers', (1, 3), default=3),
            'n_channels_fc_1': Integer('n_channels_fc_1', (8, 256), default=8, log=True),
            'n_channels_fc_2': Integer('n_channels_fc_2', (8, 256), default=8, log=True),
            'n_channels_fc_3': Integer('n_channels_fc_3', (8, 256), default=8, log=True),
            'dropout_rate': Float('dropout_rate', (0.0, 0.9), default=0.2, log=False)
        },
        seed=seed
    )
    # Add conditions to restrict the hyperparameter space
    use_conv_layer_2 = InCondition(cs_model['block3:__choice__'], cs_model['n_conv_layers'], [3])
    use_conv_layer_1 = InCondition(cs_model['block2:__choice__'], cs_model['n_conv_layers'], [2, 3])

    use_fc_layer_2 = InCondition(cs_model['n_channels_fc_3'], cs_model['n_fc_layers'], [3])
    use_fc_layer_1 = InCondition(cs_model['n_channels_fc_2'], cs_model['n_fc_layers'], [2, 3])

    # Add multiple conditions on hyperparameters at once:
    cs_model.add_conditions([use_conv_layer_2, use_conv_layer_1, use_fc_layer_2, use_fc_layer_1])

    # add HPs for each individual blocks
    for i in range(1, 4):
        cs_model = ConvBlock.add_config_space_to_model(cs_model, block_prefix=f'block{i}')
    return cs_model


class Model(nn.Module):
    """The model to optimize"""

    def __init__(
            self,
            num_classes: int,
            input_shape: tuple[int, int, int],
            config: Mapping[str, Any],
    ):
        super().__init__()
        try:
            self.my_worker_id = get_worker().name
        except ValueError:
            self.my_worker_id = 0

        in_channels = input_shape[0]
        n_conv_layers = config["n_conv_layers"]
        glob_av_pool = config["global_avg_pooling"]
        dropout_rate = config.get("dropout_rate", 0.0)

        layers = []
        # Compute the dimensions of the convolutional layers
        for layer_i in range(1, n_conv_layers + 1):
            conv, in_channels = construct_conv_block(
                in_channels,
                get_config_for_module(config, module_name=f'block{layer_i}')
            )
            pool = nn.MaxPool2d(kernel_size=2, stride=2)
            layers.extend([conv, pool])

        self.conv_layers = nn.Sequential(*layers)
        self.pooling = nn.AdaptiveAvgPool2d(1) if glob_av_pool else nn.Identity()
        self.output_size = num_classes

        fc_0_in = get_output_shape(
            self.conv_layers,
            self.pooling,
            shape=input_shape,
        )
        fc_0_out = config["n_channels_fc_1"]
        n_fc_layers = config["n_fc_layers"]

        # Compute the dimensions
        fc_sizes = [(fc_0_in, fc_0_out)]
        for layer_i in range(1, n_fc_layers):
            previous_layer_i = layer_i - 1

            _, fc_previous_out = fc_sizes[previous_layer_i]
            fc_in = fc_previous_out
            fc_out = config.get(f"n_channels_fc_{layer_i + 1}", fc_previous_out // 2)

            fc_sizes.append((fc_in, fc_out))

        self.fc_layers = nn.ModuleList(
            [nn.Linear(int(n_in), int(n_out)) for n_in, n_out in fc_sizes]
        )

        _, last_fc_out = fc_sizes[-1]
        self.last_fc = nn.Linear(int(last_fc_out), self.output_size)
        self.dropout = nn.Dropout(p=dropout_rate)

        self.time_train = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.pooling(x)
        x = x.view(x.size(0), -1)
        for fc_layer in self.fc_layers:
            x = self.dropout(F.relu(fc_layer(x)))
        x = self.last_fc(x)
        return x

    def train_fn(
            self,
            optimizer: torch.optim.Optimizer,
            criterion: torch.nn.Module,
            loader: DataLoader,
            device: str | torch.device,
    ) -> tuple[float, float]:
        """Training method.

        :param optimizer: optimization algorithm
        :criterion: loss function
        :param loader: data loader for either training or testing set
        :param device: torch device
        :param train: boolean to indicate if training or test set is used
        :return: (accuracy, loss) on the data
        """
        time_begin = time.time()
        score_tracker = StatTracker()
        loss_tracker = StatTracker()

        self.train()

        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = self(images)
            loss = criterion(logits, labels.squeeze(-1))

            loss.backward()
            optimizer.step()

            acc = accuracy(logits, labels, topk=(1,))[0]  # accuracy given by top 1
            n = images.size(0)
            loss_tracker.update(loss.item(), n)
            score_tracker.update(acc.item(), n)

            # itr.set_description(f"(=> Training) Loss: {loss_tracker.avg:.4f}")
            # if self.my_worker_id:
            #    logger.debug(f"(=> Worker:{self.my_worker_id} Training) Loss: {loss_tracker.avg:.4f}")
            # else:
            #    logger.debug(f"(=> Training) Loss: {loss_tracker.avg:.4f}")

        self.time_train += time.time() - time_begin
        logger.info(f"Worker:{self.my_worker_id} training time: {self.time_train}")
        return score_tracker.avg, loss_tracker.avg

    def eval_fn(
            self,
            loader: DataLoader,
            device: str | torch.device,
    ) -> float:
        """Evaluation method

        :param loader: data loader for either training or testing set
        :param device: torch device

        :return: accuracy on the data
        """
        score_tracker = StatTracker()
        self.eval()

        # t = tqdm(loader)
        with torch.no_grad():  # no gradient needed
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = self(images)
                acc = accuracy(outputs, labels, topk=(1,))[0]
                score_tracker.update(acc.item(), images.size(0))

                # t.set_description(f"(=> Test) Score: {score_tracker.avg:.4f}")
            if self.my_worker_id:
                logger.debug(f"(=> Worker:{self.my_worker_id}) Accuracy: {score_tracker.avg:.4f}")
            else:
                logger.debug(f"Accuracy: {score_tracker.avg:.4f}")

        return score_tracker.avg

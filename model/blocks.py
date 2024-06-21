import numpy as np
from ConfigSpace import (
    ConfigurationSpace,
    Integer,
    Categorical,
    OrdinalHyperparameter
)
from torch import nn

from .utils import get_config_for_module


def construct_conv_block(in_channels: int, cfg_block: dict):
    """construct a Convolutional block"""
    block_choice = cfg_block.pop('__choice__')
    cfg_block = get_config_for_module(cfg_block, block_choice)
    out_channel = cfg_block['out_channels']

    for block_type in [ConvBlock, ResNetConvBlock, ResNetBottleneckConvBlock]:
        if block_choice == block_type.block_name:
            return block_type(in_channels=in_channels, **cfg_block), out_channel
    raise ValueError(f'Unknown block type: {block_choice}')


class ConvBlock(nn.Module):
    block_name = 'conv'

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 use_BN: bool = True,
                 ):
        """Simple convolutional block.

        :param in_channels:
            number of input channels
        :param out_channels:
            number of output channels
        :param kernel_size:
            kernel size
        :param stride:
            Stride of the convolution
        :param use_BN:
            if BN is applied
        """
        super(ConvBlock, self).__init__()
        padding = int(np.ceil((kernel_size - 1) / 2))
        self.backbone = self.construct_backbone(
            in_channels, out_channels, kernel_size, stride, padding, use_BN
        )
        self.relu = nn.ReLU(inplace=True)

    @staticmethod
    def construct_backbone(in_channels: int,
                           out_channels: int,
                           kernel_size: int = 3,
                           stride: int = 1,
                           padding: int = 1,
                           use_BN: bool = True,
                           n_block_layers: int = 2
                           ):
        all_layers = []
        for i in range(n_block_layers):
            all_layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                )
            )
            if use_BN:
                bn = nn.BatchNorm2d(out_channels)
                all_layers.append(bn)
            if i < n_block_layers - 1:
                all_layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*all_layers)

    @staticmethod
    def get_config_space(seed: int = 1):
        cs = ConfigurationSpace(seed=seed)
        n_channels = Integer('out_channels', (8, 256), default=8, log=True)
        use_bn = Categorical('use_BN', (True, False), default=True)
        kernel_size = OrdinalHyperparameter('kernel_size', [3, 5, 7, 9], default_value=3)
        cs.add_hyperparameters(
            [n_channels, use_bn, kernel_size]
        )
        return cs

    def forward(self, x):
        return self.relu(self.backbone(x))

    @classmethod
    def add_config_space_to_model(cls, cs_net: ConfigurationSpace, block_prefix: str, seed: int = 0):
        """add the configuration space of the current model to the configuration space of the cs_net

        :param cs_net:
            the network configuration space that the current module should be added
        :param block_prefix: str
            which block layer the current block belongs
        """
        block_choice = f'{block_prefix}:__choice__'
        if block_choice not in cs_net or not hasattr(cs_net[block_choice], 'compare'):
            parent_hyperparameter = None
        else:
            parent_hyperparameter = {
                'parent': cs_net[f'{block_prefix}:__choice__'],
                'value': f'{cls.block_name}'
            }
        cs_net.add_configuration_space(
            prefix=f'{block_prefix}:{cls.block_name}',
            configuration_space=cls.get_config_space(seed=seed),
            parent_hyperparameter=parent_hyperparameter
        )
        return cs_net


class ResNetConvBlock(ConvBlock):
    block_name = 'res_conv'
    """A resnet block"""

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 use_BN: bool = True,
                 ):
        super(ResNetConvBlock, self).__init__(in_channels, out_channels, kernel_size, stride, use_BN)
        self.pre_processing_layer = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    @staticmethod
    def construct_backbone(in_channels: int,
                           out_channels: int,
                           kernel_size: int = 3,
                           stride: int = 1,
                           padding: int = 1,
                           use_BN: bool = True,
                           n_block_layers: int = 2
                           ):
        all_layers = []
        for i in range(n_block_layers):
            all_layers.append(
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                )
            )
            if use_BN:
                bn = nn.BatchNorm2d(out_channels)
                all_layers.append(bn)
            if i < n_block_layers - 1:
                all_layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*all_layers)

    def forward(self, x):
        x = self.pre_processing_layer(x)
        return self.relu(x + self.backbone(x))


class ResNetBottleneckConvBlock(ResNetConvBlock):
    block_name = 'resnet_bottleneck'
    """A resnet block with bottleneck"""

    @staticmethod
    def construct_backbone(in_channels: int,
                           out_channels: int,
                           kernel_size: int = 3,
                           stride: int = 1,
                           padding: int = 1,
                           use_BN: bool = True,
                           n_block_layers: int = 1
                           ):
        # this is only an example, feel free to rewrite this block to fit the actual ResNet block
        n_intermediate_channels = out_channels // 4
        all_layers = []
        for i in range(n_block_layers):
            all_layers.append(nn.Conv2d(
                out_channels,
                n_intermediate_channels,
                kernel_size=1,
                stride=1,
                padding=0,
            ))
            if use_BN:
                bn = nn.BatchNorm2d(n_intermediate_channels)
                all_layers.append(bn)
            all_layers.append(nn.ReLU(inplace=True))
            all_layers.append(
                nn.Conv2d(
                    n_intermediate_channels,
                    n_intermediate_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                )
            )
            if use_BN:
                bn = nn.BatchNorm2d(n_intermediate_channels)
                all_layers.append(bn)
            all_layers.append(nn.ReLU(inplace=True))
            all_layers.append(
                nn.Conv2d(
                    n_intermediate_channels,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            if use_BN:
                bn = nn.BatchNorm2d(out_channels)
                all_layers.append(bn)
            if i < n_block_layers - 1:
                all_layers.append(nn.ReLU(inplace=False))
        return nn.Sequential(*all_layers)

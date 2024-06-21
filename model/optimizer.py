from typing import Any, Mapping

import torch
from ConfigSpace import (
    ConfigurationSpace,
    Float,
    EqualsCondition,
    Categorical
)
from torch import nn

from .utils import get_config_for_module


def get_optimizer(optim_cfg: Mapping[str, Any], params: list[nn.Parameter]):
    opt_type = optim_cfg['__choice__']
    lr = optim_cfg['learning_rate']
    weight_decay = optim_cfg.get('weight_decay', 0.0)
    opt_kwargs = get_config_for_module(optim_cfg, opt_type)
    if opt_type == 'sgd':
        optimzier = torch.optim.SGD(lr=lr,
                                    params=params,
                                    weight_decay=weight_decay,
                                    **opt_kwargs
                                    )
    elif opt_type == 'adam':
        optimzier = torch.optim.Adam(lr=lr,
                                     params=params,
                                     weight_decay=weight_decay,
                                     betas=(opt_kwargs['beta1'], opt_kwargs['beta2']),
                                     amsgrad=opt_kwargs['amsgrad']
                                     )
    elif opt_type == 'adamw':
        optimzier = torch.optim.AdamW(lr=lr,
                                      params=params,
                                      weight_decay=weight_decay,
                                      betas=(opt_kwargs['beta1'], opt_kwargs['beta2']),
                                      amsgrad=opt_kwargs['amsgrad']
                                      )
    else:
        raise ValueError(f'Unknown optimizer type: {opt_type}!')
    return optimzier


def get_criterion(cfg_criterion: str):
    if cfg_criterion == 'mse':
        return torch.nn.MSELoss()
    elif cfg_criterion == 'ce':
        return torch.nn.CrossEntropyLoss()
    else:
        raise ValueError(f'Unknown criterion type: {cfg_criterion}')


def get_optimizer_search_space(seed: int = 0):
    """
    A function to define a NN optimizer. Here we provide 3 optimizers: sgd, adam, adamw.
    Since all the optimizers have their own hyperparameters, we define a hierarchical search space. This is only an
    example showing how to construct such search space. Feel free to extend the search space
    :param seed:
    :return: a configuration space for optimziers
    """
    cs_optimizer = ConfigurationSpace(seed=seed)
    # first, we provide three types of optimizers
    optimizer_choice = Categorical('__choice__', ['sgd', 'adam', 'adamw'], default='adamw')
    # the hp learning rate and weight deacay are shared across all the models.
    # You could also ask each optimizer to have their own lr
    lr = Float('learning_rate', (1e-5, 1.0), default=1e-5, log=True, )
    use_wd = Categorical('use_wd', (True, False), default=False)
    weight_decay = Float('weight_decay', (1e-8, 0.1), default=1e-8, log=True)
    cs_optimizer.add_hyperparameters([optimizer_choice, lr, use_wd, weight_decay])
    wd_condition = EqualsCondition(weight_decay, use_wd, True)
    cs_optimizer.add_condition(wd_condition)

    # Now we show how to add the search space for each individual module
    # feel free to update these search spaces
    cs_opts = {
        'sgd': get_sgd_search_space(seed),
        'adam': get_adam_search_space(seed),
        'adamw': get_adamw_search_space(seed),
    }

    for opt_name, cs_opt in cs_opts.items():
        # adding the sub configuration space to the current search space
        # This is equivalent to add all the hps from cs_opt to cs where the hps are conditioned on the parent hp's value
        cs_optimizer.add_configuration_space(
            opt_name, cs_opt, parent_hyperparameter={
                'parent': optimizer_choice,
                'value': opt_name
            }
        )
    return cs_optimizer


def get_sgd_search_space(seed: int = 0):
    # sgd: https://pytorch.org/docs/stable/generated/torch.optim.SGD.html
    cs_sgd = ConfigurationSpace(seed=seed)
    cs_sgd.add_hyperparameters([
        Float('momentum', (0.0, 0.9999), default=0.0),
        Categorical('nesterov', (True, False), default=False)
    ])
    return cs_sgd


def get_adam_search_space(seed: int = 0):
    # adam: https://pytorch.org/docs/stable/generated/torch.optim.Adam.html
    cs_adam = ConfigurationSpace(seed=seed)
    cs_adam.add_hyperparameters([
        Float('beta1', (0.5, 0.9999), default=0.5),
        Float('beta2', (0.9, 0.9999), default=0.9),
        Categorical('amsgrad', (True, False), default=False)
    ])
    return cs_adam


def get_adamw_search_space(seed: int = 0):
    # adamw: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    cs_adamw = ConfigurationSpace(seed=seed)
    cs_adamw.add_hyperparameters([
        Float('beta1', (0.5, 0.9999), default=0.5),
        Float('beta2', (0.9, 0.9999), default=0.9),
        Categorical('amsgrad', (True, False), default=False)
    ])
    return cs_adamw

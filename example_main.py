"""
===========================
Optimization using BOHB
===========================
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from ConfigSpace import (
    Configuration,
    ConfigurationSpace,
    Integer,
    Constant,
)
from dask.distributed import get_worker
from smac.facade.multi_fidelity_facade import MultiFidelityFacade as SMAC4MF
from smac.intensifier.hyperband import Hyperband
from smac.scenario import Scenario
from torch.utils.data import DataLoader
from torchinfo import summary

from dataset.datasets import load_dataset
from model.cnn import Model, get_model_search_space
from model.optimizer import get_optimizer, get_optimizer_search_space
from model.utils import get_config_for_module

logger = logging.getLogger(__name__)

BUDGET_TYPE = 'epoch'


def configuration_space(
        device: str,
        dataset: str,
        datasetpath: str | Path = Path("."),
) -> ConfigurationSpace:
    """Build Configuration Space which defines all parameters and their ranges."""
    cs = ConfigurationSpace(
        {
            'batch_size': Integer("batch_size", (16, 1024), default=256, log=True),
            'device': Constant('device', device),
            'dataset': Constant('dataset', dataset),
            'datasetpath': Constant('datasetpath', str(datasetpath.absolute()))
        }
    )

    cs_model = get_model_search_space()
    cs.add_configuration_space('model', cs_model)
    cs_optimizer = get_optimizer_search_space()
    cs.add_configuration_space('optimizer', cs_optimizer)

    return cs


# Target Algorithm
# The signature of the function determines what arguments are passed to it
# i.e., budget is passed to the target algorithm if it is present in the signature
# This is specific to SMAC
def cnn_from_cfg(
        cfg: Configuration,
        seed: int,
        budget: float,
        eval_test: bool = False
) -> tuple[float, dict]:
    """
    Creates an instance of the torch_model and fits the given data on it.
    This is the function-call we try to optimize. Chosen values are stored in
    the configuration (cfg).

    :param cfg: Configuration (basically a dictionary)
        configuration chosen by smac
    :param seed: int or RandomState
        used to initialize the rf's random generator
    :param budget: float
        used to set max iterations for the MLP
    :param eval_test: bool
        if we would like to evaluate the test sets
    Returns
    -------
    val_accuracy cross validation accuracy
    """
    try:
        worker_id = get_worker().name
    except ValueError:
        worker_id = 0

    # If data already existing on disk, set to False

    dataset = cfg["dataset"]
    device = cfg["device"]
    batch_size = cfg["batch_size"]
    ds_path = cfg["datasetpath"]

    # unchangeable constants that need to be adhered to, the maximum fidelities

    # Device configuration
    torch.manual_seed(seed)
    model_device = torch.device(device)

    input_shape, num_classes, train_set, val_set, test_set = load_dataset(datadir=Path(ds_path), dataset_name=dataset)

    # returns the validation set accuracy
    train_loader = DataLoader(
        dataset=train_set,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        dataset=val_set,
        batch_size=batch_size,
        shuffle=False,
    )

    model = Model(
        config=get_config_for_module(cfg, 'model'),
        input_shape=input_shape,
        num_classes=num_classes,
    )
    model = model.to(model_device)

    model_summary = summary(model, input_size=(1, *input_shape), device=model_device)

    # summary(model, input_shape, device=device)
    cfg_optimizer = get_config_for_module(cfg, 'optimizer')

    optimizer = get_optimizer(cfg_optimizer, model.parameters())
    train_criterion = torch.nn.CrossEntropyLoss().to(device)

    n_epoch = int(budget) if BUDGET_TYPE == 'epoch' else 50
    for epoch in range(n_epoch):
        logging.info(f"Worker:{worker_id} Epoch [{epoch + 1}/{budget}]")
        train_score, train_loss = model.train_fn(
            optimizer=optimizer,
            criterion=train_criterion,
            loader=train_loader,
            device=model_device
        )
        logging.info(f"Worker:{worker_id} => Train accuracy {train_score:.3f} | loss {train_loss}")

    val_score = model.eval_fn(val_loader, device)
    logging.info(f"Worker:{worker_id} => Val accuracy {val_score:.3f}")

    val_error = 1 - val_score  # because minimize

    results = val_error

    if eval_test:
        test_loader = DataLoader(
            dataset=test_set,
            batch_size=batch_size,
            shuffle=False,
        )
        test_score = model.eval_fn(test_loader, device)
        logging.info(f"Worker:{worker_id} => Test accuracy {test_score:.3f}")
    # the additional information is used for MO optimization
    return results, {'n_params': model_summary.total_params / 1e6, 'flops': model_summary.total_mult_adds / 1e9}


if __name__ == "__main__":
    """
    This is just an example of how to implement BOHB as an optimizer!
    Here we do not consider any of the forbidden clauses.
    """

    parser = argparse.ArgumentParser(description="MF example using BOHB.")
    parser.add_argument(
        "--dataset",
        choices=["retinamnist", ],
        default="retinamnist",
        help="dataset to use (task for the project: retinamnist)",
    )
    parser.add_argument(
        "--working_dir",
        default="./tmp",
        type=str,
        help="directory where intermediate results are stored",
    )
    parser.add_argument(
        "--runtime",
        default=21600,
        type=int,
        help="Running time (seconds) allocated to run the algorithm",
    )
    parser.add_argument(
        "--max_budget",
        type=float,
        default=50,
        help="maximal budget (image_size) to use with BOHB",
    )
    parser.add_argument(
        "--min_budget", type=float, default=5, help="Minimum budget (image_size) for BOHB"
    )
    parser.add_argument("--eta", type=int, default=3, help="eta for BOHB")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--device", type=str, default="cpu", help="device to run the models"
    )
    parser.add_argument(
        "--workers", type=int, default=0, help="num of workers to use with BOHB"
    )
    parser.add_argument(
        "--n_trials", type=int, default=500, help="Number of iterations to run SMAC for"
    )
    parser.add_argument(
        "--log_level",
        choices=[
            "NOTSET"
            "CRITICAL",
            "FATAL",
            "ERROR",
            "WARN",
            "WARNING",
            "INFO",
            "DEBUG",
        ],
        default="NOTSET",
        help="Logging level",
    )
    parser.add_argument('--datasetpath', type=Path, default=Path('./data/'),
                        help='Path to directory containing the dataset')
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level)

    configspace = configuration_space(
        device=args.device,
        dataset=args.dataset,
        datasetpath=Path.cwd() / 'data',
    )

    # Setting up SMAC to run BOHB
    scenario = Scenario(
        name="ExampleMFRunWithBOHB",
        configspace=configspace,
        deterministic=True,
        output_directory=Path(args.working_dir) / args.dataset,
        seed=args.seed,
        n_trials=args.n_trials,
        max_budget=args.max_budget,
        min_budget=args.min_budget,
        n_workers=args.workers,
        walltime_limit=args.runtime
    )

    # You can mess with SMACs own hyperparameters here (checkout the documentation at https://automl.github.io/SMAC3)
    smac = SMAC4MF(
        target_function=cnn_from_cfg,
        scenario=scenario,
        initial_design=SMAC4MF.get_initial_design(scenario=scenario, n_configs=2),
        intensifier=Hyperband(
            scenario=scenario,
            incumbent_selection="highest_budget",
            eta=args.eta,
        ),
        overwrite=True,
        logging_level=args.log_level,  # https://automl.github.io/SMAC3/main/advanced_usage/8_logging.html
    )

    # Start optimization
    incumbent = smac.optimize()
    cnn_from_cfg(incumbent, eval_test=True)
[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Cb-vj2_X)
# AutoML lecture 2024 (Hanover)
## Final Project

This repository contains all things needed for the final projects.
Your task is to optimize a NN by AutoML means.
For details, please refer to the project PDF.

### (Recommended) Setup new clean environment

Use a package manager, such as the one provided by your editor, python's built in `venv`
or [miniconda](https://docs.conda.io/en/latest/miniconda.html#system-requirements).

#### Conda
Subsequently, *for example*, run these commands, following the prompted runtime instructions:
```bash
conda create -n automl python=3.10
conda activate automl
pip install -r requirements.txt
```

#### Venv

```bash
# Make sure you have python 3.9/3.10
python -V
python -m venv my-virtual-env
./my-virtual-env/bin/activate
pip install -r requirements.txt
```

#### SMAC
If you have issues installing SMAC,
follow the instructions [here](https://automl.github.io/SMAC3/main/1_installation.html).

#### `example_main.py`
* Example of how to use SMAC with multi-fidelity optimization.
* The example uses number of epochs as the fidelity.
* You could freely expand or shrink the search space depending on your usage. However, the current default hyperaprameter configuration must be contained in your new search space.

### Data
We use the `retinamnist` dataset from [MedMNIST](https://medmnist.com/) dataset.

The dataset will be by default automatically downloaded to a `./data` directory.

### Requirements

#### Python
Install the requirements from the requirements.txt if not already done
```bash
pip install -r requirements.txt
```

#### Running and installing Ollama
- go to https://ollama.com/ to download and install ollama
- make sure ollama is running in the background

### Usage
To run the code you have to start it via the main.py.

To see the usage run:
```bash
python3 main.py -h
```

You can use wandb to see results if you want.

Command used for the final tests:
```bash
python3 main.py --llm=llama3.1 --seed=42 # or 9876, 47346, 938579834
```

# Results
Test accuracies: 0.55, 0.5625, 0.535, 0.535

### Poster

Poster in [./poster.pptx](./poster.pptx)

### Paper

Paper in [./paper.pdf](./paper.pdf)

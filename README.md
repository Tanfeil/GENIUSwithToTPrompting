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
# Make sure you have python 3.8/3.9/3.10
python -V
python -m venv my-virtual-env
./my-virtual-env/bin/activate
pip install -r requirements.txt
```

#### SMAC
If you have issues installing SMAC,
follow the instructions [here](https://automl.github.io/SMAC3/main/1_installation.html).


### Data
We use the `retinamnist` dataset from [MedMNIST](https://medmnist.com/) dataset.

The dataset will be by default automatically downloaded to a `./data` directory.

### Tips

All code we provide does consider validation and training sets.
The optimal configuration will then be evaluated on the test sets. 

#### `main.py`
* Example of how to use SMAC with multi-fidelity optimization.
* The example uses number of epochs as the fidelity.
* You could freely expand or shrink the search space depending on your usage. However, the current default hyperaprameter configuration must be contained in your new search space.

#### Plotting
* We do not provide plotting scripts for the examples.
  You are allowed to use everything you already know from the lecture.
  We recommend to use 'matplotlib' or 'seaborn' for plotting.
* To get an example of how to plot SMAC data (which we used in the example code), you can take a look at
the [SMAC3 documentation](https://automl.github.io/SMAC3).
  An example similar to our multi-fidelity example can be found [here](https://automl.github.io/SMAC3/v2.0.1/examples/2_multi_fidelity/1_mlp_epochs.html).
* You are free to implement and use any other plotting scripts.

## Our code

#### Running and installing Ollama
- go to https://ollama.com/ to download and install ollama
- make sure ollama is running in the background 
- you can see an example of how to use ollama in the function `main.py::example_use_llm`
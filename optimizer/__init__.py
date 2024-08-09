"""
Optimizer Package

This package provides functionalities for optimizing configurations using various strategies and techniques. It includes
the `ToTOptimizer` class, which utilizes a language model to generate, modify, and evaluate configurations based on
performance metrics at different fidelity levels.

Modules:
- `tot_optimization`: Contains the `ToTOptimizer` class that manages the optimization process. This class generates
  initial candidates, evaluates their performance, modifies candidates iteratively, and refines configurations to
  find the optimal solution.

Usage:
    To use the `ToTOptimizer` class, you need to initialize it with the required parameters, such as the language model
    parameters, prompt templates, and problem function. After initialization, you can call the `optimize` method to
    start the optimization process and obtain the best configuration.
"""

"""
utils package

This package provides a set of utility modules and classes designed to support various functionalities, including:

- Configuration management
- Performance evaluation
- History tracking
- Parsing of function calls and responses
- Data handling and formatting

Modules:
- `configurations`: Defines classes and functions for managing and representing model configurations.
- `evaluations`: Contains the `Evaluation` class for handling model performance metrics and their weighted calculations.
- `helpers`: Provides utility functions for formatting, converting, and processing function call information and JSON data.
- `history`: Manages and stores the history of configurations, evaluations, and performance predictions through `History` and `HistoryItem` classes.
- `parsers`: Contains the `OperatorParser` class for parsing and extracting function calls from responses, and related utility functions for AST node conversion.

Imports:
- Imports from `langchain_core.output_parsers` for parsing specific response formats.
- Standard library modules such as `json`, `ast`, and `re` for JSON handling and regular expression operations.
- Third-party libraries like `numpy` and `torch` for numerical operations and machine learning support.

This package is designed to facilitate various aspects of data processing, configuration management, and performance evaluation in the context of machine learning and function call analysis.
"""

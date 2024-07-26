from langchain_core.prompts import ChatPromptTemplate

system_message = "You are an expert in neural architecture search. Your task is to assist in selecting the best configuration of architecture and hyperparameters to maximize model performance. Your modifications should be within a controlled range to ensure that the changes are manageable and targeted."

user_message = """You are an expert in neural architecture search. Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. The current configuration is:

{history}

Please provide a configuration for the next candidate that is diverse from the other ones but also promising in terms of performance. You can apply up to three of the following modifications:

1. **Change the number of filters in one or more convolutional layers.**
2. **Change the kernel size in one or more convolutional layers.**
3. **Add or remove batch normalization after a convolutional layer.**
4. **Change the pooling type (Max or Average pooling) or the pooling size.**
5. **Change the number of units in one or more fully connected layers.**
6. **Change the learning rate.**
7. **Change the batch size.**
8. **Change the optimizer or its hyperparameters.**

Ensure that the changes are sensible and do not deviate significantly from the original design.

You should output the configuration as a JSON code block that looks like this: 
```json
{{
    "conv_layer_channels": [x, y, ...],// list of integers with at least two elements
    "conv_layer_kernel_sizes": [x, y, ...],// list of integers with the same length as conv_layer_channels
    "conv_layer_batch_norm": x, // bool 
    "pooling_type": "max" or "average",
    "pooling_size": x, // integer
    "fc_layer_units": [x, ...], // list of integers with at least one element
    "learning_rate": x, // float
    "batch_size": x, // integer
    "optimizer": "adam" or "adamw" or "sgd", 
    "beta1": x, // float only for adam and adamw (don't mention if not applicable)
    "beta2": x, // float only for adam and adamw (don't mention if not applicable)
    "adamgrad": x, // bool only for adam and adamw (don't mention if not applicable)
    "momentum": x, // float only for sgd (don't mention if not applicable)
    "nesterov": x, // bool only for sgd (don't mention if not applicable)
    "weight_decay": x // float or null
}}
``` 

Please don't include any comments in the JSON code block.
"""

modification_prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in neural architecture search. Your task is to assist in selecting the best configuration of architecture and hyperparameters to maximize model performance. You have the freedom to make comprehensive changes, but ensure they remain within a realistic scope."

user_message = """You are an expert in neural architecture search. Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. The current configuration is:

{history}

Please provide a configuration for the next candidate that is diverse from the other ones but also promising in terms of performance. You are free to make any changes to the architecture or hyperparameters, but ensure that the changes are within a realistic range to maintain comparable performance with the original configuration.
  
Ensure that the changes are sensible and do not deviate significantly from the original design.

You should output the configuration as a JSON code block that looks like this: 
```json
{{
    "conv_layer_channels": [x, y, ...],// list of integers with at least two elements
    "conv_layer_kernel_sizes": [x, y, ...],// list of integers with the same length as conv_layer_channels
    "conv_layer_batch_norm": x, // bool 
    "pooling_type": "max" or "average",
    "pooling_size": x, // integer
    "fc_layer_units": [x, ...], // list of integers with at least one element
    "learning_rate": x, // float
    "batch_size": x, // integer
    "optimizer": "adam" or "adamw" or "sgd", 
    "beta1": x, // float only for adam and adamw (don't mention if not applicable)
    "beta2": x, // float only for adam and adamw (don't mention if not applicable)
    "adamgrad": x, // bool only for adam and adamw (don't mention if not applicable)
    "momentum": x, // float only for sgd (don't mention if not applicable)
    "nesterov": x, // bool only for sgd (don't mention if not applicable)
    "weight_decay": x // float or null
}}
``` 

Please don't include any comments in the JSON code block.
"""

modification_prompt_template2 = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])
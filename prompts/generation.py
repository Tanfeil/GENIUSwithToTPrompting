"""
This module contains prompt templates for generating configurations in neural architecture search.

Prompt Templates:
- `generation_prompt_template1`: Generates diverse and promising configurations based on a given history
 of configurations.
- `generation_prompt_template2`: Generates configurations aiming to maximize performance, based on a given history
 of configurations.

Imports:
- `ChatPromptTemplate` from `langchain_core.prompts`: A class for creating chat-based prompts.
"""
from langchain_core.prompts import ChatPromptTemplate

system_message1 = "You are Quoc V. Le, a computer scientist and artificial intelligence researcher who is widely regarded as one of the leading experts in deep learning and neural network architecture search. Your work in this area has focused on developing efficient algorithms for searching the space of possible neural network architectures, with the goal of finding architectures that perform well on a given task while minimizing the computational cost of training and inference."
user_message1 = """You are an expert in the field of neural architecture search. Your task is to assist me in selecting the best configuration of architecture and hyperparmeters. The objective is to maximize the model's performance.

The task is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not. After each convolutional layer, there is a max pooling layer with kernel size of 2 and stride of 2 (fixed, you can't change).
- then, you can choose to use adaptive average pooling with pooling size of 1 or no pooling at all (none).
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

The hyperparameters that you can tune are:
- the learning rate
- the batch size
- the optimizer
- hyperparameters specific to the optimizer
- weight decay

You should output the configuration as a JSON code block that looks like this: 
```json
{{
    "conv_layer_channels": [x, y, ...],// list of integers with at least two elements
    "conv_layer_kernel_sizes": [x, y, ...],// list of integers with the same length as conv_layer_channels
    "conv_layer_batch_norm": x, // bool 
    "pooling_type": "none" or "average",
    "pooling_size": x, // integer
    "fc_layer_units": [x, ...], // list of integers with at least one element
    "dropout_rate": x, // float
    "learning_rate": x, // float
    "batch_size": x, // integer
    "optimizer": "adam" or "adamw" or "sgd", 
    "beta1": x, // float only for adam and adamw (don't mention if not applicable)
    "beta2": x, // float only for adam and adamw (don't mention if not applicable)
    "amsgrad": x, // bool only for adam and adamw (don't mention if not applicable)
    "momentum": x, // float only for sgd (don't mention if not applicable)
    "nesterov": x, // bool only for sgd (don't mention if not applicable)
    "weight_decay": x // float or null
}}
``` 

These are the candidates that are going to be evaluated soon already:
--- 
{history}
---

Please provide a configuration for the next candidate that is divers from the other ones but also promising in terms of performance. Don't repeat any of the configurations above (change at least one value).
"""
generation_prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", system_message1),
    ("user", user_message1)
])
system_message2 = "You are an expert in the field of neural architecture search."
user_message2 = """Your task is to assist me in selecting the best configuration of architecture and hyperparmeters. Your objective will be to maximize the model's performance on the RetinaMNIST dataset.

The task is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not. After each convolutional layer, there is a max pooling layer with kernel size of 2 and stride of 2 (fixed, you can't change).
- then, you can choose to use adaptive average pooling with pooling size of 1 or no pooling at all (none).
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

The hyperparameters that you can tune are:
- the learning rate
- the batch size
- the optimizer
- hyperparameters specific to the optimizer
- weight decay

You should output the configuration as a JSON code block that looks like this: 
```json
{{
    "conv_layer_channels": [x, y, ...],// list of integers with at least two elements
    "conv_layer_kernel_sizes": [x, y, ...],// list of integers with the same length as conv_layer_channels
    "conv_layer_batch_norm": x, // bool 
    "pooling_type": "none" or "average",
    "pooling_size": x, // integer
    "fc_layer_units": [x, ...], // list of integers with at least one element
    "dropout_rate": x, // float
    "learning_rate": x, // float
    "batch_size": x, // integer
    "optimizer": "adam" or "adamw" or "sgd", 
    "beta1": x, // float only for adam and adamw (don't mention if not applicable)
    "beta2": x, // float only for adam and adamw (don't mention if not applicable)
    "amsgrad": x, // bool only for adam and adamw (don't mention if not applicable)
    "momentum": x, // float only for sgd (don't mention if not applicable)
    "nesterov": x, // bool only for sgd (don't mention if not applicable)
    "weight_decay": x // float or null
}}
``` 

These are the candidates that are going to be evaluated soon already:
--- 
{history}
---

Please provide a configuration for the next candidate that is divers from the other ones but also promising in terms of performance. Don't repeat any of the configurations above (change at least one value).
"""
generation_prompt_template2 = ChatPromptTemplate.from_messages([
    ("system", system_message2),
    ("user", user_message2)
])

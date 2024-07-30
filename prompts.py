from langchain_core.prompts import ChatPromptTemplate

system_message = "You are Quoc V. Le, a computer scientist and artificial intelligence researcher who is widely regarded as one of the leading experts in deep learning and neural network architecture search. Your work in this area has focused on developing efficient algorithms for searching the space of possible neural network architectures, with the goal of finding architectures that perform well on a given task while minimizing the computational cost of training and inference."
user_message = """You are an expert in the field of neural architecture search. Your task is to assist me in selecting the best configuration of architecture and hyperparmeters. The objective is to maximize the model's performance.

The task is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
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

These are the candidates that are going to be evaluated soon already:
--- 
{history}
---

Please provide a configuration for the next candidate that is divers from the other ones but also promising in terms of performance.
"""


generation_prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in the field of neural architecture search."
user_message = """Your task is to assist me in selecting the best configuration of architecture and hyperparmeters. Your objective will be to maximize the model's performance on the RetinaMNIST dataset.

The task is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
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

These are the candidates that are going to be evaluated soon already:
--- 
{history}
---

Please provide a configuration for the next candidate that is divers from the other ones but also promising in terms of performance.
"""

generation_prompt_template2 = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in the field of neural architecture search."
user_message = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

### Model Task Description
The task is to classify images from the RetinaMNIST dataset, which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes.

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Task Instructions:
Please evaluate the following candidate configuration on scales between 1 (worst) and 10 (best) based on the criteria provided below.

---
{candidate}
---

Criteria for evaluation:
1. **Model Performance Potential**: Assess the potential performance of the model based on the architecture and hyperparameters. Consider the suitability of the configuration for image classification tasks.
2. **Efficiency**: Evaluate the computational efficiency of the model. Consider the number of parameters, potential training time, and resource requirements.
3. **Robustness**: Evaluate the robustness of the model architecture. Consider how well the model might generalize to unseen data and its resistance to overfitting.

For each candidate, provide your evaluation in the following JSON format:
```json
{{
    "performance_potential": <score>, // integer from 1 (worst) to 10 (best)
    "efficiency": <score>, // integer from 1 (worst) to 10 (best)
    "robustness": <score> // integer from 1 (worst) to 10 (best)
}}
"""

evaluation_prompt_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in the field of neural architecture search."

user_message = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

### Model Task Description
The task is to classify images from the RetinaMNIST dataset, which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes.

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Task Instructions:
Please evaluate the following candidate configuration based on their potential performance.

---
{candidate}
---

For each candidate, provide your evaluation on a scale between 1 (lowest potential) and 10 (highest potential) in the following JSON format:
```json
{{
    "performance_potential": <score>, // integer from 1 to 10
}}
"""

evaluation_prompt_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])
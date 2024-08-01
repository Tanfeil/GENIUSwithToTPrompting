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
    "dropout_rate": x, // float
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
    "dropout_rate": x, // float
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

system_message = "You are an expert in neural architecture search."

user_message = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Current Configuration Performance Trace 
The trace of the current configuration from oldest to newest with the respective performance is the following: 

{trace}

### Scheduled Modifications
There are already some modifications scheduled to be evaluated. Here is a list: 

{history}

### Task Instructions
When you create a new modification, make sure to not replicate one of the modifications that is already scheduled.

Please provide a configuration for the next candidate that is diverse from the other ones but also promising in terms of performance. You can apply up to three of the following modifications:

1. **Change the number of filters in one or more convolutional layers.**
2. **Change the kernel size in one or more convolutional layers.**
3. **Add or remove batch normalization.**
4. **Change the pooling type (Max or Average pooling) or the pooling size.**
5. **Change the number of units in one or more fully connected layers.**
6. **Change the dropout rate.**
7. **Change the learning rate.**
8. **Change the batch size.**
9. **Change the optimizer or its hyperparameters.**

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
    "dropout_rate": x, // float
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
"""

modification_prompt_template_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in neural architecture search."

user_message = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Current Configuration Performance Trace
The trace of the current configuration from oldest to newest with the respective performance is the following: 

{trace}

### Scheduled Modifications
There are already some modifications scheduled to be evaluated. Here is a list: 

{history}

### Task Instructions
When you create a new modification, make sure to not replicate one of the modifications that is already scheduled.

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
    "dropout_rate": x, // float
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
"""

modification_prompt_template_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

system_message = "You are an expert in neural architecture search. "

user_message = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Current Configuration Performance Trace
The trace of the current configuration from oldest to newest with the respective performance is the following: 

{trace}

### Scheduled Modifications
There are already some modifications scheduled to be evaluated. Here is a list: 

{history}

### Task Instructions
When you create a new modification, make sure to not replicate one of the modifications that is already scheduled.

You can make up to five changes by outputting a list of five change modifications in a list. The possible valid change operators are the following: 
1. Change number of filters in convolutional layers -> change_number_of_filters(new_filter_sizes: List[int])
2. Change kernel size of convolutional layers -> change_kernel_sizes(new_kernel_sizes: List[int])
3. Add a convolutional layer -> add_conv_layer(number_of_filters: int, kernel_size: int) 
4. Remove convolutional layer -> remove_conv_layer(index_of_layer_to_remove: int)
5. Deactivate/remove batch normalization -> remove_batch_normalization()
6. Activate/add batch normalization -> add_batch_normalization()
7. Switch pooling type (switches between max and average) -> switch_pooling_type()
8. Change number of units in fully connected layers -> change_hidden_units(list_of_unit_numbers: List[int]) 
9. Add fully connected layer -> add_fully_connected_layer(number_of_units: int)
10. Remove fully connected layer -> remove_fully_connected_layer(index_of_layer: int)
11. Change the dropout rate -> change_dropout_rate(new_dropout_rate: float)
12. Change the learning rate -> change_learning_rate(new_learning_rate: float) 
13. Change the batch size -> change_batch_size(new_batch_size: int) 
14. Change the optimizer -> change_optimizer(new_optimizer: str, dict_of_hyperparameters_of_optimizer: Dict[str, Any])

Now, think about the changes you want to apply. Give a reason for each change first and then what you want to change. Make sure to only choose up to 5 changes. 

Finally, output the list of change operators as a numbered markdown list of operators like this: 
1. Reason: ... - add_conv_layer(32, 3)
2. ...
"""

modification_prompt_template_operators = ChatPromptTemplate.from_messages([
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


system_message = "You are an expert in the field of neural architecture search."
user_message = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

### Model Task Description
The task is to classify images from the RetinaMNIST dataset, which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes.

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not.
- then, you can choose to use max or average pooling with a specified pool size.
- next, you can add fully connected layers with ReLU activation functions where you can specify the number of units (you don't need to add a final layer with 5 units as it will be added automatically).

### Task Instructions:
Please evaluate the following candidate configuration on scales between 1 (worst) and 10 (best) based on the criteria provided below. Here is list of configurations with their respective performance as a reference: 

##### Reference Configurations
{trace} 


##### Candidate Configuration
Now, here is the candidate configuration that you have to evaluate.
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

continuous_evaluation_prompt_restricted = ChatPromptTemplate.from_messages([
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
Please evaluate the following candidate configuration based on its potential performance. Here is list of configurations with their respective performance as a reference: 

##### Reference Configurations
{trace} 


##### Candidate Configuration
Now, here is the candidate configuration that you have to evaluate.
---
{candidate}
---

For each candidate, provide your evaluation on a scale between 1 (lowest potential) and 10 (highest potential) in the following JSON format:
```json
{{
    "performance_potential": <score>, // integer from 1 to 10
}}
"""

continuous_evaluation_prompt_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("user", user_message)
])

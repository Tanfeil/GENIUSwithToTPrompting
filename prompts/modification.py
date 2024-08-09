"""
This module contains prompt templates for modifying existing neural architecture and hyperparameters configurations to
 optimize model performance.

Prompt Templates:
- `modification_prompt_template_restricted`: Assists in modifying configurations with a restricted set of modifications.
- `modification_prompt_template_unrestricted`: Assists in modifying configurations with a broader range of possible
 changes.
- `modification_prompt_template_operators`: Assists in modifying configurations by specifying a list of change
 operations.

Imports:
- `ChatPromptTemplate` from `langchain_core.prompts`: A class for creating chat-based prompts.
"""
from langchain_core.prompts import ChatPromptTemplate

system_message1 = "You are an expert in neural architecture search."
user_message1 = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not. After each convolutional layer, there is a max pooling layer with kernel size of 2 and stride of 2 (fixed, you can't change).
- then, you can choose to use adaptive average pooling with pooling size of 1 or no pooling at all (none).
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
4. **Change the pooling type (None or Average pooling) or the pooling size.**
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
"""
modification_prompt_template_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message1),
    ("user", user_message1)
])
system_message2 = "You are an expert in neural architecture search."
user_message2 = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not. After each convolutional layer, there is a max pooling layer with kernel size of 2 and stride of 2 (fixed, you can't change).
- then, you can choose to use adaptive average pooling with pooling size of 1 or no pooling at all (none).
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
"""
modification_prompt_template_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message2),
    ("user", user_message2)
])
system_message3 = "You are an expert in neural architecture search. "
user_message3 = """Your task is to modify the existing architecture and hyperparameters configuration to optimize model performance. 

### Model Task Description
The task of the model is to classify images from the RetinaMNIST dataset which is a medical dataset of retinal images. The images are of the size 28x28 and there are 5 classes. 

The architecture of the final model is as follows: 
- first, we have convolutional layers with optional batch normalization and ReLU activation functions where you can specify the number of filters, kernel size and whether to use batch normalization or not. After each convolutional layer, there is a max pooling layer with kernel size of 2 and stride of 2 (fixed, you can't change).
- then, you can choose to use adaptive average pooling with pooling size of 1 or no pooling at all (none).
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
7. Switch pooling type (switches between none and global average) -> switch_pooling_type()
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
    ("system", system_message3),
    ("user", user_message3)
])

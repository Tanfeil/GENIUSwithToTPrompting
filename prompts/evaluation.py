"""
This module contains prompt templates for evaluating configurations in neural architecture search.

Prompt Templates:
- `evaluation_prompt_restricted`: Evaluates configurations based on performance, efficiency, and robustness.
- `evaluation_prompt_unrestricted`: Evaluates configurations based solely on performance potential.
- `continuous_evaluation_prompt_restricted`: Evaluates configurations with a reference list based on performance,
 efficiency, and robustness.
- `continuous_evaluation_prompt_unrestricted`: Evaluates configurations with a reference list based solely on
 performance potential.

Imports:
- `ChatPromptTemplate` from `langchain_core.prompts`: A class for creating chat-based prompts.
"""
from langchain_core.prompts import ChatPromptTemplate

system_message1 = "You are an expert in the field of neural architecture search."
user_message1 = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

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
```
"""
evaluation_prompt_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message1),
    ("user", user_message1)
])
system_message2 = "You are an expert in the field of neural architecture search."
user_message2 = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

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
```
"""
evaluation_prompt_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message2),
    ("user", user_message2)
])
system_message3 = "You are an expert in the field of neural architecture search."
user_message3 = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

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
```
"""
continuous_evaluation_prompt_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message3),
    ("user", user_message3)
])
system_message4 = "You are an expert in the field of neural architecture search."
user_message4 = """Your task is to assist me in evaluating the best configuration of architecture and hyperparameters. The objective is to maximize the model's performance.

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
```
"""
continuous_evaluation_prompt_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message4),
    ("user", user_message4)
])

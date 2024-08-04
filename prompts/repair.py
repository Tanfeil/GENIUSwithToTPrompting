from langchain_core.prompts import ChatPromptTemplate

system_message1 = "You are an expert in extracting JSON data in the correct format from a written text to structure the output."
user_message1 = """
Your task is to extract the three performance scores from the text and provide them as a JSON block as output like the following: 
```json
{{
    "performance_potential": <score>, // integer from 1 (worst) to 10 (best)
    "efficiency": <score>, // integer from 1 (worst) to 10 (best)
    "robustness": <score> // integer from 1 (worst) to 10 (best)
}}
```

If a score is not provided, you should assign a default value of 0. 

Here is the output text:
--- 
{output}
---

Please provide the JSON block with the extracted scores.
"""
repair_evaluation_prompt_restricted = ChatPromptTemplate.from_messages([
    ("system", system_message1),
    ("user", user_message1)
])

system_message2 = "You are an expert in extracting JSON data in the correct format from a written text to structure the output."
user_message2 = """
Your task is to extract the performance score from the text and provide them as a JSON block as output like the following: 
```json
{{
    "performance_potential": <score>, // integer from 1 (worst) to 10 (best)
}}
```

If a score is not provided, you should assign a default value of 0. 

Here is the output text:
--- 
{output}
---

Please provide the JSON block with the extracted score.
"""
repair_evaluation_prompt_unrestricted = ChatPromptTemplate.from_messages([
    ("system", system_message2),
    ("user", user_message2)
])
# this file contains the code to access the LLM with is a ChatModel from langchain using the adapter for Ollama
# instructions for the setup can be found in the readme
from typing import List, Dict

from langchain_community.chat_models.ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


def init_ollama(
        model: str = "mistral",
        temperature: float = 0,
        top_k: int = 40,
        top_p: float = 0.9,
        num_ctx: int = 8192,
        num_predict: int = -1,
) -> ChatOllama:
    return ChatOllama(
        model=model,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )


def generate_llm_response(prompt_inputs: List[Dict[str, str]], prompt_template: ChatPromptTemplate,
                          chat_model: ChatOllama) -> List[str]:
    prompts = prompt_template.batch(prompt_inputs)
    responses = chat_model.batch(prompts)
    return [response.content for response in responses]

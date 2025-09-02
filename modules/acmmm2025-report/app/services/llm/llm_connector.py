# app/services/llm/llm_connector.py

from app.services.llm.base import LLMConnector
from app.services.llm.gemini import GeminiConnector

class LLMFactory:
    def __init__(self) -> None:
        pass

    def get_llm_connector(self, llm_provider: str, llm_model: str, llm_api_key: str) -> LLMConnector:
        if llm_provider == "gemini":
            return GeminiConnector(llm_api_key=llm_api_key, llm_model=llm_model)
        else:
            raise ValueError(f"Unsupported LLM provider: {llm_provider}")
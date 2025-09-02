# app/services/llm/base.py

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

class LLMConnector(ABC):
    @abstractmethod
    async def call_with_structured_output(self, 
                                    prompt: str, 
                                    schema: Any, 
                                    images: Optional[List[str]] = None,
                                    messages: Optional[List[Dict[str, str]]] = None, 
                                    system_prompt: Optional[str] = None, 
                                    max_output_tokens: Optional[int] = 2048) -> Any:
        pass
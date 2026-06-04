from abc import ABC, abstractmethod
from src.models import LLMRequest, LLMResponse

class BaseProvider(ABC):
    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        pass
    
    @abstractmethod
    async def stream(self, request: LLMRequest):
        pass
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        pass
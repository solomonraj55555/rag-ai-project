import asyncio
import aiohttp
from src.base_provider import BaseProvider
from src.models import LLMRequest, LLMResponse, Provider

class OllamaProvider(BaseProvider):
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.default_model = "phi3"
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        ollama_messages = []
        for msg in request.messages:
            ollama_messages.append({
                "role": msg.role.value,
                "content": msg.content
            })
        
        payload = {
            "model": request.model or self.default_model,
            "messages": ollama_messages,
            "temperature": request.temperature,
            "stream": False
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:
                result = await response.json()
                
                return LLMResponse(
                    content=result.get("message", {}).get("content", ""),
                    provider=Provider.OLLAMA,
                    model_used=request.model or self.default_model,
                    tokens_prompt=0,
                    tokens_completion=0
                )
    
    async def stream(self, request: LLMRequest):
        ollama_messages = []
        for msg in request.messages:
            ollama_messages.append({
                "role": msg.role.value,
                "content": msg.content
            })
        
        payload = {
            "model": request.model or self.default_model,
            "messages": ollama_messages,
            "temperature": request.temperature,
            "stream": True
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:
                async for line in response.content:
                    if line:
                        import json
                        chunk = json.loads(line)
                        if "message" in chunk:
                            yield chunk["message"]["content"]
    
    def count_tokens(self, text: str) -> int:
        return len(text) // 4
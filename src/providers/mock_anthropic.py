import asyncio
from src.base_provider import BaseProvider
from src.models import LLMRequest, LLMResponse, Provider

class MockAnthropicProvider(BaseProvider):
    async def generate(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0.1)
        
        last_user_msg = ""
        for msg in reversed(request.messages):
            if msg.role.value == "user":
                last_user_msg = msg.content
                break
        
        mock_response = f"[MOCK ANTHROPIC] Claude heard: '{last_user_msg}'. Mock response complete."
        
        return LLMResponse(
            content=mock_response,
            provider=Provider.ANTHROPIC,
            model_used="claude-3-haiku-mock",
            tokens_prompt=len(last_user_msg) // 4,
            tokens_completion=len(mock_response) // 4
        )
    
    async def stream(self, request: LLMRequest):
        response = await self.generate(request)
        for char in response.content:
            yield char
            await asyncio.sleep(0.02)
    
    def count_tokens(self, text: str) -> int:
        return len(text) // 4
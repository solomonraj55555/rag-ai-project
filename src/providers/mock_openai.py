import asyncio
from src.base_provider import BaseProvider
from src.models import LLMRequest, LLMResponse, Provider

class MockOpenAIProvider(BaseProvider):
    async def generate(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0.1)
        
        last_user_msg = ""
        for msg in reversed(request.messages):
            if msg.role.value == "user":
                last_user_msg = msg.content
                break
        
        mock_response = f"[MOCK OPENAI] You said: '{last_user_msg}'. This is a simulated response."
        
        return LLMResponse(
            content=mock_response,
            provider=Provider.OPENAI,
            model_used="gpt-3.5-turbo-mock",
            tokens_prompt=len(last_user_msg) // 4,
            tokens_completion=len(mock_response) // 4
        )
    
    async def stream(self, request: LLMRequest):
        response = await self.generate(request)
        words = response.content.split()
        for word in words:
            yield word + " "
            await asyncio.sleep(0.05)
    
    def count_tokens(self, text: str) -> int:
        return len(text) // 4
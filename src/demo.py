from src.async_llm_client import AsyncLLMClient
from src.providers.mock_openai import MockOpenAIProvider
from src.models import Message, MessageRole, LLMRequest, Provider
import asyncio

client = AsyncLLMClient()
client.register_provider(Provider.OPENAI, MockOpenAIProvider())
request = LLMRequest(messages=[Message(role=MessageRole.USER, content="Hello AI")])

async def demo():
    resp = await client.generate(request, Provider.OPENAI)
    print(resp.content)

asyncio.run(demo())
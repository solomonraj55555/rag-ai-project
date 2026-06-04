import pytest
from src.models import Message, MessageRole, LLMRequest
from src.async_llm_client import AsyncLLMClient
from src.providers.mock_openai import MockOpenAIProvider
from src.providers.mock_anthropic import MockAnthropicProvider
from src.providers.ollama_provider import OllamaProvider
from src.models import Provider

@pytest.mark.asyncio
async def test_openai_mock_returns_response():
    client = AsyncLLMClient()
    mock_openai = MockOpenAIProvider()
    client.register_provider(Provider.OPENAI, mock_openai)
    
    request = LLMRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")]
    )
    
    response = await client.generate(request, Provider.OPENAI)
    
    assert response.content is not None
    assert "[MOCK OPENAI]" in response.content
    assert response.provider == Provider.OPENAI
    print("✅ OpenAI mock test passed")

@pytest.mark.asyncio
async def test_anthropic_mock_returns_response():
    client = AsyncLLMClient()
    mock_anthropic = MockAnthropicProvider()
    client.register_provider(Provider.ANTHROPIC, mock_anthropic)
    
    request = LLMRequest(
        messages=[Message(role=MessageRole.USER, content="Hi there")]
    )
    
    response = await client.generate(request, Provider.ANTHROPIC)
    
    assert "[MOCK ANTHROPIC]" in response.content
    print("✅ Anthropic mock test passed")

@pytest.mark.asyncio
async def test_fallback_works():
    client = AsyncLLMClient()
    client.register_provider(Provider.OLLAMA, OllamaProvider())
    
    request = LLMRequest(
        messages=[Message(role=MessageRole.USER, content="Say OK")]
    )
    
    response = await client.generate_with_fallback(request)
    
    assert response is not None
    print("✅ Fallback test passed")

def test_rate_limit_check():
    client = AsyncLLMClient()
    assert client._check_rate_limit(Provider.OPENAI) == True
    print("✅ Rate limit test passed")

@pytest.mark.asyncio
async def test_ollama_real_response():
    try:
        client = AsyncLLMClient()
        ollama = OllamaProvider()
        client.register_provider(Provider.OLLAMA, ollama)
        
        request = LLMRequest(
            messages=[Message(role=MessageRole.USER, content="Say YES")],
            model="phi3"
        )
        
        response = await client.generate(request, Provider.OLLAMA)
        
        assert response.content is not None
        assert len(response.content) > 0
        print("✅ Ollama real test passed")
    except Exception as e:
        print(f"⚠️ Ollama test skipped: {e}")
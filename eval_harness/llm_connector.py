"""
LLM Connector – Uses the async client from Day 1-2 to get responses from models.
Currently uses mocks (no API keys). Replace with real providers later.
"""

import sys
import os
import asyncio

# Add parent directory to path so we can import the Day 1-2 client
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your existing async client and models
from src.async_llm_client import AsyncLLMClient
from src.models import LLMRequest, Message, MessageRole, Provider
from src.providers.mock_openai import MockOpenAIProvider
from src.providers.mock_anthropic import MockAnthropicProvider
from src.providers.ollama_provider import OllamaProvider

# Import the prompt strategies
from prompt_strategies import (
    zero_shot_prompt,
    few_shot_prompt,
    chain_of_thought_prompt,
    self_consistency_prompt,
    extract_final_answer
)

# ============================================================
# Map strategy names to prompt functions
# ============================================================
STRATEGY_PROMPT_MAP = {
    "zero_shot": zero_shot_prompt,
    "few_shot": few_shot_prompt,
    "chain_of_thought": chain_of_thought_prompt,
    "self_consistency": self_consistency_prompt,
}

# ============================================================
# Model configuration (which provider to use for each model)
# ============================================================
# For mocks, we map all model names to the mock providers.
# For real implementations, you would map to actual providers (OpenAI, Anthropic, Ollama).
MODEL_PROVIDER_MAP = {
    "gpt-3.5-turbo": Provider.OPENAI,
    "llama3-8b-8192": Provider.ANTHROPIC,   # Using mock Anthropic for now
    "gemini-1.5-flash": Provider.OLLAMA,    # Using Ollama for now (or keep mock)
}

# ============================================================
# Helper: Get a response from a specific model using a prompt
# ============================================================
async def get_response(model_name: str, prompt: str, use_mock: bool = True) -> str:
    """
    Send a prompt to a model and return the response text.
    If use_mock is True, uses mock providers (no API keys needed).
    """
    # Create client and register providers based on use_mock
    client = AsyncLLMClient()
    
    if use_mock:
        # Register mock providers (no keys needed)
        client.register_provider(Provider.OPENAI, MockOpenAIProvider())
        client.register_provider(Provider.ANTHROPIC, MockAnthropicProvider())
        client.register_provider(Provider.OLLAMA, OllamaProvider())
    else:
        # TODO: Register real providers when you have API keys
        # For now, fall back to mocks
        client.register_provider(Provider.OPENAI, MockOpenAIProvider())
        client.register_provider(Provider.ANTHROPIC, MockAnthropicProvider())
        client.register_provider(Provider.OLLAMA, OllamaProvider())
    
    # Determine which provider to use for this model
    provider = MODEL_PROVIDER_MAP.get(model_name, Provider.OPENAI)
    
    # Create a single message from the prompt
    request = LLMRequest(
        messages=[Message(role=MessageRole.USER, content=prompt)]
    )
    
    # Generate response
    try:
        response = await client.generate(request, provider)
        return response.content
    except Exception as e:
        print(f"Error calling {model_name}: {e}")
        return "ERROR: Failed to get response"

# ============================================================
# Helper: Self-consistency (multiple samples, then vote)
# ============================================================
async def get_self_consistency_response(model_name: str, question: str, 
                                         num_samples: int = 5,
                                         use_mock: bool = True) -> str:
    """
    Generate multiple reasoning paths (num_samples) and return the majority final answer.
    """
    responses = []
    final_answers = []
    
    for i in range(num_samples):
        prompt = self_consistency_prompt(question)
        response = await get_response(model_name, prompt, use_mock)
        responses.append(response)
        final_ans = extract_final_answer(response)
        final_answers.append(final_ans)
    
    # Find majority answer (simplest: take the most common final answer)
    from collections import Counter
    vote_counts = Counter(final_answers)
    majority_answer = vote_counts.most_common(1)[0][0]
    
    return majority_answer

# ============================================================
# Synchronous wrapper for easier calling in evaluation script
# ============================================================
def get_response_sync(model_name: str, strategy: str, question: str, 
                      use_mock: bool = True) -> str:
    """
    Synchronous version of get_response (handles async for you).
    Also handles self-consistency specially.
    """
    if strategy == "self_consistency":
        return asyncio.run(
            get_self_consistency_response(model_name, question, use_mock=use_mock)
        )
    
    prompt_func = STRATEGY_PROMPT_MAP[strategy]
    if strategy == "few_shot":
        from config import FEW_SHOT_EXAMPLES
        prompt = prompt_func(question, examples=FEW_SHOT_EXAMPLES)
    else:
        prompt = prompt_func(question)
    
    return asyncio.run(get_response(model_name, prompt, use_mock=use_mock))


# ============================================================
# Simple test (run only if executed directly)
# ============================================================
if __name__ == "__main__":
    print("Testing LLM Connector (using mocks)...")
    
    test_model = "gpt-3.5-turbo"
    test_question = "What is the capital of France?"
    
    for strategy in ["zero_shot", "few_shot", "chain_of_thought"]:
        print(f"\nStrategy: {strategy}")
        response = get_response_sync(test_model, strategy, test_question, use_mock=True)
        print(f"Response: {response[:100]}...")
    
    print("\nSelf-consistency test:")
    sc_response = get_response_sync(test_model, "self_consistency", test_question, use_mock=True)
    print(f"Final answer: {sc_response}")
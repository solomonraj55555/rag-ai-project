import asyncio
import time
from typing import Dict
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

from src.models import LLMRequest, LLMResponse, Provider
from src.base_provider import BaseProvider

class AsyncLLMClient:
    def __init__(self):
        self.providers: Dict[Provider, BaseProvider] = {}
        self.rate_limits: Dict[Provider, int] = {
            Provider.OPENAI: 500,
            Provider.ANTHROPIC: 400,
            Provider.OLLAMA: 1000
        }
        self.request_timestamps: Dict[Provider, list] = {
            Provider.OPENAI: [],
            Provider.ANTHROPIC: [],
            Provider.OLLAMA: []
        }
    
    def register_provider(self, provider: Provider, client: BaseProvider):
        self.providers[provider] = client
    
    def _check_rate_limit(self, provider: Provider) -> bool:
        now = time.time()
        one_minute_ago = now - 60
        
        self.request_timestamps[provider] = [
            ts for ts in self.request_timestamps[provider] 
            if ts > one_minute_ago
        ]
        
        return len(self.request_timestamps[provider]) < self.rate_limits[provider]
    
    def _wait_for_rate_limit(self, provider: Provider):
        while not self._check_rate_limit(provider):
            time.sleep(0.1)
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10)
    )
    async def generate(self, request: LLMRequest, provider: Provider) -> LLMResponse:
        self._wait_for_rate_limit(provider)
        
        if provider not in self.providers:
            raise ValueError(f"Provider {provider} not registered")
        
        provider_client = self.providers[provider]
        self.request_timestamps[provider].append(time.time())
        
        try:
            response = await provider_client.generate(request)
            return response
        except Exception as e:
            print(f"Provider {provider} failed: {e}")
            raise
    
    async def generate_with_fallback(self, request: LLMRequest) -> LLMResponse:
        providers_to_try = [Provider.OPENAI, Provider.ANTHROPIC, Provider.OLLAMA]
        
        for provider in providers_to_try:
            if provider in self.providers:
                try:
                    return await self.generate(request, provider)
                except Exception as e:
                    print(f"Fallback: {provider} failed: {e}")
                    continue
        
        raise Exception("All providers failed")
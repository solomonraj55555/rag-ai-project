from pydantic import BaseModel
from enum import Enum
from datetime import datetime

class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"

class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"

class Message(BaseModel):
    role: MessageRole
    content: str

class LLMRequest(BaseModel):
    messages: list[Message]
    model: str = None
    temperature: float = 0.7

class LLMResponse(BaseModel):
    content: str
    provider: Provider
    model_used: str
    tokens_prompt: int
    tokens_completion: int
from src.models import Message, MessageRole, LLMRequest

def test_message():
    msg = Message(role=MessageRole.USER, content="Hello")
    assert msg.content == "Hello"
    print("✅ Test passed")

test_message()
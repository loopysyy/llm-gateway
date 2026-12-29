import pytest
from pydantic import ValidationError
from app.schemas import ChatRequest,ChatMessage


def test_chat_request_default_values():
    request = ChatRequest(
        model="qwen",
        message="你好"
    )

    assert request.temperature == 0.7
    assert request.stream is False


def test_empty_message():
    with pytest.raises(ValidationError):
        ChatRequest(model="qwen", message="")


@pytest.mark.parametrize("temperature", [-0.1, 2.1, 3])
def test_invalid_temperature(temperature):
    with pytest.raises(ValidationError):
        ChatRequest(
            model="qwen",
            message="你好",
            temperature=temperature
        )


def test_missing_message():
    with pytest.raises(ValidationError):
        ChatRequest(model="qwen")

        
def test_default_provider():
    request = ChatRequest(
        model="qwen",
        message="你好"
    )
    assert request.provider == "ollama"


def test_remote_provider():
    request = ChatRequest(
        provider="remote",
        model="Test_Model",
        message="你好"
    )
    assert request.provider == "remote"


def test_invalid_provider():
    with pytest.raises(ValidationError):
        ChatRequest(
            provider="abc",
            model="Test_Model",
            message="你好"
        )

def test_default_history():
    request = ChatRequest(
        model = "qwen",
        message="你好"
    )

    assert request.history == []

def test_valid_history():
    request = ChatRequest(
        model = "qwen",
        message="我是谁",
        history = [
            ChatMessage(role="user", content="我叫小明"),
            ChatMessage(role="assistant", content="你好，小明")
        ]
    )

    assert len(request.history) == 2
    assert request.history[0].role == "user"
    assert request.history[1].content == "你好，小明"

def test_invalid_role():
    with pytest.raises(ValidationError):
        ChatRequest(
            model = "qwen",
            message="我是谁",
            history = [
                ChatMessage.model_validate({
                    "role": "admin",
                    "content": "你好"
                })
            ]
        )

def test_empty_content():
    with pytest.raises(ValidationError):
        ChatRequest(
            model="qwen",
            message = "你好",
            history=[
                ChatMessage.model_validate(
                    {
                        "role": "user",
                        "content": ""
                    }
                )
            ]
        )

def test_history_isolation():
    request1 = ChatRequest(
        model = "qwen",
        message = "你好"
    )

    request2 = ChatRequest(
        model= "qwen",
        message= "我是李明"
    )

    request1.history.append(ChatMessage.model_validate({"role":"user","content":"我是李明"}))

    assert len(request1.history) == 1
    assert request2.history == []
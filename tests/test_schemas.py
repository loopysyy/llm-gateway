import pytest
from pydantic import ValidationError
from app.schemas import ChatRequest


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
        ChatRequest(
            model="qwen",
            message = ""
        )
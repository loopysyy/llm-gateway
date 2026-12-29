from app.main import chat
from app.schemas import ChatRequest, ChatResponse
from unittest.mock import patch

def test_remote_route():
    request = ChatRequest(
        provider="remote",
        model="Test_Model",
        message="你好"
    )
    with (
    patch("app.main.ollama_provider.call_model") as mock_ollama,
    patch("app.main.remote_provider.call_model") as mock_remote
):
        expected = ChatResponse(
            success=True,
            model=request.model,
            content="你好！"
        )
        mock_remote.return_value = expected
        result = chat(request=request)

        mock_remote.assert_called_once_with(request)
        mock_ollama.assert_not_called()

        assert result == expected

def test_ollama_route():
    request = ChatRequest(
        provider = "ollama",
        model = "qwen",
        message = "你好"
    )

    with (
    patch("app.main.ollama_provider.call_model") as mock_ollama,
    patch("app.main.remote_provider.call_model") as mock_remote
):
        expected = ChatResponse(
            success=True,
            model=request.model,
            content = "你好"
        )

        mock_ollama.return_value = expected
        result = chat(request=request)

        mock_ollama.assert_called_once_with(request)
        mock_remote.assert_not_called()

        assert result == expected

def test_default_route():
    request = ChatRequest(
        model = "Default_model",
        message="你好"
    )

    with(
        patch("app.main.ollama_provider.call_model") as mock_ollama,
        patch("app.main.remote_provider.call_model") as mock_remote
    ):
        expected = ChatResponse(
            success=True,
            model=request.model,
            content="你好"
        )

        mock_ollama.return_value = expected
        result = chat(request=request)

        mock_ollama.assert_called_once_with(request)
        mock_remote.assert_not_called()
        assert result == expected
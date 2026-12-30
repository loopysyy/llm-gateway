from unittest.mock import Mock, patch
from app.providers.ollama import OllamaProvider
from app.schemas import ChatRequest,ChatMessage
import requests
import pytest

@pytest.fixture
def provider():
    return OllamaProvider("http://localhost:11434")

@pytest.fixture
def chat_request():
    return ChatRequest(
        model="qwen",
        message="你好"
    )

@pytest.fixture
def chat_stream_request():
    return ChatRequest(
        model = "qwen",
        message = "你好",
        stream = True
    )

def test_ollama_success(provider,chat_request):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "你好！"
                }
            }
        ],
        "usage": {
            "total_tokens": 20
        }
    }

    mock_response.raise_for_status.return_value = None

    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response

        result = provider.call_model(chat_request)

        assert result.success is True
        assert result.model == "qwen"
        assert result.content == "你好！"
        assert result.total_tokens == 20
        assert result.error is None


def test_ollama_timeout(provider,chat_request):
    
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.side_effect = requests.exceptions.Timeout()


        result = provider.call_model(chat_request)
        assert result.success is False
        assert result.model == "qwen"
        assert result.content is None
        assert result.total_tokens is None
        assert result.error == "模型连接超时"

def test_ollama_connection_error(provider,chat_request):

    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.side_effect = requests.exceptions.ConnectionError()
        result = provider.call_model(chat_request)
        assert result.success is False
        assert result.model == "qwen"
        assert result.content is None
        assert result.total_tokens is None
        assert result.error == "服务器连接失败"

def test_ollama_http_error(provider,chat_request):
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("404 Not Found")
    )
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response
        result = provider.call_model(chat_request)
        assert result.success is False
        assert result.model == "qwen"
        assert result.content is None
        assert result.total_tokens is None
        assert result.error == "上游服务返回 HTTP 错误"

def test_ollama_invalid_json(provider,chat_request):
    mock_response = Mock()
    mock_response.json.side_effect=(
        requests.exceptions.JSONDecodeError(
            "Invalid JSON",
            "not json",
            0
        )
    )
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response
        result = provider.call_model(chat_request)
        assert result.success is False
        assert result.model == "qwen"
        assert result.content is None
        assert result.total_tokens is None
        assert result.error == "上游响应不是合法 JSON"

def test_ollama_invalid_response(provider,chat_request):
    mock_response = Mock()
    
    mock_response.json.return_value = {
        "usage": {
            "total_tokens": 20
        }
    } 
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response
        result = provider.call_model(chat_request)

        assert result.success is False
        assert result.model == "qwen"
        assert result.content is None
        assert result.total_tokens is None
        assert result.error == "上游响应格式异常"

def test_ollama_missing_usage(provider, chat_request):
    mock_response = Mock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                "content": "你好！"
                }
            }
        ]
    }

    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response
        result = provider.call_model(chat_request)
    
        assert result.success is True
        assert result.model == "qwen"
        assert result.content == "你好！"
        assert result.total_tokens is None
        assert result.error is None

def test_ollama_multi_turn(provider):
    request = ChatRequest(
        model = "qwen",
        message = "我是李明",
        history=[
            ChatMessage.model_validate(
                {"role":"user","content":"你好，你是谁"}
            ),
            ChatMessage.model_validate(
                {"role":"assistant","content":"我是千问"}
            )
        ]
    )
    mock_response = Mock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                "content": "你好，李明！"
                }
            }
        ]
    }
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value = mock_response
        result = provider.call_model(request)
        payload = mock_post.call_args.kwargs["json"]
        messages = payload["messages"]
        expected_messages = [
            {"role": "user", "content": "你好，你是谁"},
            {"role": "assistant", "content": "我是千问"},
            {"role": "user", "content": "我是李明"}
        ]

        assert result.success is True
        assert messages == expected_messages
        assert len(request.history) == 2

def test_ollama_stream_success(provider,chat_stream_request):
    mock_response = Mock()
    mock_response.iter_lines.return_value = [
    'data: {"choices":[{"delta":{"content":"你好"}}]}'.encode("utf-8"),
    'data: {"choices":[{"delta":{"content":"世界"}}]}'.encode("utf-8"),
    b'data: [DONE]',
    'data: {"choices":[{"delta":{"content":"不应该出现"}}]}'.encode("utf-8")
    ]

    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value.__enter__.return_value = mock_response
        stream = provider.stream_model(chat_stream_request)
        mock_post.assert_not_called()

        result = list(stream)
        mock_post.assert_called_once()
        
        assert result == ["你好","世界"]
        kwargs = mock_post.call_args.kwargs
        assert kwargs["stream"] is True
        assert kwargs["json"]["stream"] is True

def test_ollama_stream_timeout(provider,chat_stream_request):
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.side_effect = requests.exceptions.Timeout()
        stream = provider.stream_model(chat_stream_request)

        with pytest.raises(RuntimeError,match = "模型连接超时"):
            next(stream)
        mock_post.assert_called_once()

def test_ollama_stream_connection_error(provider,chat_stream_request):
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.side_effect = requests.exceptions.ConnectionError()
        stream = provider.stream_model(chat_stream_request)

        with pytest.raises(RuntimeError,match="服务器连接失败"):
            next(stream)

        mock_post.assert_called_once()

def test_ollama_stream_http_error(provider,chat_stream_request):

    mock_response = Mock()
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")
    with patch("app.providers.base.requests.post") as mock_post:
        
        mock_post.return_value.__enter__.return_value = mock_response
        stream = provider.stream_model(chat_stream_request)

        with pytest.raises(RuntimeError,match = "上游服务返回 HTTP 错误"):
            next(stream)

        mock_post.assert_called_once()

def test_ollama_stream_invalid_json(provider,chat_stream_request):
    mock_response = Mock()
    mock_response.iter_lines.return_value = [
        b'data: not json'
    ]

    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value.__enter__.return_value = mock_response
        stream = provider.stream_model(chat_stream_request)

        with pytest.raises(RuntimeError,match="上游响应不是合法 JSON"):
            next(stream)
        mock_post.assert_called_once()

def test_ollama_stream_invalid_response(provider,chat_stream_request):
    mock_response = Mock()
    mock_response.iter_lines.return_value = [
        b'data: {"foo": "bar"}'
    ]
    with patch("app.providers.base.requests.post") as mock_post:
        mock_post.return_value.__enter__.return_value = mock_response
        stream = provider.stream_model(chat_stream_request)

        with pytest.raises(RuntimeError,match = "上游响应格式异常"):
            next(stream)
        mock_post.assert_called_once()
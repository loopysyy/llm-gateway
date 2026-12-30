from app.main import format_sse, safe_stream
from app.providers.base import BaseProvider
from app.schemas import ChatRequest
from unittest.mock import Mock, patch
from app.main import chat
from fastapi.responses import StreamingResponse

lines = [
    'data: {"choices":[{"delta":{"content":"你好"}}]}',
    'data: {"choices":[{"delta":{"content":"世界"}}]}'
]
def test_format_sse():
    assert format_sse("message",{"content":"你好"}) == 'event: message\ndata: {"content": "你好"}\n\n'

def test_safe_stream_success():
    stream = iter(["你好", "我是", "人工智能"])
    result = list(safe_stream(stream))
    assert result[0] == 'event: message\ndata: {"content": "你好"}\n\n'
    assert result[1] == 'event: message\ndata: {"content": "我是"}\n\n'
    assert result[2] == 'event: message\ndata: {"content": "人工智能"}\n\n'
    assert result[3] == 'event: done\ndata: {}\n\n'
    assert len(result) == 4

def fake_stream():
    yield "你好"
    yield "我是"
    raise RuntimeError("模型连接超时")

def test_safe_stream_error():
    stream = fake_stream()
    result = list(safe_stream(stream))
    expected = [
        format_sse("message",{"content":"你好"}),
        format_sse("message",{"content":"我是"}),
        format_sse("error",{"error":"模型连接超时"})
    ]

    assert result == expected

def test_stream_missing_done():

    lines = [
        'data: {"choices":[{"delta":{"content":"你好"}}]}',
        'data: {"choices":[{"delta":{"content":"世界"}}]}'
    ]
    stream = BaseProvider.parse_stream(lines)
    result = list(safe_stream(stream))

    expected = [
        format_sse("message",{"content":"你好"}),
        format_sse("message",{"content":"世界"}),
        format_sse("error",{"error":"上游流式响应提前结束"})
    ]

    assert result == expected

def test_chat_stream_route():
    request = ChatRequest(
        provider = "ollama",
        model = "qwen",
        message = "你好",
        stream = True
    )

    with(
        patch("app.main.ollama_provider") as mock_ollama,
        patch("app.main.remote_provider") as mock_remote
    ):
        mock_ollama.stream_model.return_value = iter(["你好", "世界"])
        result = chat(request)

        mock_ollama.stream_model.assert_called_once_with(request)
        mock_ollama.call_model.assert_not_called()

        mock_remote.stream_model.assert_not_called()
        mock_remote.call_model.assert_not_called()

        assert isinstance(result,StreamingResponse)
        assert result.media_type == "text/event-stream"
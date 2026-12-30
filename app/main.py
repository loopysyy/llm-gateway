from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from app.schemas import ChatRequest,ChatResponse
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.config import settings
from collections.abc import Iterable, Iterator
import json

ollama_provider = OllamaProvider(
    api_url=settings.ollama_base_url,
    timeout=settings.ollama_timeout
)

remote_provider = OpenAICompatibleProvider(
    api_url=settings.remote_base_url,
    api_key=settings.remote_api_key,
    timeout=settings.remote_timeout
)

def format_sse(event: str, data: dict) -> str:
    result = json.dumps(data,ensure_ascii=False)
    message = f"event: {event}\ndata: {result}\n\n"
    return message

def safe_stream(stream: Iterator[str]) -> Iterable[str]:
    try:
        for chunk in stream:
            yield format_sse("message",{"content":chunk})
    except RuntimeError as e:
        yield format_sse("error",{"error":str(e)})
    else:
        yield format_sse("done",{})

app = FastAPI()

@app.get("/health")
def health_check():
    return {
        "status":"ok"
    }

@app.post("/chat",response_model = ChatResponse)
def chat(request:ChatRequest)-> ChatResponse | StreamingResponse:
    if request.provider == "ollama":
        provider = ollama_provider
    else:
        provider = remote_provider

    if request.stream:
        stream = provider.stream_model(request)
        return StreamingResponse(
            safe_stream(stream),
            media_type="text/event-stream"
        )

    return provider.call_model(request)
from fastapi import FastAPI
from app.schemas import ChatRequest,ChatResponse
from app.providers.ollama import OllamaProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.config import settings
ollama_provider = OllamaProvider(
    api_url=settings.ollama_base_url,
    timeout=settings.ollama_timeout
)

remote_provider = OpenAICompatibleProvider(
    api_url=settings.remote_base_url,
    api_key=settings.remote_api_key,
    timeout=settings.remote_timeout
)

app = FastAPI()

@app.get("/health")
def health_check():
    return {
        "status":"ok"
    }

@app.post("/chat",response_model = ChatResponse)
def chat(request:ChatRequest)-> ChatResponse:
    provider = request.provider
    if provider == "ollama":
        result = ollama_provider.call_model(request)
    elif provider == "remote":
        result = remote_provider.call_model(request)

    return result
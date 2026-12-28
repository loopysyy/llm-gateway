from fastapi import FastAPI
from app.schemas import ChatRequest,ChatResponse
from app.providers.ollama import OllamaProvider
from app.config import settings
ollama_provider = OllamaProvider(
    api_url=settings.ollama_base_url,
    timeout=settings.ollama_timeout
)

app = FastAPI()

@app.get("/health")
def health_check():
    return {
        "status":"ok"
    }

@app.post("/chat",response_model = ChatResponse)
def chat(request:ChatRequest)-> ChatResponse:
    # model = request.model
    # content = request.message

    return ollama_provider.call_model(request)

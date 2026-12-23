from fastapi import FastAPI
from app.schemas import ChatRequest,ChatResponse
from app.providers.ollama import OllamaProvider

ollama_provider = OllamaProvider(
    api_url="http://localhost:11434",
    timeout=180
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

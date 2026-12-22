from fastapi import FastAPI
from app.schemas import ChatRequest,ChatResponse

app = FastAPI()

@app.get("/health")
def health_check():
    return {
        "status":"ok"
    }

@app.post("/chat",response_model = ChatResponse)
def chat(request:ChatRequest)-> ChatResponse:
    model = request.model
    content = request.message
    return ChatResponse(
        success=True,
        model = model,
        content = content,
        total_tokens = 20,
        error = None
    )
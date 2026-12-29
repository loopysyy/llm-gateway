from pydantic import BaseModel,Field,ValidationError
from typing import Literal

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=4096)
class ChatRequest(BaseModel):
    provider: Literal["remote", "ollama"] = "ollama"
    model: str = Field(min_length = 1)
    message: str = Field(min_length = 1,max_length = 4096)
    history: list[ChatMessage] = Field(default_factory=list)
    temperature: float = Field(default = 0.7 , le = 2 , ge = 0)
    stream: bool = False

class ChatResponse(BaseModel):
    success: bool
    model: str = Field(min_length = 1)
    content: str | None = None 
    total_tokens: int | None = Field(default = None,ge = 0)
    error: str | None = None


# if __name__ == "__main__":
    
#     response1 = ChatResponse(
#     success=True,
#     model="qwen",
#     content="你好！",
#     total_tokens=20
#     )

#     response2 = ChatResponse(
#     success=False,
#     model="qwen",
#     error="模型连接超时"
#     )

#     print(response1.model_dump_json())
#     print(response2.model_dump_json())
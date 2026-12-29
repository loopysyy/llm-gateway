from abc import ABC,abstractmethod
from app.schemas import ChatRequest,ChatResponse
from pydantic import Field
class BaseProvider(ABC):
    def __init__(self,api_url: str,timeout: int = 180) -> None:
        self.api_url = api_url
        self.timeout = timeout
# 没有初始model是因为服务商配置和单次模型请求属于不同层次的数据。

    def build_messages(self,request:ChatRequest) -> list[dict[str,str]]:
        messages = []
        for message in request.history:
            message_dict = message.model_dump()
            messages.append(message_dict)
        current_message = {
            "role":"user",
            "content":request.message
        }
        messages.append(current_message)
        return messages

    @abstractmethod
    def get_provider(self)->str:
        pass

    @abstractmethod
    def call_model(self,request: ChatRequest) -> ChatResponse:
        pass
'''
ChatRequest 已有字段：model，message，temperature，stream
一个服务商可以同时提供多个模型
'''
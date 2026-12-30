from abc import ABC,abstractmethod
from app.schemas import ChatRequest,ChatResponse
from pydantic import ValidationError
import json,requests
from collections.abc import Iterable, Iterator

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

    def validate_config(self) -> str | None:
        return None

    def build_payload(
        self,
        request: ChatRequest,
        stream_flag: bool
    ) -> dict[str, str | bool | float | list[dict[str, str]]]:
        return {
            "model": request.model,
            "messages": self.build_messages(request),
            "temperature": request.temperature,
            "stream": stream_flag
        }
    
    @abstractmethod
    def build_headers(self) -> dict[str,str]:
        pass

    @abstractmethod
    def get_provider(self)->str:
        pass



    @staticmethod
    def decode_lines(lines:Iterable[bytes])->Iterator[str]:
        for line in lines:
            yield line.decode("utf-8")

    @staticmethod
    def parse_stream(lines: Iterable[str]) -> Iterator[str]:
        for line in lines:
            if not line.startswith("data"):
                continue

            data = line.removeprefix("data:").strip()
            if not data:
                continue

            if data == "[DONE]":
                return

            data = json.loads(data)
            choices = data["choices"]
            if not choices:
                continue

            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                yield content
                
        raise RuntimeError("上游流式响应提前结束")
    
    def call_model(self, request: ChatRequest) -> ChatResponse:


        if request.stream:
            return ChatResponse(
                success=False,
                model=request.model,
                error="暂不支持流式响应"
            )

        
        url = f"{self.api_url.rstrip('/')}/v1/chat/completions"
        error = self.validate_config()
        if error is not None:
            return ChatResponse(
                success=False,
                model=request.model,
                error=error
            )
        headers = self.build_headers()
        payload = self.build_payload(request,stream_flag = False)

        # 第一阶段：发送 HTTP 请求
        try:
            response = requests.post(
                url,
                headers = headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()

        except requests.exceptions.Timeout:
            return ChatResponse(
                success=False,
                model=request.model,
                error="模型连接超时"
            )

        except requests.exceptions.ConnectionError:
            return ChatResponse(
                success=False,
                model=request.model,
                error="服务器连接失败"
            )

        except requests.exceptions.HTTPError:
            return ChatResponse(
                success=False,
                model=request.model,
                error="上游服务返回 HTTP 错误"
            )

        # 第二阶段：解析响应数据
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]

            if not isinstance(content, str):
                raise TypeError("模型回复必须是字符串")

            usage = data.get("usage")

            if usage is None:
                total_tokens = None
            elif isinstance(usage, dict):
                total_tokens = usage.get("total_tokens")
            else:
                raise TypeError("usage 必须是字典")

            return ChatResponse(
                success=True,
                model=request.model,
                content=content,
                total_tokens=total_tokens
            )

        except requests.exceptions.JSONDecodeError:
            return ChatResponse(
                success=False,
                model=request.model,
                error="上游响应不是合法 JSON"
            )

        except (KeyError, IndexError, TypeError, ValidationError):
            return ChatResponse(
                success=False,
                model=request.model,
                error="上游响应格式异常"
            )
    
    def stream_model(self, request: ChatRequest) -> Iterator[str]:
        url = f"{self.api_url.rstrip('/')}/v1/chat/completions"
        error = self.validate_config()
        if error is not None:
            raise RuntimeError(error)
        headers = self.build_headers()
        payload = self.build_payload(request,stream_flag = True)
        try:
            with requests.post(
                url,
                headers=headers,
                json = payload,
                timeout=self.timeout,
                stream = True
            ) as response:
                response.raise_for_status()
                lines = response.iter_lines()
                decoded_lines = self.decode_lines(lines)
                contents = self.parse_stream(decoded_lines)
                yield from contents
        except requests.exceptions.Timeout as e:
            raise RuntimeError("模型连接超时") from e

        except requests.exceptions.ConnectionError as e:
            raise RuntimeError("服务器连接失败") from e

        except requests.exceptions.HTTPError as e:
            raise RuntimeError("上游服务返回 HTTP 错误") from e

        except json.JSONDecodeError as e:
            raise RuntimeError("上游响应不是合法 JSON") from e
            
        except (KeyError,IndexError,TypeError,AttributeError) as e:
            raise RuntimeError("上游响应格式异常") from e

'''
ChatRequest 已有字段：model，message，temperature，stream
一个服务商可以同时提供多个模型
'''
from app.providers.base import BaseProvider
from app.schemas import ChatRequest,ChatResponse
from pydantic import ValidationError
import requests

class OpenAICompatibleProvider(BaseProvider):
    def __init__(
        self,
        api_url: str,
        api_key: str,
        timeout: int = 60
        ) -> None:

        super().__init__(api_url, timeout)
        self.api_key = api_key

    def get_provider(self) -> str:
        return "OpenAICompatible"

    def call_model(self,request:ChatRequest) -> ChatResponse:
        if request.stream:
            return ChatResponse(
                success=False,
                model=request.model,
                error="暂不支持流式响应"
            )

        url = f"{self.api_url.rstrip('/')}/v1/chat/completions"

        if not self.api_url.strip():
            return ChatResponse(
                success=False,
                model=request.model,
                error="未配置 API_URL"
            )


        if not self.api_key.strip():
            return ChatResponse(
                success = False,
                model = request.model,
                error = "未配置 API_KEY"
            )

        headers = {
            "Authorization":f"Bearer {self.api_key}",
            "Content-Type":"application/json"
        }
        payload = {
                    "model": request.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": request.message
                        }
                    ],
                    "temperature": request.temperature,
                    "stream": False
                }
        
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
        
        # except requests.exceptions.HTTPError:
        #     return ChatResponse(
        #         success=False,
        #         model=request.model,
        #         error="上游服务返回 HTTP 错误"
        #     )
        
        except requests.exceptions.HTTPError as e:
            print("请求地址：", url)
            print("HTTP 状态码：", response.status_code)
            print("上游响应：", response.text)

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
        
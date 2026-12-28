from app.config import settings
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.schemas import ChatRequest

if __name__ == "__main__" :

    request = ChatRequest(
        model="deepseek-flash",
        message = "你好！有什么可以帮助你吗？"
    )


    provider = OpenAICompatibleProvider(
        api_url = settings.remote_base_url,
        api_key = settings.remote_api_key,
        timeout = settings.remote_timeout
    )


    data = provider.call_model(request)
    print(data.model_dump_json(indent=4))


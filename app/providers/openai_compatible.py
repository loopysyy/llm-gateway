from app.providers.base import BaseProvider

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

    def build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":"application/json"
        }

    def validate_config(self) -> str | None:
        if not self.api_url.strip():
            return "未配置 API_URL"
        if not self.api_key.strip():
            return "未配置 API_KEY"
from app.providers.base import BaseProvider

class OllamaProvider(BaseProvider):

    def get_provider(self) -> str:
        return "Ollama"
    def build_headers(self) -> dict[str, str]:
        return {}


import os
from dotenv import load_dotenv

load_dotenv()


class Settings:

    def __init__(self) -> None:
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL","http://localhost:11434")
        self.ollama_timeout = int(os.getenv("OLLAMA_TIMEOUT","180"))
        self.remote_base_url = os.getenv("REMOTE_BASE_URL","")
        self.remote_api_key = os.getenv("REMOTE_API_KEY","")
        self.remote_timeout = int(os.getenv("REMOTE_TIMEOUT","180"))


settings = Settings()
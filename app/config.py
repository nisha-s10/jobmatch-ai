"""Settings loaded from environment variables / .env file."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Gemini exposes an OpenAI-compatible endpoint, so one client works for both.
PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-3.5-flash",
        "key_env": "GEMINI_API_KEY",
    },
    "openai": {
        "base_url": None,
        "default_model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
    },
}


@dataclass(frozen=True)
class Settings:
    provider: str = os.getenv("LLM_PROVIDER", "gemini")
    model: str | None = os.getenv("LLM_MODEL")
    max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "2"))
    timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    # How hard Gemini "thinks" before answering: low, medium or high (empty = model default).
    # Agent steps are simple choices, so low keeps them fast.
    thinking_level: str = os.getenv("LLM_THINKING_LEVEL", "low")

    # Step 2: embeddings + vector database
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://jobmatch:jobmatch@localhost:5432/jobmatch"
    )

    @property
    def provider_cfg(self) -> dict:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown LLM_PROVIDER '{self.provider}'. Use: {list(PROVIDERS)}")
        return PROVIDERS[self.provider]

    @property
    def model_name(self) -> str:
        return self.model or self.provider_cfg["default_model"]

    @property
    def api_key(self) -> str:
        key = os.getenv(self.provider_cfg["key_env"])
        if not key:
            raise RuntimeError(f"Set {self.provider_cfg['key_env']} in your .env file")
        return key


settings = Settings()

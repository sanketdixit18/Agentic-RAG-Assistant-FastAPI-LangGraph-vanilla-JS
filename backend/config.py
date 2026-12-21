"""Runtime configuration, read once from environment variables / .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    alpha_vantage_key: str = field(default_factory=lambda: os.getenv("ALPHA_VANTAGE_API_KEY", ""))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("APP_DATA_DIR", "data")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "15")))
    chats_per_minute: int = field(default_factory=lambda: int(os.getenv("CHATS_PER_MINUTE", "20")))
    # Demo mode runs a scripted model + hashing embeddings, so the whole app
    # works with no API key and no model downloads (useful for CI and demos).
    demo: bool = field(
        default_factory=lambda: os.getenv("DEMO_MODE", "").lower() in {"1", "true", "yes"}
        or not os.getenv("GROQ_API_KEY")
    )

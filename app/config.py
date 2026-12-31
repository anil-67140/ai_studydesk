from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: SecretStr = SecretStr("")
    chat_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768

    # Optional backup model
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"

    # Storage: local folder, or a Qdrant server if QDRANT_URL is set
    storage_path: str = "storage"
    qdrant_url: str = ""
    qdrant_api_key: SecretStr = SecretStr("")
    collection: str = "sciq"

    # Security
    app_api_key: SecretStr = SecretStr("")
    require_auth: bool = False
    rate_limit_per_minute: int = Field(default=20, ge=1)

    # Accounts, shared storage and agent controls (empty keeps local mode)
    database_url: str = ""
    redis_url: str = ""
    jwt_secret: SecretStr = SecretStr("")
    approve_plans: bool = False

    price_input_per_million: float = 0
    price_output_per_million: float = 0

    # Features
    rerank: bool = False
    cache_ttl_seconds: int = Field(default=600, ge=0)

    # Optional tracing
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"

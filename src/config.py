from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openrouter_api_key: str
    model_name: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    max_tokens: int = 2000
    max_retries: int = 3
    base_delay: float = 1.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

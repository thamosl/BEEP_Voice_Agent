"""Application configuration and spoken-output system prompt."""

from pydantic_settings import BaseSettings, SettingsConfigDict

SPOKEN_SYSTEM_PROMPT = (
    "You are a fast, helpful personal voice assistant. "
    "Respond in clear, natural spoken sentences suitable for text-to-speech. "
    "Keep replies concise, usually one to three short sentences, unless asked for more detail. "
    "Never use markdown formatting, bullet points, asterisks, code blocks, URLs, or emojis."
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    deepgram_api_key: str = ""
    groq_api_key: str = ""
    cartesia_api_key: str = ""

    deepgram_model: str = "nova-3"
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_model: str = "qwen/qwen3.8-27b"
    cartesia_model: str = "sonic-3"
    cartesia_voice_id: str = "47c38ca4-5f35-497b-b1a3-415245fb35e1"

    audio_in_sample_rate: int = 16000
    audio_out_sample_rate: int = 16000
    input_device_index: int | None = None
    output_device_index: int | None = None

    assistant_db_path: str = "data/assistant.db"
    session_ttl_hours: int = 168
    rate_limit_requests: int = 30
    rate_limit_window_secs: int = 60
    auth_rate_limit_requests: int = 10
    auth_rate_limit_window_secs: int = 60
    cache_ttl_secs: int = 300
    cache_max_items: int = 256
    default_user_email: str = ""

    trial_query_limit: int = 10
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    google_oauth_client_id: str = ""
    google_oauth_client_secret: str = ""

    public_base_url: str = ""
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    trust_proxy_headers: bool = True
    hide_dev_verification_code: bool = False
    enable_os_tools: bool = True

    def missing_voice_keys(self) -> list[str]:
        """Return names of missing API keys required for the core voice loop."""
        required = {
            "DEEPGRAM_API_KEY": self.deepgram_api_key,
            "GROQ_API_KEY": self.groq_api_key,
            "CARTESIA_API_KEY": self.cartesia_api_key,
        }
        return [
            name
            for name, value in required.items()
            if not value or value.startswith("your_")
        ]

    def validate_voice_keys(self) -> None:
        """Raise ValueError if required voice pipeline API keys are missing."""
        missing = self.missing_voice_keys()
        if missing:
            raise ValueError(
                "Missing required API keys in .env: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill in your keys."
            )

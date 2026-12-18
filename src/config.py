"""Load the workspace path, Jupyter connection settings, and execution limits."""

import logging
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, PositiveInt, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

import os
from dotenv import load_dotenv


DEFAULT_JUPYTER_URL = "http://127.0.0.1:8888"
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Settings(BaseSettings):
    """Validate settings from the environment and the project's .env file."""
    model_config = SettingsConfigDict(
        env_prefix="DSA_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    workspace_root: Path = Path("./workspaces")
    jupyter_url: str = Field(
        DEFAULT_JUPYTER_URL, validation_alias=AliasChoices("DSA_JUPYTER_URL", "JUPYTER_URL")
    )
    jupyter_token: SecretStr | None = Field(
        None, validation_alias=AliasChoices("DSA_JUPYTER_TOKEN", "JUPYTER_TOKEN")
    )
    kernel_name: str = "python3"
    http_timeout_seconds: PositiveSeconds = 15
    kernel_ready_timeout_seconds: PositiveSeconds = 30
    execution_timeout_seconds: PositiveSeconds = 60
    max_execution_timeout_seconds: PositiveSeconds = 600
    interrupt_grace_seconds: PositiveSeconds = 5
    max_output_bytes: Annotated[int, Field(ge=2)] = 4 * 1024**2
    max_ws_message_bytes: PositiveInt = 16 * 1024**2
    max_artifact_read_bytes: PositiveInt = 4 * 1024**2
    verification_timeout_seconds: PositiveSeconds = 600
    max_notebook_bytes: PositiveInt = 32 * 1024**2
    log_level: str = "INFO"

    load_dotenv(".env")
    API_KEY: str | None = os.getenv("GEMINI_API_KEY")
    llm_provider: Literal["gemini", "openrouter", "fpt"] = os.getenv("DSA_LLM_PROVIDER")
    openrouter_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("DSA_OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
    )
    openrouter_model: str = Field(
        "openrouter/free", validation_alias=AliasChoices("DSA_OPENROUTER_MODEL", "OPENROUTER_MODEL")
    )

    fpt_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("DSA_FPT_API_KEY", "FPT_API_KEY")
    )
    fpt_model: str = Field(
        "VN:DeepSeek-V4.1-Flash",
        validation_alias=AliasChoices("DSA_FPT_MODEL", "FPT_MODEL"),
    )
    fpt_max_tokens: PositiveInt = Field(
        8192, validation_alias=AliasChoices("DSA_FPT_MAX_TOKENS", "FPT_MAX_TOKENS")
    )
    fpt_temperature: float = Field(
        1.0, ge=0, le=2, allow_inf_nan=False,
        validation_alias=AliasChoices("DSA_FPT_TEMPERATURE", "FPT_TEMPERATURE"),
    )

    @field_validator("workspace_root")
    @classmethod
    def resolve_workspace_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("jupyter_url")
    @classmethod
    def validate_jupyter_url(cls, value: str) -> str:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError:
            raise ValueError("invalid Jupyter URL") from None
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or port == 0
            or any(char in value for char in "?#\\")
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise ValueError("Jupyter URL must use HTTP(S) without user info, query, or fragment")
        return value

    @field_validator("jupyter_token")
    @classmethod
    def validate_jupyter_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None:
            token = value.get_secret_value()
            if not token or any(not 33 <= ord(char) <= 126 for char in token):
                raise ValueError("Jupyter token must be non-empty and valid in an HTTP header")
        return value

    @field_validator("kernel_name")
    @classmethod
    def validate_kernel_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("kernel name must not be blank")
        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        level = value.upper()
        if not isinstance(logging.getLevelName(level), int):
            raise ValueError("invalid logging level")
        return level

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if self.max_execution_timeout_seconds < self.execution_timeout_seconds:
            raise ValueError("maximum execution timeout must be at least the default timeout")
        if self.max_ws_message_bytes < self.max_output_bytes:
            raise ValueError("maximum WebSocket frame size must be at least the output budget")
        return self


def load_settings() -> Settings:
    """Load validated settings for the application entry point."""
    return Settings()
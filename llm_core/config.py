"""
Configuration models for the LLM Core framework.

All configuration is defined using Pydantic models for validation.
API keys are loaded from environment variables for security.
"""

import os
from typing import Optional, Literal, Dict, Any

from pydantic import BaseModel, SecretStr, Field, model_validator
from dotenv import load_dotenv

# Load .env file from project root (if exists)
load_dotenv()


class RateLimitConfig(BaseModel):
    """
    Rate limit configuration for a specific model.

    All fields are optional — only set the ones your provider enforces.
    For example, Google Gemini 2.5 Pro might use:
        requests_per_minute=15, requests_per_day=1500
    """

    requests_per_second: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum requests allowed per second (rolling window).",
    )
    requests_per_minute: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum requests allowed per minute (rolling window).",
    )
    requests_per_day: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum requests allowed per day (rolling 24h window).",
    )


class ModelConfig(BaseModel):
    """
    Configuration for a specific LLM model.

    Defines which provider and model to use, along with generation parameters
    and rate limits. The context_window is YOUR chosen token budget — typically
    60-70% of the model's actual limit to avoid quality degradation.
    """

    provider: Literal["nvidia", "google"] = Field(
        description="LLM provider: 'nvidia' or 'google'."
    )
    model_name: str = Field(
        description="Model identifier, e.g. 'deepseek-ai/deepseek-v3.2' or 'gemini-2.5-pro'."
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature.",
    )
    max_tokens: int = Field(
        default=4096,
        ge=1,
        description="Maximum tokens in the generated response.",
    )
    top_p: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling parameter.",
    )
    context_window: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Your custom token budget for the context window. "
            "When set, messages are trimmed to fit within this limit "
            "(with a 10%% safety buffer for tokenizer differences). "
            "Leave None to disable trimming."
        ),
    )
    rate_limit: RateLimitConfig = Field(
        default_factory=RateLimitConfig,
        description="Rate limit configuration for this model.",
    )
    extra_params: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extra parameters passed to the LLM provider. "
            "For example: {'chat_template_kwargs': {'thinking': True}} for NVIDIA DeepSeek."
        ),
    )


class LLMConfig(BaseModel):
    """
    Global configuration for the LLM Core framework.

    API keys are read from environment variables (NVIDIA_API_KEY, GOOGLE_API_KEY).
    You can also pass them directly as SecretStr values.
    """

    nvidia_api_key: Optional[SecretStr] = Field(
        default=None,
        description="NVIDIA API key. Loaded from NVIDIA_API_KEY env var if not provided.",
    )
    google_api_key: Optional[SecretStr] = Field(
        default=None,
        description="Google API key. Loaded from GOOGLE_API_KEY env var if not provided.",
    )
    db_path: str = Field(
        default="data/llm_core.db",
        description="Path to the SQLite database file for rate limiting and logging.",
    )
    retry_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of retry attempts for LLM calls on transient errors.",
    )
    retry_base_delay: float = Field(
        default=1.0,
        gt=0,
        description="Base delay in seconds for exponential backoff between retries.",
    )
    safety_buffer_pct: float = Field(
        default=0.10,
        ge=0.0,
        le=0.5,
        description=(
            "Safety buffer percentage subtracted from context_window to account for "
            "tokenizer differences between tiktoken and the actual provider tokenizer. "
            "Default 10%% means a 10,000 token window becomes 9,000 effective."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def load_api_keys_from_env(cls, data: Any) -> Any:
        """Load API keys from environment variables if not explicitly provided."""
        if isinstance(data, dict):
            if not data.get("nvidia_api_key"):
                env_key = os.getenv("NVIDIA_API_KEY")
                if env_key:
                    data["nvidia_api_key"] = env_key

            if not data.get("google_api_key"):
                env_key = os.getenv("GOOGLE_API_KEY")
                if env_key:
                    data["google_api_key"] = env_key
        return data

    def get_api_key(self, provider: str) -> str:
        """
        Retrieve the plaintext API key for a given provider.

        Args:
            provider: 'nvidia' or 'google'

        Returns:
            The API key string.

        Raises:
            ValueError: If the API key for the provider is not configured.
        """
        if provider == "nvidia":
            if not self.nvidia_api_key:
                raise ValueError(
                    "NVIDIA API key is not configured. "
                    "Set the NVIDIA_API_KEY environment variable or pass nvidia_api_key."
                )
            return self.nvidia_api_key.get_secret_value()
        elif provider == "google":
            if not self.google_api_key:
                raise ValueError(
                    "Google API key is not configured. "
                    "Set the GOOGLE_API_KEY environment variable or pass google_api_key."
                )
            return self.google_api_key.get_secret_value()
        else:
            raise ValueError(f"Unknown provider: {provider}")

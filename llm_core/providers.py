"""
LLM provider wrappers for NVIDIA and Google AI Studio.

Thin wrappers around LangChain chat model classes that handle:
  - Provider-specific instantiation and parameter mapping
  - Structured output support (Pydantic schemas)
  - Tool binding support
  - Thinking/reasoning content extraction from model responses
"""

import logging
from typing import Optional, List, Any, Type, Union

from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel as PydanticBaseModel

from llm_core.config import ModelConfig

logger = logging.getLogger(__name__)


def create_provider(
    model_config: ModelConfig,
    api_key: str,
) -> "LLMProvider":
    """
    Factory function to create the appropriate LLM provider.

    Args:
        model_config: Configuration for the model (provider, name, params).
        api_key: The API key for the provider.

    Returns:
        An LLMProvider instance wrapping the LangChain chat model.

    Raises:
        ValueError: If the provider is not supported.
    """
    if model_config.provider == "nvidia":
        return NVIDIAProvider(model_config, api_key)
    elif model_config.provider == "google":
        return GoogleProvider(model_config, api_key)
    else:
        raise ValueError(f"Unsupported provider: {model_config.provider}")


class LLMProvider:
    """
    Base class for LLM provider wrappers.

    Provides a unified interface for invoking LLMs with support for
    structured output and tool calling. Subclasses must implement
    _create_model() to instantiate the provider-specific LangChain model.
    """

    def __init__(self, model_config: ModelConfig, api_key: str):
        """
        Args:
            model_config: Configuration for the model.
            api_key: The API key for the provider.
        """
        self._model_config = model_config
        self._api_key = api_key
        self._model: BaseChatModel = self._create_model()

    def _create_model(self) -> BaseChatModel:
        """Create the underlying LangChain chat model. Must be overridden."""
        raise NotImplementedError

    @property
    def model(self) -> BaseChatModel:
        """The underlying LangChain chat model instance."""
        return self._model

    @property
    def provider_name(self) -> str:
        """The provider name string."""
        return self._model_config.provider

    @property
    def model_name(self) -> str:
        """The model name/identifier."""
        return self._model_config.model_name

    def get_model_for_structured_output(
        self, schema: Type[PydanticBaseModel]
    ) -> BaseChatModel:
        """
        Return a model configured for structured output using a Pydantic schema.

        Args:
            schema: A Pydantic BaseModel class defining the expected output structure.

        Returns:
            A LangChain model configured to produce structured output.
        """
        return self._model.with_structured_output(schema)

    def get_model_with_tools(
        self, tools: List[Union[BaseTool, Type[PydanticBaseModel], dict]]
    ) -> BaseChatModel:
        """
        Return a model with tools bound to it.

        Args:
            tools: A list of tools. Each can be a LangChain BaseTool,
                   a Pydantic model (for schema-based tools), or a dict.

        Returns:
            A LangChain model with the tools bound.
        """
        return self._model.bind_tools(tools)

    async def ainvoke(
        self, messages: List[BaseMessage]
    ) -> AIMessage:
        """
        Asynchronously invoke the model with messages.

        Args:
            messages: List of LangChain messages.

        Returns:
            The AI response message.
        """
        response = await self._model.ainvoke(messages)
        return response  # type: ignore[return-value]

    async def ainvoke_structured(
        self,
        messages: List[BaseMessage],
        schema: Type[PydanticBaseModel],
    ) -> Any:
        """
        Asynchronously invoke the model with structured output.

        Args:
            messages: List of LangChain messages.
            schema: Pydantic model defining the output structure.

        Returns:
            A parsed instance of the schema.
        """
        structured_model = self.get_model_for_structured_output(schema)
        response = await structured_model.ainvoke(messages)
        return response

    async def ainvoke_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Union[BaseTool, Type[PydanticBaseModel], dict]],
    ) -> AIMessage:
        """
        Asynchronously invoke the model with tools bound.

        Args:
            messages: List of LangChain messages.
            tools: Tools to bind to the model.

        Returns:
            The AI response message (may contain tool calls).
        """
        tools_model = self.get_model_with_tools(tools)
        response = await tools_model.ainvoke(messages)
        return response  # type: ignore[return-value]

    @staticmethod
    def extract_thinking_content(response: AIMessage) -> Optional[str]:
        """
        Extract thinking/reasoning content from an AI response.

        Different providers store reasoning content in different places.
        This method checks common locations.

        Args:
            response: The AIMessage from the model.

        Returns:
            The thinking/reasoning text, or None if not present.
        """
        # Check additional_kwargs (used by NVIDIA DeepSeek models)
        additional = getattr(response, "additional_kwargs", {})
        if additional:
            # NVIDIA models store it as "reasoning_content"
            if "reasoning_content" in additional:
                return additional["reasoning_content"]

        return None


class NVIDIAProvider(LLMProvider):
    """
    Provider wrapper for NVIDIA AI endpoints.

    Uses ChatNVIDIA from langchain_nvidia_ai_endpoints.
    Supports DeepSeek models with thinking/reasoning content.
    """

    def _create_model(self) -> BaseChatModel:
        """Create a ChatNVIDIA instance with the configured parameters."""
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        kwargs = {
            "model": self._model_config.model_name,
            "api_key": self._api_key,
            "temperature": self._model_config.temperature,
            "top_p": self._model_config.top_p,
            "max_tokens": self._model_config.max_tokens,
        }

        # Merge in any extra parameters (e.g., chat_template_kwargs for thinking)
        if self._model_config.extra_params:
            # Some extra params go into extra_body for NVIDIA
            extra_body = {}
            for key, value in self._model_config.extra_params.items():
                if key in ("chat_template_kwargs",):
                    extra_body[key] = value
                else:
                    kwargs[key] = value
            if extra_body:
                kwargs["extra_body"] = extra_body

        logger.info(
            "Creating NVIDIA provider: model=%s",
            self._model_config.model_name,
        )
        return ChatNVIDIA(**kwargs)


class GoogleProvider(LLMProvider):
    """
    Provider wrapper for Google AI Studio (Gemini models).

    Uses ChatGoogleGenerativeAI from langchain_google_genai.
    """

    def _create_model(self) -> BaseChatModel:
        """Create a ChatGoogleGenerativeAI instance with the configured parameters."""
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": self._model_config.model_name,
            "google_api_key": self._api_key,
            "temperature": self._model_config.temperature,
            "top_p": self._model_config.top_p,
            "max_output_tokens": self._model_config.max_tokens,
        }

        # Merge in any extra parameters
        for key, value in self._model_config.extra_params.items():
            kwargs[key] = value

        logger.info(
            "Creating Google provider: model=%s",
            self._model_config.model_name,
        )
        return ChatGoogleGenerativeAI(**kwargs)

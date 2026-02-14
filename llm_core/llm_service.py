"""
Main LLM service — the unified, high-level API for interacting with LLMs.

Orchestrates all framework components:
  1. Context window trimming (before sending)
  2. Rate limiting (acquire slot, record usage)
  3. Retry with exponential backoff (on transient errors)
  4. Full request/response logging (to SQLite)
  5. Optional chat history management

This is the primary class that agents/nodes should import and use.
"""

import time
import asyncio
import logging
from typing import Optional, List, Any, Type, Union, Dict

from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel as PydanticBaseModel

from llm_core.config import LLMConfig, ModelConfig
from llm_core.db import DatabaseManager
from llm_core.rate_limiter import RateLimiter, DailyRateLimitExhaustedError
from llm_core.context_manager import ContextManager, ContextWindowExceededError
from llm_core.providers import create_provider, LLMProvider

logger = logging.getLogger(__name__)


class LLMService:
    """
    High-level async LLM service with rate limiting, trimming, retry, and logging.

    Usage:
        config = LLMConfig()
        model = ModelConfig(provider="nvidia", model_name="deepseek-ai/deepseek-v3.2")
        service = LLMService(config, model, agent_name="researcher", node_name="analyze")
        await service.initialize()

        response = await service.ainvoke([HumanMessage(content="Hello!")])
        # or with chat history:
        service.enable_chat_history(system_message=SystemMessage(content="You are a helper."))
        response = await service.chat("What is AI?")

        await service.close()
    """

    def __init__(
        self,
        config: LLMConfig,
        model_config: ModelConfig,
        agent_name: str,
        node_name: str,
    ):
        """
        Args:
            config: Global LLM framework configuration.
            model_config: Configuration for the specific model to use.
            agent_name: Name of the agent using this service (for logging).
            node_name: Name of the LangGraph node (for logging).
        """
        self._config = config
        self._model_config = model_config
        self._agent_name = agent_name
        self._node_name = node_name

        # Components (initialized in initialize())
        self._db: Optional[DatabaseManager] = None
        self._rate_limiter: Optional[RateLimiter] = None
        self._context_manager: Optional[ContextManager] = None
        self._provider: Optional[LLMProvider] = None

        # Chat history state
        self._use_chat_history = False
        self._chat_history: List[BaseMessage] = []
        self._system_message: Optional[SystemMessage] = None

        # Track initialization
        self._initialized = False

    async def initialize(self) -> None:
        """
        Initialize all framework components.

        Must be called before any LLM operations. Sets up the database,
        rate limiter, context manager, and provider.
        """
        if self._initialized:
            return

        # Initialize database
        self._db = DatabaseManager(self._config.db_path)
        await self._db.initialize()

        # Initialize rate limiter
        self._rate_limiter = RateLimiter(self._db)

        # Initialize context manager
        self._context_manager = ContextManager(
            context_window=self._model_config.context_window,
            safety_buffer_pct=self._config.safety_buffer_pct,
        )

        # Create the LLM provider
        api_key = self._config.get_api_key(self._model_config.provider)
        self._provider = create_provider(self._model_config, api_key)

        self._initialized = True
        logger.info(
            "LLMService initialized: agent=%s, node=%s, provider=%s, model=%s",
            self._agent_name,
            self._node_name,
            self._model_config.provider,
            self._model_config.model_name,
        )

    async def close(self) -> None:
        """Close the database connection and clean up resources."""
        if self._db:
            await self._db.close()
            self._db = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Raise if the service hasn't been initialized."""
        if not self._initialized:
            raise RuntimeError(
                "LLMService not initialized. Call await service.initialize() first."
            )

    # -------------------------------------------------------------------------
    # Chat History Management
    # -------------------------------------------------------------------------

    def enable_chat_history(
        self,
        system_message: Optional[SystemMessage] = None,
    ) -> None:
        """
        Enable chat history tracking.

        When enabled, messages accumulate across calls to chat() and are
        automatically included in subsequent requests (subject to trimming).

        Args:
            system_message: Optional system message to prepend to every request.
        """
        self._use_chat_history = True
        self._system_message = system_message
        self._chat_history = []
        if system_message:
            self._chat_history.append(system_message)

    def disable_chat_history(self) -> None:
        """Disable chat history tracking and clear the history."""
        self._use_chat_history = False
        self._chat_history = []
        self._system_message = None

    def clear_chat_history(self) -> None:
        """Clear chat history while keeping history mode enabled."""
        self._chat_history = []
        if self._system_message:
            self._chat_history.append(self._system_message)

    def get_chat_history(self) -> List[BaseMessage]:
        """Return a copy of the current chat history."""
        return list(self._chat_history)

    # -------------------------------------------------------------------------
    # High-Level Chat API (with history)
    # -------------------------------------------------------------------------

    async def chat(self, user_message: str) -> str:
        """
        Send a chat message with automatic history management.

        Appends the user message to history, sends the full (trimmed) history
        to the LLM, appends the response to history, and returns the text.

        Args:
            user_message: The user's message text.

        Returns:
            The model's response text.

        Raises:
            RuntimeError: If chat history is not enabled.
        """
        if not self._use_chat_history:
            raise RuntimeError(
                "Chat history is not enabled. Call service.enable_chat_history() first, "
                "or use service.ainvoke() for stateless calls."
            )

        self._chat_history.append(HumanMessage(content=user_message))
        response = await self.ainvoke(self._chat_history)
        self._chat_history.append(response)
        return response.content if isinstance(response.content, str) else str(response.content)

    # -------------------------------------------------------------------------
    # Core Invocation Methods
    # -------------------------------------------------------------------------

    async def ainvoke(
        self, messages: List[BaseMessage]
    ) -> AIMessage:
        """
        Invoke the LLM with full pipeline: trim → rate limit → retry → log.

        Args:
            messages: List of messages to send to the LLM.

        Returns:
            The AI response message.

        Raises:
            DailyRateLimitExhaustedError: If daily rate limit is reached.
            ContextWindowExceededError: If messages can't fit in context window.
            Exception: If all retry attempts fail.
        """
        self._ensure_initialized()
        return await self._invoke_with_pipeline(
            messages,
            invoke_fn=self._provider.ainvoke,  # type: ignore[union-attr]
        )

    async def ainvoke_structured(
        self,
        messages: List[BaseMessage],
        schema: Type[PydanticBaseModel],
    ) -> Any:
        """
        Invoke the LLM with structured output (Pydantic schema).

        Args:
            messages: List of messages to send.
            schema: Pydantic model defining the expected output.

        Returns:
            A parsed instance of the schema.
        """
        self._ensure_initialized()

        async def structured_invoke(msgs: List[BaseMessage]) -> Any:
            return await self._provider.ainvoke_structured(msgs, schema)  # type: ignore[union-attr]

        return await self._invoke_with_pipeline(
            messages,
            invoke_fn=structured_invoke,
            is_structured=True,
        )

    async def ainvoke_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Union[BaseTool, Type[PydanticBaseModel], dict]],
    ) -> AIMessage:
        """
        Invoke the LLM with tools bound.

        Args:
            messages: List of messages to send.
            tools: Tools to make available to the model.

        Returns:
            The AI response message (may contain tool_calls).
        """
        self._ensure_initialized()

        async def tools_invoke(msgs: List[BaseMessage]) -> AIMessage:
            return await self._provider.ainvoke_with_tools(msgs, tools)  # type: ignore[union-attr]

        return await self._invoke_with_pipeline(
            messages,
            invoke_fn=tools_invoke,
        )

    # -------------------------------------------------------------------------
    # Internal Pipeline
    # -------------------------------------------------------------------------

    async def _invoke_with_pipeline(
        self,
        messages: List[BaseMessage],
        invoke_fn: Any,
        is_structured: bool = False,
    ) -> Any:
        """
        Execute the full invocation pipeline:
          1. Trim messages (context window)
          2. Acquire rate limit slot
          3. Call LLM with exponential backoff retry
          4. Record rate limit event
          5. Log request/response to database

        Args:
            messages: Messages to send.
            invoke_fn: The async function to call the LLM.
            is_structured: If True, response may be a Pydantic model.

        Returns:
            The LLM response.
        """
        provider = self._model_config.provider
        model_name = self._model_config.model_name

        # Step 1: Trim messages to fit context window
        trimmed_messages = self._context_manager.trim_messages(messages)  # type: ignore[union-attr]

        # Step 2: Acquire rate limit slot (waits for RPS/RPM, errors on RPD)
        await self._rate_limiter.acquire(  # type: ignore[union-attr]
            provider, model_name, self._model_config.rate_limit
        )

        # Step 3: Call LLM with exponential backoff retry
        start_time = time.time()
        last_error: Optional[Exception] = None
        response = None

        for attempt in range(1, self._config.retry_attempts + 1):
            try:
                response = await invoke_fn(trimmed_messages)
                last_error = None
                break
            except DailyRateLimitExhaustedError:
                # Don't retry rate limit exhaustion
                raise
            except ContextWindowExceededError:
                # Don't retry context window errors
                raise
            except Exception as e:
                last_error = e
                if attempt < self._config.retry_attempts:
                    delay = self._config.retry_base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt,
                        self._config.retry_attempts,
                        str(e),
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "LLM call failed after %d attempts: %s",
                        self._config.retry_attempts,
                        str(e),
                    )

        duration = time.time() - start_time

        # Step 4: Record rate limit event (only on success)
        if last_error is None:
            await self._rate_limiter.record(provider, model_name)  # type: ignore[union-attr]

        # Step 5: Log request/response to database
        await self._log_request(
            trimmed_messages,
            response,
            last_error,
            start_time,
            duration,
            is_structured,
        )

        # Raise the last error if all retries failed
        if last_error is not None:
            raise last_error

        return response

    async def _log_request(
        self,
        messages: List[BaseMessage],
        response: Any,
        error: Optional[Exception],
        timestamp: float,
        duration: float,
        is_structured: bool,
    ) -> None:
        """
        Log the request and response to the database.

        Handles both successful and failed requests. Extracts thinking
        content from AIMessage responses and stores it separately.
        """
        # Serialize input messages
        input_data = []
        for msg in messages:
            msg_dict: Dict[str, Any] = {
                "role": msg.type,
                "content": msg.content if isinstance(msg.content, str) else str(msg.content),
            }
            input_data.append(msg_dict)

        # Extract output and thinking content
        output_content: Optional[str] = None
        thinking_content: Optional[str] = None
        error_str: Optional[str] = None

        if error is not None:
            error_str = f"{type(error).__name__}: {str(error)}"
        elif response is not None:
            if isinstance(response, AIMessage):
                output_content = (
                    response.content
                    if isinstance(response.content, str)
                    else str(response.content)
                )
                thinking_content = LLMProvider.extract_thinking_content(response)
            elif is_structured:
                # Structured output (Pydantic model)
                if hasattr(response, "model_dump"):
                    import json
                    output_content = json.dumps(
                        response.model_dump(), ensure_ascii=False, default=str
                    )
                else:
                    output_content = str(response)

        try:
            await self._db.log_request(  # type: ignore[union-attr]
                agent_name=self._agent_name,
                node_name=self._node_name,
                provider=self._model_config.provider,
                model_name=self._model_config.model_name,
                input_messages=input_data,
                output_content=output_content,
                thinking_content=thinking_content,
                error=error_str,
                timestamp=timestamp,
                duration_seconds=duration,
            )
        except Exception as log_error:
            # Logging failures should not break the main flow
            logger.error(
                "Failed to log request to database: %s", str(log_error)
            )

    # -------------------------------------------------------------------------
    # Utility Methods
    # -------------------------------------------------------------------------

    @property
    def provider(self) -> LLMProvider:
        """Access the underlying LLM provider (for advanced usage)."""
        self._ensure_initialized()
        return self._provider  # type: ignore[return-value]

    @property
    def context_manager(self) -> ContextManager:
        """Access the context manager (for manual token counting, etc.)."""
        self._ensure_initialized()
        return self._context_manager  # type: ignore[return-value]

    def update_node_name(self, node_name: str) -> None:
        """
        Update the current node name for logging purposes.

        Useful when reusing the same LLMService across multiple LangGraph
        nodes within the same agent.

        Args:
            node_name: The new node name.
        """
        self._node_name = node_name

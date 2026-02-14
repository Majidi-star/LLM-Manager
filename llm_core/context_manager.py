"""
Context window manager for LLM message trimming.

Handles token counting (via tiktoken) and message trimming to ensure
requests never exceed the user-defined context window. A configurable
safety buffer (default 10%) accounts for tokenizer differences between
tiktoken and the actual provider tokenizer.

Rules:
  - System message is ALWAYS preserved.
  - The most recent messages are kept, older ones are dropped.
  - If system message + the latest message alone exceeds the limit,
    a ContextWindowExceededError is raised.
"""

import logging
from typing import List, Optional

import tiktoken
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

logger = logging.getLogger(__name__)


class ContextWindowExceededError(Exception):
    """
    Raised when even the minimum required messages (system + latest)
    exceed the effective context window size.
    """

    def __init__(
        self,
        token_count: int,
        effective_limit: int,
        context_window: int,
    ):
        self.token_count = token_count
        self.effective_limit = effective_limit
        self.context_window = context_window
        super().__init__(
            f"Minimum required messages ({token_count} tokens) exceed the "
            f"effective context window ({effective_limit} tokens, which is "
            f"the configured {context_window} tokens minus safety buffer). "
            f"Reduce your system message or context_window setting."
        )


class ContextManager:
    """
    Manages token counting and message trimming for LLM context windows.

    Uses tiktoken with the cl100k_base encoding as a general-purpose
    tokenizer. A safety buffer (default 10%) is subtracted from the
    user-defined context window to compensate for tokenizer differences.

    Usage:
        ctx = ContextManager(context_window=10000, safety_buffer_pct=0.10)
        trimmed = ctx.trim_messages(messages)
    """

    def __init__(
        self,
        context_window: Optional[int] = None,
        safety_buffer_pct: float = 0.10,
    ):
        """
        Args:
            context_window: The user-defined token budget. If None,
                           trimming is disabled and messages pass through unchanged.
            safety_buffer_pct: Fraction of context_window to reserve as safety
                              buffer (0.10 = 10%). Applied as:
                              effective_limit = context_window * (1 - buffer_pct)
        """
        self._context_window = context_window
        self._safety_buffer_pct = safety_buffer_pct

        # Calculate effective token limit (after safety buffer)
        if context_window is not None:
            self._effective_limit = int(
                context_window * (1.0 - safety_buffer_pct)
            )
        else:
            self._effective_limit = None

        # Initialize tiktoken encoder (cl100k_base works well as a general
        # purpose tokenizer for estimating token counts across providers)
        self._encoder = tiktoken.get_encoding("cl100k_base")

    @property
    def effective_limit(self) -> Optional[int]:
        """The effective token limit after applying the safety buffer."""
        return self._effective_limit

    @property
    def context_window(self) -> Optional[int]:
        """The raw user-configured context window."""
        return self._context_window

    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in a text string.

        Args:
            text: The text to tokenize and count.

        Returns:
            Number of tokens.
        """
        return len(self._encoder.encode(text))

    def count_message_tokens(self, message: BaseMessage) -> int:
        """
        Count tokens in a single LangChain message.

        Accounts for the role overhead (approximately 4 tokens per message
        for role markers and formatting, following OpenAI's convention).

        Args:
            message: A LangChain message object.

        Returns:
            Estimated token count for the message.
        """
        # ~4 tokens overhead per message (role, formatting, etc.)
        overhead = 4
        content = message.content if isinstance(message.content, str) else ""
        return self.count_tokens(content) + overhead

    def count_messages_tokens(self, messages: List[BaseMessage]) -> int:
        """
        Count total tokens across a list of messages.

        Args:
            messages: List of LangChain messages.

        Returns:
            Total estimated token count.
        """
        # +2 tokens for the reply priming
        return sum(self.count_message_tokens(m) for m in messages) + 2

    def trim_messages(
        self, messages: List[BaseMessage]
    ) -> List[BaseMessage]:
        """
        Trim messages to fit within the effective context window.

        Preserves the system message (if present) and keeps the most recent
        non-system messages. If trimming is disabled (no context_window set),
        returns messages unchanged.

        Args:
            messages: The full list of messages to potentially trim.

        Returns:
            A trimmed list of messages that fits within the token budget.

        Raises:
            ContextWindowExceededError: If even the system message plus the
                latest message exceeds the effective limit.
        """
        if self._effective_limit is None:
            # Trimming disabled
            return messages

        if not messages:
            return messages

        # Separate system message from the rest
        system_message: Optional[BaseMessage] = None
        non_system_messages: List[BaseMessage] = []

        for msg in messages:
            if isinstance(msg, SystemMessage) and system_message is None:
                system_message = msg
            else:
                non_system_messages.append(msg)

        # Calculate token cost of system message
        system_tokens = 0
        if system_message is not None:
            system_tokens = self.count_message_tokens(system_message)

        # Available tokens for non-system messages (+2 for reply priming)
        available_tokens = self._effective_limit - system_tokens - 2

        if available_tokens <= 0:
            raise ContextWindowExceededError(
                token_count=system_tokens + 2,
                effective_limit=self._effective_limit,
                context_window=self._context_window,  # type: ignore[arg-type]
            )

        # Check if even the latest message alone exceeds the budget
        if non_system_messages:
            last_msg_tokens = self.count_message_tokens(
                non_system_messages[-1]
            )
            if last_msg_tokens > available_tokens:
                total_min = system_tokens + last_msg_tokens + 2
                raise ContextWindowExceededError(
                    token_count=total_min,
                    effective_limit=self._effective_limit,
                    context_window=self._context_window,  # type: ignore[arg-type]
                )

        # Greedily include messages from newest to oldest
        kept_messages: List[BaseMessage] = []
        used_tokens = 0

        for msg in reversed(non_system_messages):
            msg_tokens = self.count_message_tokens(msg)
            if used_tokens + msg_tokens > available_tokens:
                break
            kept_messages.insert(0, msg)
            used_tokens += msg_tokens

        # Re-assemble: system message first, then kept messages
        result: List[BaseMessage] = []
        if system_message is not None:
            result.append(system_message)
        result.extend(kept_messages)

        total_tokens = system_tokens + used_tokens + 2
        if len(result) < len(messages):
            logger.info(
                "Trimmed messages from %d to %d (tokens: %d/%d effective limit).",
                len(messages),
                len(result),
                total_tokens,
                self._effective_limit,
            )

        return result

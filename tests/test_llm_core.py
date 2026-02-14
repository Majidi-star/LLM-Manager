"""
Unit tests for the LLM Core framework.

Tests cover configuration, database, rate limiter, and context manager.
Provider and service tests use mocks to avoid real API calls.
"""

import os
import time
import json
import asyncio
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_path():
    """Provide a temporary database file path that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield os.path.join(tmpdir, "test_llm.db")


@pytest_asyncio.fixture
async def db_manager(temp_db_path):
    """Provide an initialized DatabaseManager with a temp database."""
    from llm_core.db import DatabaseManager

    db = DatabaseManager(temp_db_path)
    await db.initialize()
    yield db
    await db.close()


# ===========================================================================
# Config Tests
# ===========================================================================


class TestConfig:
    """Tests for configuration models."""

    def test_rate_limit_config_defaults(self):
        from llm_core.config import RateLimitConfig

        config = RateLimitConfig()
        assert config.requests_per_second is None
        assert config.requests_per_minute is None
        assert config.requests_per_day is None

    def test_rate_limit_config_custom(self):
        from llm_core.config import RateLimitConfig

        config = RateLimitConfig(
            requests_per_second=5,
            requests_per_minute=60,
            requests_per_day=1000,
        )
        assert config.requests_per_second == 5
        assert config.requests_per_minute == 60
        assert config.requests_per_day == 1000

    def test_model_config_defaults(self):
        from llm_core.config import ModelConfig

        config = ModelConfig(
            provider="nvidia",
            model_name="test-model",
        )
        assert config.temperature == 0.7
        assert config.max_tokens == 4096
        assert config.top_p == 0.95
        assert config.context_window is None
        assert config.extra_params == {}

    def test_model_config_custom(self):
        from llm_core.config import ModelConfig, RateLimitConfig

        config = ModelConfig(
            provider="google",
            model_name="gemini-2.5-pro",
            temperature=0.3,
            max_tokens=2048,
            context_window=10000,
            rate_limit=RateLimitConfig(requests_per_minute=15),
            extra_params={"some_param": True},
        )
        assert config.provider == "google"
        assert config.context_window == 10000
        assert config.rate_limit.requests_per_minute == 15

    def test_model_config_invalid_provider(self):
        from llm_core.config import ModelConfig

        with pytest.raises(Exception):
            ModelConfig(provider="invalid", model_name="test")

    def test_llm_config_env_loading(self):
        from llm_core.config import LLMConfig

        with patch.dict(os.environ, {
            "NVIDIA_API_KEY": "test-nvidia-key",
            "GOOGLE_API_KEY": "test-google-key",
        }):
            config = LLMConfig()
            assert config.get_api_key("nvidia") == "test-nvidia-key"
            assert config.get_api_key("google") == "test-google-key"

    def test_llm_config_direct_keys(self):
        from llm_core.config import LLMConfig

        config = LLMConfig(
            nvidia_api_key="direct-nvidia",
            google_api_key="direct-google",
        )
        assert config.get_api_key("nvidia") == "direct-nvidia"
        assert config.get_api_key("google") == "direct-google"

    def test_llm_config_missing_key_raises(self):
        from llm_core.config import LLMConfig

        with patch.dict(os.environ, {}, clear=True):
            # Clear all env vars that might be set
            env = os.environ.copy()
            env.pop("NVIDIA_API_KEY", None)
            env.pop("GOOGLE_API_KEY", None)
            with patch.dict(os.environ, env, clear=True):
                config = LLMConfig()
                with pytest.raises(ValueError, match="NVIDIA API key"):
                    config.get_api_key("nvidia")

    def test_llm_config_unknown_provider_raises(self):
        from llm_core.config import LLMConfig

        config = LLMConfig(nvidia_api_key="test")
        with pytest.raises(ValueError, match="Unknown provider"):
            config.get_api_key("openai")

    def test_llm_config_defaults(self):
        from llm_core.config import LLMConfig

        config = LLMConfig(nvidia_api_key="test")
        assert config.retry_attempts == 3
        assert config.retry_base_delay == 1.0
        assert config.safety_buffer_pct == 0.10
        assert config.db_path == "data/llm_core.db"

    def test_secret_str_not_exposed(self):
        from llm_core.config import LLMConfig

        config = LLMConfig(nvidia_api_key="super-secret-key")
        # SecretStr should not expose the key in string representation
        config_str = str(config.nvidia_api_key)
        assert "super-secret-key" not in config_str


# ===========================================================================
# Database Tests
# ===========================================================================


class TestDatabase:
    """Tests for the database layer."""

    @pytest.mark.asyncio
    async def test_initialization_creates_tables(self, db_manager):
        """Verify that initialization creates the required tables."""
        cursor = await db_manager.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        tables = {row[0] for row in await cursor.fetchall()}
        assert "rate_limit_events" in tables
        assert "request_log" in tables

    @pytest.mark.asyncio
    async def test_record_and_count_rate_limit_events(self, db_manager):
        """Test recording events and counting them in a window."""
        await db_manager.record_rate_limit_event("nvidia", "test-model")
        await db_manager.record_rate_limit_event("nvidia", "test-model")
        await db_manager.record_rate_limit_event("google", "other-model")

        count = await db_manager.count_events_in_window(
            "nvidia", "test-model", 60.0
        )
        assert count == 2

        count_google = await db_manager.count_events_in_window(
            "google", "other-model", 60.0
        )
        assert count_google == 1

    @pytest.mark.asyncio
    async def test_count_events_respects_window(self, db_manager):
        """Events outside the window should not be counted."""
        # Insert an old event by directly writing to DB
        old_time = time.time() - 120  # 2 minutes ago
        await db_manager.conn.execute(
            "INSERT INTO rate_limit_events (provider, model_name, timestamp) "
            "VALUES (?, ?, ?)",
            ("nvidia", "test-model", old_time),
        )
        await db_manager.conn.commit()

        # Insert a recent event
        await db_manager.record_rate_limit_event("nvidia", "test-model")

        # Only the recent event should be in a 60-second window
        count = await db_manager.count_events_in_window(
            "nvidia", "test-model", 60.0
        )
        assert count == 1

    @pytest.mark.asyncio
    async def test_get_oldest_event_in_window(self, db_manager):
        """Test finding the oldest event in a window."""
        await db_manager.record_rate_limit_event("nvidia", "test-model")
        await asyncio.sleep(0.05)
        await db_manager.record_rate_limit_event("nvidia", "test-model")

        oldest = await db_manager.get_oldest_event_in_window(
            "nvidia", "test-model", 60.0
        )
        assert oldest is not None
        assert oldest <= time.time()

    @pytest.mark.asyncio
    async def test_cleanup_old_events(self, db_manager):
        """Test that cleanup removes old events."""
        # Insert an old event
        old_time = time.time() - 100000  # Very old
        await db_manager.conn.execute(
            "INSERT INTO rate_limit_events (provider, model_name, timestamp) "
            "VALUES (?, ?, ?)",
            ("nvidia", "test-model", old_time),
        )
        await db_manager.conn.commit()

        # Insert a recent event
        await db_manager.record_rate_limit_event("nvidia", "test-model")

        deleted = await db_manager.cleanup_old_events(older_than_seconds=86400)
        assert deleted >= 1

        # Recent event should still be there
        count = await db_manager.count_events_in_window(
            "nvidia", "test-model", 60.0
        )
        assert count == 1

    @pytest.mark.asyncio
    async def test_log_request_success(self, db_manager):
        """Test logging a successful request."""
        await db_manager.log_request(
            agent_name="test_agent",
            node_name="test_node",
            provider="nvidia",
            model_name="test-model",
            input_messages=[{"role": "user", "content": "hello"}],
            output_content="Hi there!",
            thinking_content="Let me think...",
            error=None,
            timestamp=time.time(),
            duration_seconds=1.5,
        )

        logs = await db_manager.get_request_logs(agent_name="test_agent")
        assert len(logs) == 1
        assert logs[0]["agent_name"] == "test_agent"
        assert logs[0]["output_content"] == "Hi there!"
        assert logs[0]["thinking_content"] == "Let me think..."
        assert logs[0]["error"] is None

    @pytest.mark.asyncio
    async def test_log_request_error(self, db_manager):
        """Test logging a failed request."""
        await db_manager.log_request(
            agent_name="test_agent",
            node_name="error_node",
            provider="google",
            model_name="gemini",
            input_messages=[{"role": "user", "content": "hello"}],
            output_content=None,
            thinking_content=None,
            error="ConnectionError: timeout",
            timestamp=time.time(),
            duration_seconds=5.0,
        )

        logs = await db_manager.get_request_logs(node_name="error_node")
        assert len(logs) == 1
        assert logs[0]["error"] == "ConnectionError: timeout"
        assert logs[0]["output_content"] is None
        assert logs[0]["thinking_content"] is None

    @pytest.mark.asyncio
    async def test_log_filtering(self, db_manager):
        """Test filtering logs by agent, node, provider, and model."""
        for i in range(3):
            await db_manager.log_request(
                agent_name=f"agent_{i % 2}",
                node_name=f"node_{i}",
                provider="nvidia",
                model_name="model-a",
                input_messages=[],
                output_content=f"response {i}",
                thinking_content=None,
                error=None,
                timestamp=time.time(),
                duration_seconds=0.5,
            )

        logs_agent_0 = await db_manager.get_request_logs(
            agent_name="agent_0"
        )
        assert len(logs_agent_0) == 2  # indices 0 and 2

        logs_node_1 = await db_manager.get_request_logs(
            node_name="node_1"
        )
        assert len(logs_node_1) == 1


# ===========================================================================
# Rate Limiter Tests
# ===========================================================================


class TestRateLimiter:
    """Tests for the rate limiter."""

    @pytest.mark.asyncio
    async def test_acquire_no_limits(self, db_manager):
        """When no limits are set, acquire should return immediately."""
        from llm_core.rate_limiter import RateLimiter
        from llm_core.config import RateLimitConfig

        limiter = RateLimiter(db_manager)
        config = RateLimitConfig()  # All None

        # Should not raise or block
        await limiter.acquire("nvidia", "test-model", config)

    @pytest.mark.asyncio
    async def test_daily_limit_error(self, db_manager):
        """When daily limit is reached, should raise immediately."""
        from llm_core.rate_limiter import RateLimiter, DailyRateLimitExhaustedError
        from llm_core.config import RateLimitConfig

        limiter = RateLimiter(db_manager)
        config = RateLimitConfig(requests_per_day=2)

        # Record 2 events
        await limiter.record("nvidia", "test-model")
        await limiter.record("nvidia", "test-model")

        # Third attempt should fail
        with pytest.raises(DailyRateLimitExhaustedError) as exc_info:
            await limiter.acquire("nvidia", "test-model", config)
        assert exc_info.value.limit == 2

    @pytest.mark.asyncio
    async def test_per_minute_limit_waits(self, db_manager):
        """When per-minute limit is reached, should wait for a slot."""
        from llm_core.rate_limiter import RateLimiter
        from llm_core.config import RateLimitConfig

        limiter = RateLimiter(db_manager)
        config = RateLimitConfig(requests_per_minute=2)

        # Record 2 events
        await limiter.record("nvidia", "test-model")
        await limiter.record("nvidia", "test-model")

        # Manually insert an old event to make room sooner
        # (replace one of the events with a timestamp just over 60s ago)
        old_time = time.time() - 59.8  # Almost expired
        await db_manager.conn.execute(
            "UPDATE rate_limit_events SET timestamp = ? "
            "WHERE rowid = (SELECT MIN(rowid) FROM rate_limit_events)",
            (old_time,),
        )
        await db_manager.conn.commit()

        # acquire should wait briefly then succeed
        start = time.time()
        await limiter.acquire("nvidia", "test-model", config)
        elapsed = time.time() - start
        # Should have waited a small amount of time (the oldest event expires)
        assert elapsed < 2.0  # Reasonable upper bound

    @pytest.mark.asyncio
    async def test_record_event(self, db_manager):
        """Record should persistently store the event."""
        from llm_core.rate_limiter import RateLimiter

        limiter = RateLimiter(db_manager)
        await limiter.record("nvidia", "test-model")

        count = await db_manager.count_events_in_window(
            "nvidia", "test-model", 60.0
        )
        assert count == 1

    @pytest.mark.asyncio
    async def test_different_models_independent(self, db_manager):
        """Rate limits for different models should be independent."""
        from llm_core.rate_limiter import RateLimiter, DailyRateLimitExhaustedError
        from llm_core.config import RateLimitConfig

        limiter = RateLimiter(db_manager)
        config = RateLimitConfig(requests_per_day=1)

        await limiter.record("nvidia", "model-a")

        # model-a should be exhausted
        with pytest.raises(DailyRateLimitExhaustedError):
            await limiter.acquire("nvidia", "model-a", config)

        # model-b should still be available
        await limiter.acquire("nvidia", "model-b", config)


# ===========================================================================
# Context Manager Tests
# ===========================================================================


class TestContextManager:
    """Tests for the context window manager."""

    def test_no_context_window_passthrough(self):
        """When context_window is None, messages pass through unchanged."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager(context_window=None)
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content="hello"),
            AIMessage(content="hi"),
        ]
        result = ctx.trim_messages(messages)
        assert len(result) == 3

    def test_effective_limit_with_buffer(self):
        """Effective limit should be context_window * (1 - buffer)."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager(context_window=10000, safety_buffer_pct=0.10)
        assert ctx.effective_limit == 9000

    def test_count_tokens_basic(self):
        """Basic token counting should work."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager()
        count = ctx.count_tokens("Hello, world!")
        assert count > 0
        assert isinstance(count, int)

    def test_trim_preserves_system_message(self):
        """System message should always be preserved in trimming."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager(context_window=200, safety_buffer_pct=0.0)
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Message 1"),
            AIMessage(content="Response 1"),
            HumanMessage(content="Message 2"),
            AIMessage(content="Response 2"),
            HumanMessage(content="Message 3"),
        ]
        result = ctx.trim_messages(messages)

        # System message should be first
        assert isinstance(result[0], SystemMessage)
        assert result[0].content == "You are a helpful assistant."

    def test_trim_keeps_newest_messages(self):
        """Trimming should keep the newest messages, not the oldest."""
        from llm_core.context_manager import ContextManager

        # Use a small context window to force trimming
        ctx = ContextManager(context_window=100, safety_buffer_pct=0.0)

        messages = [
            SystemMessage(content="sys"),
            HumanMessage(content="old message " * 20),  # Large
            AIMessage(content="old response " * 20),  # Large
            HumanMessage(content="new"),  # Small
        ]
        result = ctx.trim_messages(messages)

        # Should have system + latest message
        assert isinstance(result[0], SystemMessage)
        assert result[-1].content == "new"

    def test_trim_error_when_minimum_exceeds_window(self):
        """Should raise error if system + last message exceeds the limit."""
        from llm_core.context_manager import ContextManager, ContextWindowExceededError

        ctx = ContextManager(context_window=10, safety_buffer_pct=0.0)

        messages = [
            SystemMessage(content="A very long system message " * 50),
            HumanMessage(content="hello"),
        ]

        with pytest.raises(ContextWindowExceededError):
            ctx.trim_messages(messages)

    def test_empty_messages_passthrough(self):
        """Empty message list should pass through unchanged."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager(context_window=1000)
        result = ctx.trim_messages([])
        assert result == []

    def test_messages_within_limit_unchanged(self):
        """Messages that fit within the limit should not be trimmed."""
        from llm_core.context_manager import ContextManager

        ctx = ContextManager(context_window=10000, safety_buffer_pct=0.10)
        messages = [
            SystemMessage(content="sys"),
            HumanMessage(content="hello"),
            AIMessage(content="hi"),
        ]
        result = ctx.trim_messages(messages)
        assert len(result) == 3


# ===========================================================================
# Provider Tests (mocked)
# ===========================================================================


class TestProviders:
    """Tests for provider creation and configuration (no real API calls)."""

    def test_extract_thinking_content_present(self):
        """Extract thinking content from additional_kwargs."""
        from llm_core.providers import LLMProvider

        response = AIMessage(
            content="Final answer",
            additional_kwargs={"reasoning_content": "Step 1, Step 2..."},
        )
        thinking = LLMProvider.extract_thinking_content(response)
        assert thinking == "Step 1, Step 2..."

    def test_extract_thinking_content_absent(self):
        """Return None when thinking content is not present."""
        from llm_core.providers import LLMProvider

        response = AIMessage(content="Just a regular response")
        thinking = LLMProvider.extract_thinking_content(response)
        assert thinking is None

    def test_create_provider_invalid(self):
        """Should raise ValueError for unknown provider."""
        from llm_core.providers import create_provider
        from llm_core.config import ModelConfig

        config = ModelConfig(provider="nvidia", model_name="test")
        # Monkey-patch provider to invalid value
        config.provider = "invalid"  # type: ignore[assignment]
        with pytest.raises(ValueError, match="Unsupported provider"):
            create_provider(config, "fake-key")


# ===========================================================================
# LLM Service Tests (mocked)
# ===========================================================================


class TestLLMService:
    """Tests for the LLM service orchestration (with mocked provider)."""

    @pytest.mark.asyncio
    async def test_service_initialization(self, temp_db_path):
        """Service should initialize all components."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(
            nvidia_api_key="test-key",
            db_path=temp_db_path,
        )
        model = ModelConfig(
            provider="nvidia",
            model_name="test-model",
        )

        service = LLMService(config, model, "test_agent", "test_node")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_create.return_value = MagicMock()
            await service.initialize()

        assert service._initialized
        await service.close()
        assert not service._initialized

    @pytest.mark.asyncio
    async def test_service_not_initialized_raises(self, temp_db_path):
        """Using service without initialization should raise."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(nvidia_api_key="test-key", db_path=temp_db_path)
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        with pytest.raises(RuntimeError, match="not initialized"):
            await service.ainvoke([HumanMessage(content="hello")])

    @pytest.mark.asyncio
    async def test_service_ainvoke_success(self, temp_db_path):
        """Successful invocation should return response and log it."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(nvidia_api_key="test-key", db_path=temp_db_path)
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        mock_response = AIMessage(content="Test response")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_model = MagicMock()
            mock_model.ainvoke = AsyncMock(return_value=mock_response)
            mock_create.return_value = mock_model

            await service.initialize()

            response = await service.ainvoke([
                HumanMessage(content="hello")
            ])

            assert response.content == "Test response"

            # Check that the request was logged
            logs = await service._db.get_request_logs(agent_name="test_agent")
            assert len(logs) == 1
            assert logs[0]["output_content"] == "Test response"

        await service.close()

    @pytest.mark.asyncio
    async def test_service_retry_on_error(self, temp_db_path):
        """Service should retry on transient errors."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(
            nvidia_api_key="test-key",
            db_path=temp_db_path,
            retry_attempts=3,
            retry_base_delay=0.01,  # Fast for testing
        )
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        mock_response = AIMessage(content="Success after retry")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_model = MagicMock()
            # Fail twice, then succeed
            mock_model.ainvoke = AsyncMock(
                side_effect=[
                    ConnectionError("timeout"),
                    ConnectionError("timeout"),
                    mock_response,
                ]
            )
            mock_create.return_value = mock_model

            await service.initialize()
            response = await service.ainvoke([
                HumanMessage(content="hello")
            ])

            assert response.content == "Success after retry"
            assert mock_model.ainvoke.call_count == 3

        await service.close()

    @pytest.mark.asyncio
    async def test_service_all_retries_fail(self, temp_db_path):
        """If all retries fail, the last error should be raised."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(
            nvidia_api_key="test-key",
            db_path=temp_db_path,
            retry_attempts=2,
            retry_base_delay=0.01,
        )
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_model = MagicMock()
            mock_model.ainvoke = AsyncMock(
                side_effect=ConnectionError("persistent failure")
            )
            mock_create.return_value = mock_model

            await service.initialize()

            with pytest.raises(ConnectionError, match="persistent failure"):
                await service.ainvoke([HumanMessage(content="hello")])

            # Error should be logged
            logs = await service._db.get_request_logs()
            assert len(logs) == 1
            assert "ConnectionError" in logs[0]["error"]

        await service.close()

    @pytest.mark.asyncio
    async def test_chat_history(self, temp_db_path):
        """Chat history should accumulate across calls."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(nvidia_api_key="test-key", db_path=temp_db_path)
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_model = MagicMock()
            mock_model.ainvoke = AsyncMock(
                side_effect=[
                    AIMessage(content="Response 1"),
                    AIMessage(content="Response 2"),
                ]
            )
            mock_create.return_value = mock_model

            await service.initialize()
            service.enable_chat_history(
                system_message=SystemMessage(content="You are helpful.")
            )

            await service.chat("Hello")
            history = service.get_chat_history()
            # system + user + ai = 3
            assert len(history) == 3

            await service.chat("How are you?")
            history = service.get_chat_history()
            # system + user1 + ai1 + user2 + ai2 = 5
            assert len(history) == 5

        await service.close()

    @pytest.mark.asyncio
    async def test_chat_without_history_raises(self, temp_db_path):
        """Using chat() without enabling history should raise."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(nvidia_api_key="test-key", db_path=temp_db_path)
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "test_node")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_create.return_value = MagicMock()
            await service.initialize()

            with pytest.raises(RuntimeError, match="not enabled"):
                await service.chat("hello")

        await service.close()

    @pytest.mark.asyncio
    async def test_update_node_name(self, temp_db_path):
        """update_node_name should change the node for subsequent logs."""
        from llm_core.llm_service import LLMService
        from llm_core.config import LLMConfig, ModelConfig

        config = LLMConfig(nvidia_api_key="test-key", db_path=temp_db_path)
        model = ModelConfig(provider="nvidia", model_name="test-model")
        service = LLMService(config, model, "test_agent", "node_a")

        with patch(
            "llm_core.providers.NVIDIAProvider._create_model"
        ) as mock_create:
            mock_model = MagicMock()
            mock_model.ainvoke = AsyncMock(
                return_value=AIMessage(content="ok")
            )
            mock_create.return_value = mock_model

            await service.initialize()

            await service.ainvoke([HumanMessage(content="test")])
            service.update_node_name("node_b")
            await service.ainvoke([HumanMessage(content="test")])

            logs_a = await service._db.get_request_logs(node_name="node_a")
            logs_b = await service._db.get_request_logs(node_name="node_b")
            assert len(logs_a) == 1
            assert len(logs_b) == 1

        await service.close()

"""
Rolling window rate limiter for LLM API calls.

Enforces requests-per-second, requests-per-minute, and requests-per-day
limits using persistent SQLite storage. This ensures rate limits are
respected even across application restarts and multiple agent processes.

Behavior:
  - RPS/RPM exhausted → async wait until a slot opens
  - RPD exhausted → immediately raise DailyRateLimitExhaustedError
"""

import time
import asyncio
import logging
from typing import Optional

from llm_core.config import RateLimitConfig
from llm_core.db import DatabaseManager

logger = logging.getLogger(__name__)


class DailyRateLimitExhaustedError(Exception):
    """Raised when the daily request limit (RPD) has been reached."""

    def __init__(self, provider: str, model_name: str, limit: int):
        self.provider = provider
        self.model_name = model_name
        self.limit = limit
        super().__init__(
            f"Daily rate limit exhausted for {provider}/{model_name}: "
            f"{limit} requests per day reached. "
            f"Cannot proceed until the 24-hour rolling window resets."
        )


class RateLimiter:
    """
    Async rate limiter with persistent rolling window tracking.

    Uses SQLite to persist request timestamps, so rate limits are enforced
    correctly even if the agent is restarted mid-day. Multiple agents/processes
    sharing the same database will all respect the same rate limits.

    Usage:
        limiter = RateLimiter(db_manager)
        await limiter.acquire("nvidia", "deepseek-ai/deepseek-v3.2", rate_config)
        # ... make the LLM call ...
        await limiter.record("nvidia", "deepseek-ai/deepseek-v3.2")
    """

    # Rolling window durations in seconds
    WINDOW_SECOND = 1.0
    WINDOW_MINUTE = 60.0
    WINDOW_DAY = 86400.0

    # How often to clean up old events (every 100 acquisitions)
    CLEANUP_INTERVAL = 100

    def __init__(self, db: DatabaseManager):
        """
        Args:
            db: An initialized DatabaseManager instance.
        """
        self._db = db
        self._acquire_count = 0

    async def acquire(
        self,
        provider: str,
        model_name: str,
        rate_limit: RateLimitConfig,
    ) -> None:
        """
        Acquire a rate limit slot. Blocks until a slot is available.

        For RPS and RPM: waits (sleeps) until the rolling window has room.
        For RPD: raises DailyRateLimitExhaustedError immediately if full.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
            rate_limit: The rate limit configuration.

        Raises:
            DailyRateLimitExhaustedError: If the daily limit is exhausted.
        """
        # Check daily limit first (fail-fast, no waiting)
        if rate_limit.requests_per_day is not None:
            await self._check_daily_limit(
                provider, model_name, rate_limit.requests_per_day
            )

        # Wait for per-minute slot if needed
        if rate_limit.requests_per_minute is not None:
            await self._wait_for_slot(
                provider,
                model_name,
                rate_limit.requests_per_minute,
                self.WINDOW_MINUTE,
                "per-minute",
            )

        # Wait for per-second slot if needed
        if rate_limit.requests_per_second is not None:
            await self._wait_for_slot(
                provider,
                model_name,
                rate_limit.requests_per_second,
                self.WINDOW_SECOND,
                "per-second",
            )

        # Periodic cleanup of old events
        self._acquire_count += 1
        if self._acquire_count % self.CLEANUP_INTERVAL == 0:
            deleted = await self._db.cleanup_old_events()
            if deleted > 0:
                logger.debug(
                    "Cleaned up %d old rate limit events.", deleted
                )

    async def record(self, provider: str, model_name: str) -> None:
        """
        Record a successful request for rate limiting purposes.

        Must be called AFTER a successful LLM call so that the rolling
        window accurately reflects actual usage.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
        """
        await self._db.record_rate_limit_event(provider, model_name)

    async def _check_daily_limit(
        self, provider: str, model_name: str, limit: int
    ) -> None:
        """
        Check if the daily rolling window is full. Raises immediately if so.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
            limit: Maximum requests allowed per 24 hours.

        Raises:
            DailyRateLimitExhaustedError: If the limit is reached.
        """
        count = await self._db.count_events_in_window(
            provider, model_name, self.WINDOW_DAY
        )
        if count >= limit:
            logger.error(
                "Daily rate limit reached for %s/%s: %d/%d",
                provider,
                model_name,
                count,
                limit,
            )
            raise DailyRateLimitExhaustedError(provider, model_name, limit)

    async def _wait_for_slot(
        self,
        provider: str,
        model_name: str,
        limit: int,
        window_seconds: float,
        label: str,
    ) -> None:
        """
        Wait until a rate limit slot is available in the rolling window.

        Calculates how long until the oldest request in the window expires,
        then sleeps for that duration.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
            limit: Maximum requests allowed in the window.
            window_seconds: Size of the rolling window in seconds.
            label: Human-readable label for logging (e.g., "per-minute").
        """
        while True:
            count = await self._db.count_events_in_window(
                provider, model_name, window_seconds
            )
            if count < limit:
                return  # Slot available

            # Calculate how long until the oldest event exits the window
            oldest = await self._db.get_oldest_event_in_window(
                provider, model_name, window_seconds
            )
            if oldest is None:
                return  # No events found (race condition), proceed

            now = time.time()
            # Time until the oldest event falls outside the window
            wait_time = (oldest + window_seconds) - now
            if wait_time <= 0:
                # The oldest event just expired, re-check
                continue

            # Add a tiny buffer to ensure the event has actually expired
            wait_time += 0.05

            logger.info(
                "Rate limit %s reached for %s/%s (%d/%d). "
                "Waiting %.2f seconds...",
                label,
                provider,
                model_name,
                count,
                limit,
                wait_time,
            )
            await asyncio.sleep(wait_time)

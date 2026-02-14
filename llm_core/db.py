"""
Database layer for the LLM Core framework.

Manages an SQLite database (via aiosqlite) for:
  1. Rate limit event tracking (rolling window counters)
  2. Full request/response logging (input, output, thinking, errors)

Designed for multi-process safety with retry-on-lock logic.
"""

import json
import time
import asyncio
import logging
from typing import Optional, List, Dict, Any
from pathlib import Path

import aiosqlite

logger = logging.getLogger(__name__)

# Number of retries when the database is locked by another process
DB_LOCK_RETRIES = 5
DB_LOCK_RETRY_DELAY = 0.2  # seconds between lock retries


class DatabaseManager:
    """
    Async SQLite database manager for rate limiting and request logging.

    Supports concurrent access from multiple processes by using
    retry-on-lock logic for all write operations.

    Usage:
        db = DatabaseManager("data/llm_core.db")
        await db.initialize()
        # ... use db ...
        await db.close()
    """

    def __init__(self, db_path: str):
        """
        Args:
            db_path: Path to the SQLite database file. Parent directories
                     will be created automatically if they don't exist.
        """
        self.db_path = db_path
        self._connection: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        """
        Open the database connection and create tables if they don't exist.

        Must be called before any other database operations.
        """
        # Ensure the parent directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._connection = await aiosqlite.connect(self.db_path)
        # Enable WAL mode for better concurrent read/write performance
        await self._connection.execute("PRAGMA journal_mode=WAL")
        # Set a busy timeout so SQLite waits briefly before raising locked error
        await self._connection.execute("PRAGMA busy_timeout=5000")

        await self._create_tables()

    async def close(self) -> None:
        """Close the database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None

    @property
    def conn(self) -> aiosqlite.Connection:
        """Get the active connection, raising if not initialized."""
        if self._connection is None:
            raise RuntimeError(
                "Database not initialized. Call await db.initialize() first."
            )
        return self._connection

    async def _create_tables(self) -> None:
        """Create the rate_limit_events and request_log tables if they don't exist."""
        await self._execute_with_retry(
            """
            CREATE TABLE IF NOT EXISTS rate_limit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                model_name TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
            """
        )
        await self._execute_with_retry(
            """
            CREATE INDEX IF NOT EXISTS idx_rate_limit_provider_model_ts
            ON rate_limit_events (provider, model_name, timestamp)
            """
        )

        await self._execute_with_retry(
            """
            CREATE TABLE IF NOT EXISTS request_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT NOT NULL,
                node_name TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_messages TEXT NOT NULL,
                output_content TEXT,
                thinking_content TEXT,
                error TEXT,
                timestamp REAL NOT NULL,
                duration_seconds REAL NOT NULL
            )
            """
        )
        await self._execute_with_retry(
            """
            CREATE INDEX IF NOT EXISTS idx_request_log_agent_node
            ON request_log (agent_name, node_name)
            """
        )
        await self.conn.commit()

    async def _execute_with_retry(
        self,
        sql: str,
        params: tuple = (),
    ) -> aiosqlite.Cursor:
        """
        Execute a SQL statement with retry-on-lock logic.

        If the database is locked by another process, retries up to
        DB_LOCK_RETRIES times with a short delay between attempts.

        Args:
            sql: The SQL statement to execute.
            params: Parameters for the SQL statement.

        Returns:
            The cursor from the executed statement.

        Raises:
            aiosqlite.OperationalError: If the database remains locked
                after all retries are exhausted.
        """
        last_error = None
        for attempt in range(DB_LOCK_RETRIES):
            try:
                cursor = await self.conn.execute(sql, params)
                return cursor
            except aiosqlite.OperationalError as e:
                if "database is locked" in str(e).lower():
                    last_error = e
                    delay = DB_LOCK_RETRY_DELAY * (attempt + 1)
                    logger.warning(
                        "Database locked (attempt %d/%d), retrying in %.2fs...",
                        attempt + 1,
                        DB_LOCK_RETRIES,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise
        raise last_error  # type: ignore[misc]

    # -------------------------------------------------------------------------
    # Rate Limit Event Operations
    # -------------------------------------------------------------------------

    async def record_rate_limit_event(
        self, provider: str, model_name: str
    ) -> None:
        """
        Record a rate limit event (a successful request timestamp).

        Args:
            provider: The LLM provider name (e.g., "nvidia", "google").
            model_name: The model identifier.
        """
        now = time.time()
        await self._execute_with_retry(
            "INSERT INTO rate_limit_events (provider, model_name, timestamp) VALUES (?, ?, ?)",
            (provider, model_name, now),
        )
        await self.conn.commit()

    async def count_events_in_window(
        self, provider: str, model_name: str, window_seconds: float
    ) -> int:
        """
        Count the number of rate limit events within a rolling time window.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
            window_seconds: How far back (in seconds) from now to count.

        Returns:
            Number of events in the window.
        """
        cutoff = time.time() - window_seconds
        cursor = await self.conn.execute(
            "SELECT COUNT(*) FROM rate_limit_events "
            "WHERE provider = ? AND model_name = ? AND timestamp > ?",
            (provider, model_name, cutoff),
        )
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def get_oldest_event_in_window(
        self, provider: str, model_name: str, window_seconds: float
    ) -> Optional[float]:
        """
        Get the timestamp of the oldest event within a rolling time window.

        Used to calculate how long to wait before a slot opens up.

        Args:
            provider: The LLM provider name.
            model_name: The model identifier.
            window_seconds: How far back (in seconds) from now to look.

        Returns:
            The oldest event timestamp, or None if no events exist.
        """
        cutoff = time.time() - window_seconds
        cursor = await self.conn.execute(
            "SELECT MIN(timestamp) FROM rate_limit_events "
            "WHERE provider = ? AND model_name = ? AND timestamp > ?",
            (provider, model_name, cutoff),
        )
        row = await cursor.fetchone()
        return row[0] if row and row[0] is not None else None

    async def cleanup_old_events(
        self, older_than_seconds: float = 86400
    ) -> int:
        """
        Remove rate limit events older than the specified age.

        Called periodically to prevent the table from growing indefinitely.
        Default keeps 24 hours of history (sufficient for all window types).

        Args:
            older_than_seconds: Remove events older than this many seconds.

        Returns:
            Number of rows deleted.
        """
        cutoff = time.time() - older_than_seconds
        cursor = await self._execute_with_retry(
            "DELETE FROM rate_limit_events WHERE timestamp < ?",
            (cutoff,),
        )
        await self.conn.commit()
        return cursor.rowcount

    # -------------------------------------------------------------------------
    # Request Log Operations
    # -------------------------------------------------------------------------

    async def log_request(
        self,
        agent_name: str,
        node_name: str,
        provider: str,
        model_name: str,
        input_messages: List[Dict[str, Any]],
        output_content: Optional[str],
        thinking_content: Optional[str],
        error: Optional[str],
        timestamp: float,
        duration_seconds: float,
    ) -> None:
        """
        Log a complete LLM request/response cycle.

        Records both successful responses and errors. Thinking/reasoning
        content is stored in a separate column (NULL if the model doesn't
        produce thinking output).

        Args:
            agent_name: Name of the agent making the request.
            node_name: Name of the LangGraph node (or similar).
            provider: LLM provider name.
            model_name: Model identifier.
            input_messages: The messages sent to the LLM (serialized to JSON).
            output_content: The model's text response (None on error).
            thinking_content: Reasoning/thinking output (None if not available).
            error: Error message (None on success).
            timestamp: Unix epoch when the request started.
            duration_seconds: Total time for the request in seconds.
        """
        input_json = json.dumps(
            input_messages, ensure_ascii=False, default=str
        )
        await self._execute_with_retry(
            """
            INSERT INTO request_log (
                agent_name, node_name, provider, model_name,
                input_messages, output_content, thinking_content,
                error, timestamp, duration_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_name,
                node_name,
                provider,
                model_name,
                input_json,
                output_content,
                thinking_content,
                error,
                timestamp,
                duration_seconds,
            ),
        )
        await self.conn.commit()

    async def get_request_logs(
        self,
        agent_name: Optional[str] = None,
        node_name: Optional[str] = None,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Query request logs with optional filters.

        Args:
            agent_name: Filter by agent name.
            node_name: Filter by node name.
            provider: Filter by provider.
            model_name: Filter by model name.
            limit: Maximum number of records to return.

        Returns:
            List of log records as dictionaries.
        """
        conditions = []
        params: list = []

        if agent_name:
            conditions.append("agent_name = ?")
            params.append(agent_name)
        if node_name:
            conditions.append("node_name = ?")
            params.append(node_name)
        if provider:
            conditions.append("provider = ?")
            params.append(provider)
        if model_name:
            conditions.append("model_name = ?")
            params.append(model_name)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        params.append(limit)
        cursor = await self.conn.execute(
            f"SELECT * FROM request_log {where_clause} "
            f"ORDER BY timestamp DESC LIMIT ?",
            tuple(params),
        )

        columns = [desc[0] for desc in cursor.description]
        rows = await cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]

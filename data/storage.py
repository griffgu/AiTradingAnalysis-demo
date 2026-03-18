"""
data/storage.py — SQLite interface for candles, indicators, session summaries,
and Sonnet call records.

All writes are synchronous (SQLite is not async-safe with aiosqlite in all
environments), so we run them in a thread-pool executor via asyncio.
"""

import asyncio
import json
import logging
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------
_CREATE_CANDLES = """
CREATE TABLE IF NOT EXISTS candles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    instrument  TEXT    NOT NULL,
    timestamp   TEXT    NOT NULL,   -- ISO-8601 in ET
    open        REAL    NOT NULL,
    high        REAL    NOT NULL,
    low         REAL    NOT NULL,
    close       REAL    NOT NULL,
    volume      INTEGER NOT NULL,
    vwap        REAL,
    UNIQUE(instrument, timestamp)
);
"""

_CREATE_INDICATORS = """
CREATE TABLE IF NOT EXISTS indicators (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    instrument      TEXT    NOT NULL,
    timestamp       TEXT    NOT NULL,
    rsi             REAL,
    macd_state      TEXT,   -- 'bullish_cross' | 'bearish_cross' | 'neutral'
    vwap_distance_pct REAL,
    volume_ratio    REAL,
    momentum_slope  TEXT    -- 'up' | 'down' | 'mixed'
);
"""

_CREATE_SESSION_SUMMARIES = """
CREATE TABLE IF NOT EXISTS session_summaries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    instrument  TEXT    NOT NULL,
    date        TEXT    NOT NULL,   -- YYYY-MM-DD
    open        REAL,
    close       REAL,
    high        REAL,
    low         REAL,
    vwap        REAL,
    day_type    TEXT,               -- 'trend' | 'range'
    key_levels  TEXT,               -- JSON list of float prices
    notes       TEXT,               -- one-line characterisation
    UNIQUE(instrument, date)
);
"""

_CREATE_SONNET_CALLS = """
CREATE TABLE IF NOT EXISTS sonnet_calls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT    NOT NULL,
    trigger_reason      TEXT,
    context_tokens      INTEGER,
    response_json       TEXT,
    direction_score     INTEGER,
    confidence          INTEGER,
    strategy            TEXT,
    primary_instrument  TEXT,
    reasoning           TEXT
);
"""


# ---------------------------------------------------------------------------
# Storage class
# ---------------------------------------------------------------------------
class Storage:
    """Thin synchronous wrapper around a SQLite connection.

    Call ``await storage.initialize()`` once before use.  All public methods
    that perform I/O are coroutines that delegate to a thread-pool executor so
    they don't block the event loop.
    """

    def __init__(self, db_path: str = config.DB_PATH) -> None:
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Create the database file and schema if they don't exist."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._loop = asyncio.get_event_loop()
        await self._run(_setup_schema, self._db_path)
        # Open a persistent connection for the remainder of the session.
        self._conn = await self._run(_open_connection, self._db_path)
        logger.info("SQLite storage initialised at %s", self._db_path)

    async def close(self) -> None:
        """Flush and close the database connection."""
        if self._conn:
            await self._run(_close_connection, self._conn)
            self._conn = None

    # ------------------------------------------------------------------
    # Candles
    # ------------------------------------------------------------------

    async def insert_candle(self, instrument: str, candle: dict) -> None:
        """Upsert a single 1-minute OHLCV candle row."""
        await self._run(
            _insert_candle, self._conn, instrument, candle
        )

    async def get_candles(
        self,
        instrument: str,
        limit: int = config.CANDLE_LOOKBACK,
        since: Optional[str] = None,
    ) -> list[dict]:
        """Return the most recent ``limit`` candles for an instrument."""
        return await self._run(_get_candles, self._conn, instrument, limit, since)

    # ------------------------------------------------------------------
    # Indicators
    # ------------------------------------------------------------------

    async def insert_indicator(self, instrument: str, snapshot: dict) -> None:
        await self._run(_insert_indicator, self._conn, instrument, snapshot)

    # ------------------------------------------------------------------
    # Session summaries
    # ------------------------------------------------------------------

    async def insert_session_summary(self, instrument: str, summary: dict) -> None:
        await self._run(_insert_session_summary, self._conn, instrument, summary)

    async def get_session_summaries(
        self, instrument: str, limit: int = config.HISTORICAL_DAYS
    ) -> list[dict]:
        """Return the last ``limit`` completed session summaries, oldest first."""
        return await self._run(
            _get_session_summaries, self._conn, instrument, limit
        )

    # ------------------------------------------------------------------
    # Sonnet calls
    # ------------------------------------------------------------------

    async def insert_sonnet_call(self, record: dict) -> None:
        await self._run(_insert_sonnet_call, self._conn, record)

    async def get_recent_sonnet_calls(self, limit: int = 5) -> list[dict]:
        return await self._run(_get_recent_sonnet_calls, self._conn, limit)

    async def insert_sonnet_call_returning_id(self, record: dict) -> int:
        """Insert a Sonnet call record and return its row id."""
        return await self._run(_insert_sonnet_call_returning_id, self._conn, record)

    async def update_sonnet_outcome(
        self, call_id: int, window: str, pct_change: float
    ) -> None:
        """Update outcome column for a completed time window."""
        await self._run(_update_sonnet_outcome, self._conn, call_id, window, pct_change)

    async def get_recent_outcomes(self, limit: int = 5) -> list[dict]:
        """Return recent Sonnet calls that have outcome data."""
        return await self._run(_get_recent_outcomes, self._conn, limit)

    # ------------------------------------------------------------------
    # End-of-day session summary generation
    # ------------------------------------------------------------------

    async def generate_session_summary(self, trading_date: date) -> None:
        """
        Build and store a session summary for every instrument based on the
        candles stored for ``trading_date``.  Called automatically at 4 PM ET.
        """
        date_str = trading_date.isoformat()
        for instrument in config.INSTRUMENTS:
            await self._run(
                _build_and_store_summary, self._conn, instrument, date_str
            )
        logger.info("Session summaries generated for %s", date_str)

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    async def _run(self, fn, *args) -> Any:
        """Run a blocking function in a thread-pool executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fn, *args)


# ---------------------------------------------------------------------------
# Private blocking functions (run in executor)
# ---------------------------------------------------------------------------

def _setup_schema(db_path: str) -> None:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.executescript(
        _CREATE_CANDLES
        + _CREATE_INDICATORS
        + _CREATE_SESSION_SUMMARIES
        + _CREATE_SONNET_CALLS
    )
    conn.commit()
    # Migrate existing schema: add outcome tracking columns if missing.
    _migrate_schema(conn)
    conn.close()


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Add columns introduced after the initial schema, if they don't exist."""
    existing = {
        row[1]
        for row in conn.execute("PRAGMA table_info(sonnet_calls)").fetchall()
    }
    migrations = [
        ("outcome_5min_pct", "REAL"),
        ("outcome_15min_pct", "REAL"),
        ("outcome_30min_pct", "REAL"),
        ("entry_price", "REAL"),
        ("trigger_score", "REAL"),
    ]
    for col_name, col_type in migrations:
        if col_name not in existing:
            conn.execute(
                f"ALTER TABLE sonnet_calls ADD COLUMN {col_name} {col_type}"
            )
    conn.commit()


def _open_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # WAL mode gives better concurrent read performance.
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _close_connection(conn: sqlite3.Connection) -> None:
    conn.close()


def _insert_candle(conn: sqlite3.Connection, instrument: str, candle: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO candles
            (instrument, timestamp, open, high, low, close, volume, vwap)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            instrument,
            candle["timestamp"],
            candle["open"],
            candle["high"],
            candle["low"],
            candle["close"],
            candle["volume"],
            candle.get("vwap"),
        ),
    )
    conn.commit()


def _get_candles(
    conn: sqlite3.Connection,
    instrument: str,
    limit: int,
    since: Optional[str],
) -> list[dict]:
    if since:
        rows = conn.execute(
            """
            SELECT * FROM candles
            WHERE instrument = ? AND timestamp >= ?
            ORDER BY timestamp DESC LIMIT ?
            """,
            (instrument, since, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT * FROM candles
            WHERE instrument = ?
            ORDER BY timestamp DESC LIMIT ?
            """,
            (instrument, limit),
        ).fetchall()
    # Return in chronological order (oldest first).
    return [dict(r) for r in reversed(rows)]


def _insert_indicator(
    conn: sqlite3.Connection, instrument: str, snapshot: dict
) -> None:
    conn.execute(
        """
        INSERT INTO indicators
            (instrument, timestamp, rsi, macd_state, vwap_distance_pct,
             volume_ratio, momentum_slope)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            instrument,
            snapshot["timestamp"],
            snapshot.get("rsi"),
            snapshot.get("macd_state"),
            snapshot.get("vwap_distance_pct"),
            snapshot.get("volume_ratio"),
            snapshot.get("momentum_slope"),
        ),
    )
    conn.commit()


def _insert_session_summary(
    conn: sqlite3.Connection, instrument: str, summary: dict
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO session_summaries
            (instrument, date, open, close, high, low, vwap,
             day_type, key_levels, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            instrument,
            summary["date"],
            summary.get("open"),
            summary.get("close"),
            summary.get("high"),
            summary.get("low"),
            summary.get("vwap"),
            summary.get("day_type"),
            json.dumps(summary.get("key_levels", [])),
            summary.get("notes"),
        ),
    )
    conn.commit()


def _get_session_summaries(
    conn: sqlite3.Connection, instrument: str, limit: int
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT * FROM session_summaries
        WHERE instrument = ?
        ORDER BY date DESC LIMIT ?
        """,
        (instrument, limit),
    ).fetchall()
    result = []
    for r in reversed(rows):
        d = dict(r)
        d["key_levels"] = json.loads(d.get("key_levels") or "[]")
        result.append(d)
    return result


def _insert_sonnet_call(conn: sqlite3.Connection, record: dict) -> None:
    conn.execute(
        """
        INSERT INTO sonnet_calls
            (timestamp, trigger_reason, context_tokens, response_json,
             direction_score, confidence, strategy, primary_instrument, reasoning)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("timestamp"),
            record.get("trigger_reason"),
            record.get("context_tokens"),
            record.get("response_json"),
            record.get("direction_score"),
            record.get("confidence"),
            record.get("strategy"),
            record.get("primary_instrument"),
            record.get("reasoning"),
        ),
    )
    conn.commit()


def _get_recent_sonnet_calls(conn: sqlite3.Connection, limit: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT * FROM sonnet_calls
        ORDER BY timestamp DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def _insert_sonnet_call_returning_id(conn: sqlite3.Connection, record: dict) -> int:
    cur = conn.execute(
        """
        INSERT INTO sonnet_calls
            (timestamp, trigger_reason, context_tokens, response_json,
             direction_score, confidence, strategy, primary_instrument,
             reasoning, entry_price, trigger_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("timestamp"),
            record.get("trigger_reason"),
            record.get("context_tokens"),
            record.get("response_json"),
            record.get("direction_score"),
            record.get("confidence"),
            record.get("strategy"),
            record.get("primary_instrument"),
            record.get("reasoning"),
            record.get("entry_price"),
            record.get("trigger_score"),
        ),
    )
    conn.commit()
    return cur.lastrowid


def _update_sonnet_outcome(
    conn: sqlite3.Connection, call_id: int, window: str, pct_change: float
) -> None:
    col = f"outcome_{window}_pct"
    conn.execute(f"UPDATE sonnet_calls SET {col} = ? WHERE id = ?", (pct_change, call_id))
    conn.commit()


def _get_recent_outcomes(conn: sqlite3.Connection, limit: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, timestamp, direction_score, confidence, strategy,
               entry_price, outcome_5min_pct, outcome_15min_pct, outcome_30min_pct
        FROM sonnet_calls
        WHERE outcome_5min_pct IS NOT NULL
        ORDER BY timestamp DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def _build_and_store_summary(
    conn: sqlite3.Connection, instrument: str, date_str: str
) -> None:
    """Derive and persist a session summary from the day's candle data."""
    rows = conn.execute(
        """
        SELECT * FROM candles
        WHERE instrument = ? AND timestamp LIKE ?
        ORDER BY timestamp ASC
        """,
        (instrument, f"{date_str}%"),
    ).fetchall()

    if not rows:
        return

    candles = [dict(r) for r in rows]
    open_price = candles[0]["open"]
    close_price = candles[-1]["close"]
    high_price = max(c["high"] for c in candles)
    low_price = min(c["low"] for c in candles)

    # Compute session VWAP as average of per-candle vwap values.
    vwap_vals = [c["vwap"] for c in candles if c.get("vwap") is not None]
    session_vwap = sum(vwap_vals) / len(vwap_vals) if vwap_vals else None

    # Classify as trend vs range day based on close vs open distance vs range.
    price_range = high_price - low_price
    close_vs_open = abs(close_price - open_price)
    day_type = "trend" if price_range > 0 and (close_vs_open / price_range) > 0.5 else "range"

    # Key levels: use open, high, low, VWAP as simple proxies.
    key_levels = list({open_price, close_price, high_price, low_price})

    direction = "up" if close_price > open_price else "down"
    notes = (
        f"{direction.capitalize()} {day_type} day; "
        f"range {price_range:.2f}; "
        f"O:{open_price:.2f} H:{high_price:.2f} L:{low_price:.2f} C:{close_price:.2f}"
    )

    summary = {
        "date": date_str,
        "open": open_price,
        "close": close_price,
        "high": high_price,
        "low": low_price,
        "vwap": session_vwap,
        "day_type": day_type,
        "key_levels": key_levels,
        "notes": notes,
    }
    _insert_session_summary(conn, instrument, summary)

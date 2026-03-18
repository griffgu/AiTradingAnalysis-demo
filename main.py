"""
main.py — Async orchestrator for the AI-assisted options trading analysis system.

Lifecycle:
  1. Load env vars, initialise logging, initialise SQLite.
  2. Load last N session summaries into memory.
  3. Start the async fetch loop:
     a. Check market hours — sleep and skip if outside 9:30–16:00 ET.
     b. Fetch candles for all instruments concurrently.
     c. Persist new candles to SQLite.
     d. Compute indicators for each instrument.
     e. Evaluate trigger conditions.
     f. If triggered (and not in cooldown): build context → call Sonnet → persist result.
     g. Print status line to console.
     h. Sleep until next cycle.
  4. On SIGINT/SIGTERM: complete the current cycle, generate end-of-day
     summaries if at or past 4 PM, close DB.

Usage:
  python3 main.py
"""

import asyncio
import logging
import logging.handlers
import os
import signal
import sys
from datetime import date, datetime, time
from typing import Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import config
from analysis.context_builder import build_context
from analysis.feedback import OutcomeTracker
from analysis.indicators import (
    aggregate_to_5min,
    compute_indicators,
    compute_indicators_5min,
    compute_weighted_composite_score,
)
from analysis.sonnet_analyzer import SonnetAnalyzer
from analysis.triggers import TriggerState, evaluate_triggers
from data.fetcher import SchwabFetcher
from data.storage import Storage

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

ET = ZoneInfo("America/New_York")


def _setup_logging() -> None:
    """Configure rotating file logs + console output."""
    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_file = os.path.join(config.LOG_DIR, "trading.log")

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # Rotating file handler — 10 MB per file, keep 7 backups.
    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=7
    )
    file_handler.setFormatter(logging.Formatter(fmt, date_fmt))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)

    if not _tui_mode:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(fmt, date_fmt))
        root.addHandler(console_handler)


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TUI hooks — set by tui.py before calling main() when running in TUI mode.
# ---------------------------------------------------------------------------

# Called with the result dict each time a Sonnet response is processed.
_signal_callback = None  # type: Optional[callable]
# When True, _print_status() is suppressed and StreamHandler is skipped.
_tui_mode: bool = False


# ---------------------------------------------------------------------------
# Market hours guard
# ---------------------------------------------------------------------------

def _now_et() -> datetime:
    return datetime.now(ET)


def _is_market_open(now: Optional[datetime] = None) -> bool:
    """Return True if the current ET time is within regular trading hours."""
    if now is None:
        now = _now_et()
    if now.weekday() >= 5:  # Saturday or Sunday
        return False
    open_h, open_m = (int(x) for x in config.MARKET_OPEN.split(":"))
    close_h, close_m = (int(x) for x in config.MARKET_CLOSE.split(":"))
    market_open = time(open_h, open_m)
    market_close = time(close_h, close_m)
    current_time = now.time().replace(second=0, microsecond=0)
    return market_open <= current_time < market_close


def _seconds_until_market_open(now: Optional[datetime] = None) -> int:
    """Return seconds until the next market open (worst case next Monday)."""
    if now is None:
        now = _now_et()
    open_h, open_m = (int(x) for x in config.MARKET_OPEN.split(":"))
    next_open = now.replace(
        hour=open_h, minute=open_m, second=0, microsecond=0
    )
    # If today's open has already passed or it's not a weekday, advance.
    if now >= next_open or now.weekday() >= 5:
        next_open = next_open.replace(day=next_open.day + 1)
        # Skip weekend days.
        while next_open.weekday() >= 5:
            next_open = next_open.replace(day=next_open.day + 1)
    return max(0, int((next_open - now).total_seconds()))


# ---------------------------------------------------------------------------
# In-memory candle store
# ---------------------------------------------------------------------------

class CandleStore:
    """
    Lightweight rolling in-memory store of the most recent candles.

    Keyed by instrument.  We keep at most ``config.CANDLE_LOOKBACK`` candles
    per instrument in memory (older candles live only in SQLite).
    """

    def __init__(self) -> None:
        self._store: dict[str, list[dict]] = {sym: [] for sym in config.INSTRUMENTS}

    def update(self, instrument: str, new_candles: list[dict]) -> None:
        """Merge new candles into the in-memory store (dedup by timestamp)."""
        existing = self._store[instrument]
        existing_ts = {c["timestamp"] for c in existing}
        for c in new_candles:
            if c["timestamp"] not in existing_ts:
                existing.append(c)
                existing_ts.add(c["timestamp"])
        # Keep sorted and trim to lookback window.
        existing.sort(key=lambda c: c["timestamp"])
        self._store[instrument] = existing[-config.CANDLE_LOOKBACK:]

    def get(self, instrument: str) -> list[dict]:
        return list(self._store[instrument])

    def all(self) -> dict[str, list[dict]]:
        return {sym: list(candles) for sym, candles in self._store.items()}


# ---------------------------------------------------------------------------
# Status line printer
# ---------------------------------------------------------------------------

def _print_status(
    now: datetime,
    indicator_map: dict,
    last_result: Optional[dict],
    last_call_dt: Optional[datetime],
) -> None:
    """Print a compact status line to stdout every fetch cycle."""
    qqq_snap = indicator_map.get(config.PRIMARY_INSTRUMENT)
    qqq_price = f"{qqq_snap['current_price']:.2f}" if qqq_snap else "---"

    if last_result:
        score = last_result.get("direction_score", 0)
        conf = last_result.get("confidence", "-")
        score_str = f"{score:+d}/conf:{conf}"
    else:
        score_str = "no signal yet"

    if last_call_dt:
        mins_ago = int((now - last_call_dt).total_seconds() / 60)
        call_str = f"{mins_ago}m ago"
    else:
        call_str = "never"

    # Gather prices for all instruments.
    prices = []
    for sym in config.INSTRUMENTS:
        snap = indicator_map.get(sym)
        p = f"{snap['current_price']:.2f}" if snap else "---"
        prices.append(f"{sym}:{p}")

    print(
        f"{now.strftime('%H:%M:%S ET')} | "
        + " | ".join(prices)
        + f" | Signal: {score_str} | Last call: {call_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Shutdown handler
# ---------------------------------------------------------------------------

class GracefulShutdown:
    """Listens for SIGINT/SIGTERM and sets a flag for the main loop."""

    def __init__(self) -> None:
        self.requested = False
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum, frame) -> None:
        logger.info("Shutdown signal received (%d) — finishing current cycle…", signum)
        self.requested = True


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def _check_env() -> bool:
    """
    Validate that all required environment variables are present.
    Prints a clear message for each missing variable and returns False if any are absent.
    """
    required = {
        "ANTHROPIC_API_KEY": "Anthropic API key (get from console.anthropic.com)",
        "SCHWAB_API_KEY":    "Schwab app key (from developer.schwab.com)",
        "SCHWAB_API_SECRET": "Schwab app secret (from developer.schwab.com)",
        "SCHWAB_REFRESH_TOKEN": "Schwab OAuth refresh token (from initial auth flow)",
    }
    missing = [f"  {var}  — {desc}" for var, desc in required.items() if not os.environ.get(var)]
    if missing:
        print("\nERROR: The following required environment variables are not set in .env:\n")
        for m in missing:
            print(m)
        print("\nCreate a .env file in the trading-analyst/ directory with these values.")
        print("See README for how to obtain a Schwab refresh token.\n")
        return False
    return True


async def main() -> None:
    load_dotenv()
    _setup_logging()

    if not _check_env():
        sys.exit(1)

    logger.info("Trading analysis system starting")

    # ── Initialise components ───────────────────────────────────────────────
    storage = Storage(config.DB_PATH)
    await storage.initialize()

    fetcher = SchwabFetcher()
    await fetcher.start()

    # ── Verify Schwab credentials with a live token request ──────────────────
    logger.info("Verifying Schwab credentials…")
    try:
        import aiohttp as _aiohttp
        async with _aiohttp.ClientSession() as _sess:
            await fetcher._token_mgr.get_token(_sess)
        logger.info("Schwab credentials OK.")
    except Exception as exc:
        logger.error("Schwab credential check failed: %s", exc)
        print(f"\nERROR: Could not authenticate with Schwab API.\n  {exc}")
        print("Check SCHWAB_API_KEY, SCHWAB_API_SECRET, and SCHWAB_REFRESH_TOKEN in .env.\n")
        await fetcher.stop()
        sys.exit(1)

    analyzer = SonnetAnalyzer()
    candle_store = CandleStore()
    trigger_state = TriggerState()
    outcome_tracker = OutcomeTracker(storage)
    shutdown = GracefulShutdown()

    # ── Pre-load historical session summaries ────────────────────────────────
    session_summaries: dict[str, list[dict]] = {}
    for sym in config.INSTRUMENTS:
        session_summaries[sym] = await storage.get_session_summaries(sym)
    logger.info("Loaded session summaries for %d instruments", len(session_summaries))

    # ── State for the status line ─────────────────────────────────────────────
    last_sonnet_result: Optional[dict] = None
    last_sonnet_call_dt: Optional[datetime] = None
    eod_summary_written = False

    # ── Main fetch loop ──────────────────────────────────────────────────────
    logger.info("Fetch loop starting (interval: %ds)", config.FETCH_INTERVAL_SECONDS)

    while not shutdown.requested:
        cycle_start = _now_et()

        # ── Market hours guard ──────────────────────────────────────────────
        if not _is_market_open(cycle_start):
            # Write end-of-day summaries once, right after market close.
            if not eod_summary_written and cycle_start.hour >= 16:
                logger.info("Market closed — generating end-of-day summaries…")
                await storage.generate_session_summary(cycle_start.date())
                # Reload summaries so tomorrow's context has today's data.
                for sym in config.INSTRUMENTS:
                    session_summaries[sym] = await storage.get_session_summaries(sym)
                eod_summary_written = True
                logger.info("End-of-day summaries written.")

            wait = _seconds_until_market_open(cycle_start)
            # Don't spam logs — only log once per minute outside market hours.
            if int(cycle_start.timestamp()) % 60 == 0:
                logger.info(
                    "Market closed. Next open in ~%dm.",
                    wait // 60,
                )
            await asyncio.sleep(min(60, wait))
            continue

        # Reset the EOD flag at the start of each new trading day.
        eod_summary_written = False

        # ── Fetch candles ────────────────────────────────────────────────────
        logger.debug("Fetch cycle starting…")
        raw_candles = await fetcher.fetch_all()

        # Persist new candles to SQLite and update in-memory store.
        for sym, candles in raw_candles.items():
            if not candles:
                continue
            candle_store.update(sym, candles)
            # Only persist the very last candle (the new 1-minute bar).
            latest = candles[-1]
            await storage.insert_candle(sym, latest)

        candles_map = candle_store.all()

        # ── Compute 1-min indicators ─────────────────────────────────────────
        indicator_map: dict[str, Optional[dict]] = {}
        for sym in config.INSTRUMENTS:
            indicator_map[sym] = compute_indicators(sym, candles_map.get(sym, []))
            if indicator_map[sym]:
                await storage.insert_indicator(sym, indicator_map[sym])

        # ── Aggregate to 5-min and compute 5-min indicators ──────────────────
        candles_5min_map: dict[str, list[dict]] = {}
        indicator_5min_map: dict[str, Optional[dict]] = {}
        for sym in config.INSTRUMENTS:
            candles_5min_map[sym] = aggregate_to_5min(candles_map.get(sym, []))
            indicator_5min_map[sym] = compute_indicators_5min(
                sym, candles_5min_map[sym]
            )

        # ── Composite score (dual-timeframe) ──────────────────────────────────
        composite_score = compute_weighted_composite_score(
            indicator_map, indicator_5min_map
        )

        # ── Evaluate triggers (with 5-min confirmation) ──────────────────────
        trigger_reasons, trigger_score = evaluate_triggers(
            indicator_map=indicator_map,
            candles_map=candles_map,
            state=trigger_state,
            now=cycle_start,
            indicator_5min_map=indicator_5min_map,
        )

        # ── Check pending outcomes from past calls ───────────────────────────
        qqq_snap = indicator_map.get(config.PRIMARY_INSTRUMENT)
        if qqq_snap:
            await outcome_tracker.check_outcomes(
                qqq_snap["current_price"], cycle_start
            )

        # ── Sonnet analysis (if triggered) ────────────────────────────────────
        if trigger_reasons:
            logger.info(
                "Triggers fired (%d, score=%.2f): %s",
                len(trigger_reasons),
                trigger_score,
                "; ".join(trigger_reasons),
            )

            # Fetch outcome history for context
            outcome_history = await storage.get_recent_outcomes(5)

            context_payload = build_context(
                session_summaries=session_summaries,
                candles_map=candles_map,
                indicator_map=indicator_map,
                composite_score=composite_score,
                trigger_reasons=trigger_reasons,
                candles_5min_map=candles_5min_map,
                indicator_5min_map=indicator_5min_map,
                outcome_history=outcome_history,
            )

            result = await analyzer.analyze(
                context_payload=context_payload,
                trigger_reasons=trigger_reasons,
            )

            if result:
                # Add entry price and trigger score for outcome tracking
                if qqq_snap:
                    result["entry_price"] = qqq_snap["current_price"]
                result["trigger_score"] = trigger_score

                call_id = await storage.insert_sonnet_call_returning_id(result)
                outcome_tracker.register_call(
                    call_id=call_id,
                    qqq_price=result.get("entry_price", 0.0),
                    timestamp=cycle_start,
                )
                last_sonnet_result = result
                last_sonnet_call_dt = cycle_start

                logger.info(
                    "Sonnet → score=%+d conf=%d strategy=%s | %s",
                    result.get("direction_score", 0),
                    result.get("confidence", 0),
                    result.get("strategy", "n/a"),
                    result.get("reasoning", ""),
                )
                if result.get("risk_note"):
                    logger.info("Risk note: %s", result["risk_note"])
                if _signal_callback:
                    _signal_callback(result)

        # ── Status line ───────────────────────────────────────────────────────
        if not _tui_mode:
            _print_status(cycle_start, indicator_map, last_sonnet_result, last_sonnet_call_dt)

        # ── Sleep until next cycle ─────────────────────────────────────────────
        elapsed = (_now_et() - cycle_start).total_seconds()
        sleep_for = max(0, config.FETCH_INTERVAL_SECONDS - elapsed)
        logger.debug("Cycle done in %.1fs — sleeping %.1fs", elapsed, sleep_for)
        await asyncio.sleep(sleep_for)

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    logger.info("Shutting down…")

    # Write end-of-day summaries if we're past market close.
    now_et = _now_et()
    close_h, close_m = (int(x) for x in config.MARKET_CLOSE.split(":"))
    if (now_et.hour, now_et.minute) >= (close_h, close_m) and not eod_summary_written:
        logger.info("Writing end-of-day summaries…")
        await storage.generate_session_summary(now_et.date())

    await fetcher.stop()
    await storage.close()
    logger.info("System stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # asyncio.run() already handles SIGINT; this is a belt-and-suspenders catch.
        sys.exit(0)

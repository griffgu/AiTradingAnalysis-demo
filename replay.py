"""
replay.py — Replay a past trading day and show every moment the Claude API
            would have been triggered, with the trigger reason(s).

By default, also seeds the SQLite database with candles, indicators, and
session summaries — exactly as if the live app had run that day.
Use --no-seed to skip database writes (show trigger events only).

No Anthropic API calls are made — zero cost.

Usage:
    python3 replay.py                           # replays yesterday (or last trading day)
    python3 replay.py 2025-01-01                # replays a specific date
    python3 replay.py 2025-01-01 --no-cooldown  # ignore cooldowns (shows all raw hits)
    python3 replay.py 2025-01-01 --no-seed      # show triggers only, don't write to DB
"""

import argparse
import asyncio
import os
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import config
from analysis.indicators import (
    aggregate_to_5min,
    compute_indicators,
    compute_indicators_5min,
)
from analysis.triggers import TriggerState, evaluate_triggers
from data.fetcher import SchwabFetcher, _parse_schwab_candles
from data.storage import Storage

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def _last_trading_day() -> date:
    """Return the most recent weekday (today if market has opened, else yesterday)."""
    today = datetime.now(ET).date()
    d = today
    # Step back until we land on a weekday.
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    # If today is a weekday but it's before 9:30 AM, use the previous trading day.
    if d == today:
        now_et = datetime.now(ET)
        if now_et.hour < 9 or (now_et.hour == 9 and now_et.minute < 30):
            d -= timedelta(days=1)
            while d.weekday() >= 5:
                d -= timedelta(days=1)
    return d


# ---------------------------------------------------------------------------
# Historical candle fetch (full day for a specific date)
# ---------------------------------------------------------------------------

async def _fetch_day(fetcher: SchwabFetcher, replay_date: date) -> dict[str, list[dict]]:
    """
    Fetch all 1-minute candles for every instrument on the given date.
    Uses the Schwab priceHistory endpoint with explicit startDate/endDate.
    """
    import aiohttp

    # Build epoch-millisecond boundaries for the requested date (ET midnight).
    start_dt = datetime(replay_date.year, replay_date.month, replay_date.day,
                        0, 0, 0, tzinfo=ET)
    end_dt = start_dt + timedelta(days=1)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms   = int(end_dt.timestamp() * 1000)

    token = await fetcher._token_mgr.get_token(fetcher._session)

    results: dict[str, list[dict]] = {}
    for symbol in config.INSTRUMENTS:
        params = {
            "symbol": symbol,
            "periodType": "day",
            "frequencyType": "minute",
            "frequency": 1,
            "startDate": start_ms,
            "endDate": end_ms,
            "needExtendedHoursData": "false",
        }
        headers = {"Authorization": f"Bearer {token}"}
        try:
            async with fetcher._session.get(
                "https://api.schwabapi.com/marketdata/v1/pricehistory",
                params=params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    if resp.status == 401:
                        print(f"  {symbol}: 401 Unauthorized — access token rejected")
                    elif resp.status == 403:
                        print(f"  {symbol}: 403 Forbidden — account not authorised for market data")
                    elif resp.status == 429:
                        print(f"  {symbol}: 429 Rate limited — try again in a moment")
                    else:
                        print(f"  {symbol}: ERROR {resp.status} — {body[:120]}")
                    results[symbol] = []
                    continue
                raw = await resp.json()
                candles = _parse_schwab_candles(raw, symbol)
                results[symbol] = candles
                print(f"  {symbol}: {len(candles)} candles fetched")
        except Exception as exc:
            print(f"  ERROR fetching {symbol}: {exc}")
            results[symbol] = []

    return results


# ---------------------------------------------------------------------------
# DB seeding
# ---------------------------------------------------------------------------

async def _seed_db(
    all_candles: dict[str, list[dict]],
    replay_date: date,
) -> None:
    """
    Write candles, indicator snapshots, and a session summary to SQLite —
    exactly as main.py would have done had the app run that day.
    """
    storage = Storage(config.DB_PATH)
    await storage.initialize()

    try:
        # 1. Insert all candles.
        total_candles = 0
        for sym, candles in all_candles.items():
            for candle in candles:
                await storage.insert_candle(sym, candle)
                total_candles += 1
        print(f"  Inserted {total_candles} candles")

        # 2. Walk minute-by-minute through trading hours and store indicators.
        market_open  = datetime(replay_date.year, replay_date.month, replay_date.day,
                                9, 30, tzinfo=ET)
        market_close = datetime(replay_date.year, replay_date.month, replay_date.day,
                                16, 0, tzinfo=ET)
        trading_timestamps = sorted({
            c["timestamp"]
            for candles in all_candles.values()
            for c in candles
            if market_open <= datetime.fromisoformat(c["timestamp"]) < market_close
        })

        indicator_count = 0
        for ts in trading_timestamps:
            for sym in config.INSTRUMENTS:
                window = [c for c in all_candles.get(sym, []) if c["timestamp"] <= ts]
                window = window[-config.CANDLE_LOOKBACK:]
                snap = compute_indicators(sym, window)
                if snap:
                    await storage.insert_indicator(sym, snap)
                    indicator_count += 1
        print(f"  Inserted {indicator_count} indicator snapshots")

        # 3. Generate session summary (same call main.py makes at 4 PM).
        await storage.generate_session_summary(replay_date)
        print(f"  Session summaries generated for {replay_date}")

    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Replay engine
# ---------------------------------------------------------------------------

def _replay(
    all_candles: dict[str, list[dict]],
    replay_date: date,
    use_cooldown: bool,
) -> None:
    """
    Walk through the trading day minute by minute and print every
    trigger event that would have caused a Claude API call.
    """
    # Collect all unique timestamps across all instruments, sorted.
    all_timestamps: list[str] = sorted(
        {c["timestamp"] for candles in all_candles.values() for c in candles}
    )

    if not all_timestamps:
        print("No candle data found for this date.")
        return

    # Filter to regular trading hours only.
    market_open  = datetime(replay_date.year, replay_date.month, replay_date.day,
                            9, 30, tzinfo=ET)
    market_close = datetime(replay_date.year, replay_date.month, replay_date.day,
                            16, 0, tzinfo=ET)

    trading_timestamps = [
        ts for ts in all_timestamps
        if market_open <= datetime.fromisoformat(ts) < market_close
    ]

    if not trading_timestamps:
        print("No candles within regular trading hours (09:30–16:00 ET).")
        return

    print(f"\nReplaying {replay_date}  ({len(trading_timestamps)} minute-bars)")
    print(f"Cooldown: {'enabled (%ds)' % config.SONNET_COOLDOWN_SECONDS if use_cooldown else 'DISABLED'}")
    print("─" * 70)

    state = TriggerState()
    # Disable cooldowns by setting last_call_times far in the past when requested.
    trigger_events: list[tuple[str, list[str]]] = []  # (timestamp, reasons)

    for ts in trading_timestamps:
        # Build a rolling window of candles up to and including this minute.
        candles_map: dict[str, list[dict]] = {}
        for sym, candles in all_candles.items():
            window = [c for c in candles if c["timestamp"] <= ts]
            candles_map[sym] = window[-config.CANDLE_LOOKBACK:]

        # Compute 1-min indicators.
        indicator_map = {
            sym: compute_indicators(sym, candles_map.get(sym, []))
            for sym in config.INSTRUMENTS
        }

        # Compute 5-min indicators.
        indicator_5min_map: dict[str, any] = {}
        for sym in config.INSTRUMENTS:
            candles_5min = aggregate_to_5min(candles_map.get(sym, []))
            indicator_5min_map[sym] = compute_indicators_5min(sym, candles_5min)

        # Simulate the current time as the candle's timestamp.
        sim_now = datetime.fromisoformat(ts)

        if not use_cooldown:
            # Zero out all cooldowns so every raw hit is reported.
            from datetime import timedelta as td
            for k in state.last_call_times:
                state.last_call_times[k] = sim_now - td(seconds=config.SONNET_COOLDOWN_SECONDS + 1)

        reasons, trigger_score = evaluate_triggers(
            indicator_map=indicator_map,
            candles_map=candles_map,
            state=state,
            now=sim_now,
            indicator_5min_map=indicator_5min_map,
        )

        if reasons:
            trigger_events.append((ts, reasons))
            time_str = datetime.fromisoformat(ts).strftime("%H:%M ET")
            print(f"\n  {time_str}  →  TRIGGER FIRED (score={trigger_score:.2f}, {len(reasons)} reason{'s' if len(reasons) > 1 else ''})")
            for r in reasons:
                print(f"           • {r}")

    # Summary
    print("\n" + "─" * 70)
    print(f"SUMMARY: {len(trigger_events)} Claude API call(s) would have been made")
    if trigger_events:
        print("         Times:", ", ".join(
            datetime.fromisoformat(ts).strftime("%H:%M") for ts, _ in trigger_events
        ))
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _check_schwab_env() -> bool:
    """Check Schwab credentials are present in the environment."""
    required = ["SCHWAB_API_KEY", "SCHWAB_API_SECRET", "SCHWAB_REFRESH_TOKEN"]
    missing = [v for v in required if not os.environ.get(v)]
    if missing:
        print("\nERROR: Missing Schwab credentials in .env:")
        for v in missing:
            print(f"  {v}")
        print()
        return False
    return True


async def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Replay a trading day's trigger events.")
    parser.add_argument(
        "date",
        nargs="?",
        help="Date to replay in YYYY-MM-DD format (default: last trading day)",
    )
    parser.add_argument(
        "--no-cooldown",
        action="store_true",
        help="Disable per-trigger cooldowns to show every raw hit",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Skip writing candles/indicators/summaries to the database",
    )
    args = parser.parse_args()

    if not _check_schwab_env():
        sys.exit(1)

    # Resolve replay date.
    if args.date:
        try:
            replay_date = date.fromisoformat(args.date)
        except ValueError:
            print(f"ERROR: Invalid date format '{args.date}'. Use YYYY-MM-DD.")
            sys.exit(1)
    else:
        replay_date = _last_trading_day()

    if replay_date.weekday() >= 5:
        print(f"ERROR: {replay_date} is a weekend. Please choose a weekday.")
        sys.exit(1)

    future_date = replay_date >= datetime.now(ET).date()
    if future_date:
        print(f"ERROR: {replay_date} is today or in the future. Replay requires a past trading day.")
        sys.exit(1)

    print(f"Fetching candle data for {replay_date}...")

    fetcher = SchwabFetcher()
    await fetcher.start()

    # Verify credentials before attempting the full fetch.
    try:
        await fetcher._token_mgr.get_token(fetcher._session)
    except RuntimeError as exc:
        print(f"\nERROR: {exc}\n")
        await fetcher.stop()
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: Could not authenticate with Schwab API: {exc}\n")
        await fetcher.stop()
        sys.exit(1)

    try:
        all_candles = await _fetch_day(fetcher, replay_date)
    except Exception as exc:
        print(f"\nERROR: Failed to fetch candle data: {exc}\n")
        await fetcher.stop()
        sys.exit(1)
    finally:
        await fetcher.stop()

    if not args.no_seed:
        print(f"\nSeeding database for {replay_date}...")
        await _seed_db(all_candles, replay_date)

    _replay(all_candles, replay_date, use_cooldown=not args.no_cooldown)


if __name__ == "__main__":
    asyncio.run(main())

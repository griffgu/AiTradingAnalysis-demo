"""
daily_notes.py — Generate daily trading analysis notes for any trading day.

Walks through the day's candle data, collects all trigger events, then calls
Claude for a comprehensive retrospective analysis. Saves output as a markdown
file in the notes/ directory.

Works for past dates (review) and the current date (mid-session check-in).
No database writes — purely analytical.

Usage:
    python3 daily_notes.py                    # today (or last trading day if pre-market)
    python3 daily_notes.py 2025-03-05         # specific past date
    python3 daily_notes.py --no-claude        # raw trigger data only, no API cost
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import config
from analysis.indicators import (
    aggregate_to_5min,
    compute_indicators,
    compute_indicators_5min,
    compute_weighted_composite_score,
)
from analysis.triggers import TriggerState, evaluate_triggers
from data.fetcher import SchwabFetcher, _parse_schwab_candles

ET = ZoneInfo("America/New_York")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TriggerRecord:
    """A single trigger event captured during the day walk."""
    timestamp: str
    time_str: str
    reasons: list[str]
    trigger_score: float


@dataclass
class InstrumentSummary:
    """OHLCV summary for one instrument across the analyzed period."""
    symbol: str
    open_price: float = 0.0
    high_price: float = 0.0
    low_price: float = 0.0
    close_price: float = 0.0
    total_volume: int = 0
    change_pct: float = 0.0


@dataclass
class DayWalkResult:
    """Full result of walking through a day's candle data."""
    analysis_date: date
    trigger_events: list[TriggerRecord] = field(default_factory=list)
    instrument_summaries: dict[str, InstrumentSummary] = field(default_factory=dict)
    final_composite_score: float = 0.0
    final_indicators: dict[str, Optional[dict]] = field(default_factory=dict)
    final_indicators_5min: dict[str, Optional[dict]] = field(default_factory=dict)
    is_partial: bool = False
    candle_count: int = 0
    trading_minutes: int = 0


# ---------------------------------------------------------------------------
# Date helpers (reused from replay.py pattern)
# ---------------------------------------------------------------------------

def _last_trading_day() -> date:
    """Return the most recent weekday (today if market has opened, else previous)."""
    today = datetime.now(ET).date()
    d = today
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    if d == today:
        now_et = datetime.now(ET)
        if now_et.hour < 9 or (now_et.hour == 9 and now_et.minute < 30):
            d -= timedelta(days=1)
            while d.weekday() >= 5:
                d -= timedelta(days=1)
    return d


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


# ---------------------------------------------------------------------------
# Fetch candles (mirrors replay._fetch_day)
# ---------------------------------------------------------------------------

async def _fetch_day(fetcher: SchwabFetcher, target_date: date) -> dict[str, list[dict]]:
    """Fetch all 1-minute candles for every instrument on the given date."""
    import aiohttp

    start_dt = datetime(target_date.year, target_date.month, target_date.day,
                        0, 0, 0, tzinfo=ET)
    end_dt = start_dt + timedelta(days=1)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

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
                    print(f"  {symbol}: ERROR {resp.status} — {body[:120]}")
                    results[symbol] = []
                    continue
                raw = await resp.json()
                candles = _parse_schwab_candles(raw, symbol)
                results[symbol] = candles
                print(f"  {symbol}: {len(candles)} candles")
        except Exception as exc:
            print(f"  ERROR fetching {symbol}: {exc}")
            results[symbol] = []

    return results


# ---------------------------------------------------------------------------
# Day walk engine — collects all trigger events and summaries
# ---------------------------------------------------------------------------

def _walk_and_collect(
    all_candles: dict[str, list[dict]],
    target_date: date,
) -> DayWalkResult:
    """
    Walk through the day minute-by-minute, computing indicators and collecting
    every trigger event. Cooldowns are disabled so we see the full picture.
    """
    result = DayWalkResult(analysis_date=target_date)

    # Collect all timestamps, sorted.
    all_timestamps: list[str] = sorted(
        {c["timestamp"] for candles in all_candles.values() for c in candles}
    )
    if not all_timestamps:
        return result

    # Filter to regular trading hours.
    market_open = datetime(target_date.year, target_date.month, target_date.day,
                           9, 30, tzinfo=ET)
    market_close = datetime(target_date.year, target_date.month, target_date.day,
                            16, 0, tzinfo=ET)

    trading_timestamps = [
        ts for ts in all_timestamps
        if market_open <= datetime.fromisoformat(ts) < market_close
    ]
    if not trading_timestamps:
        return result

    result.trading_minutes = len(trading_timestamps)

    # Check if partial day (last candle before 15:55 ET).
    last_ts = datetime.fromisoformat(trading_timestamps[-1])
    if last_ts < market_close - timedelta(minutes=5):
        result.is_partial = True

    # Build per-instrument OHLCV summaries.
    for sym, candles in all_candles.items():
        trading_candles = [
            c for c in candles
            if market_open <= datetime.fromisoformat(c["timestamp"]) < market_close
        ]
        if not trading_candles:
            continue
        summary = InstrumentSummary(symbol=sym)
        summary.open_price = trading_candles[0]["open"]
        summary.high_price = max(c["high"] for c in trading_candles)
        summary.low_price = min(c["low"] for c in trading_candles)
        summary.close_price = trading_candles[-1]["close"]
        summary.total_volume = sum(c["volume"] for c in trading_candles)
        if summary.open_price > 0:
            summary.change_pct = (
                (summary.close_price - summary.open_price) / summary.open_price * 100
            )
        result.instrument_summaries[sym] = summary
        result.candle_count += len(trading_candles)

    # Walk minute-by-minute, evaluate triggers with cooldowns disabled.
    state = TriggerState()

    for ts in trading_timestamps:
        candles_map: dict[str, list[dict]] = {}
        for sym, candles in all_candles.items():
            window = [c for c in candles if c["timestamp"] <= ts]
            candles_map[sym] = window[-config.CANDLE_LOOKBACK:]

        # 1-min indicators.
        indicator_map = {
            sym: compute_indicators(sym, candles_map.get(sym, []))
            for sym in config.INSTRUMENTS
        }

        # 5-min indicators.
        indicator_5min_map: dict[str, Optional[dict]] = {}
        for sym in config.INSTRUMENTS:
            candles_5min = aggregate_to_5min(candles_map.get(sym, []))
            indicator_5min_map[sym] = compute_indicators_5min(sym, candles_5min)

        sim_now = datetime.fromisoformat(ts)

        # Disable cooldowns — we want every raw trigger hit.
        for k in state.last_call_times:
            state.last_call_times[k] = sim_now - timedelta(
                seconds=config.SONNET_COOLDOWN_SECONDS + 1
            )

        reasons, trigger_score = evaluate_triggers(
            indicator_map=indicator_map,
            candles_map=candles_map,
            state=state,
            now=sim_now,
            indicator_5min_map=indicator_5min_map,
        )

        if reasons:
            time_str = sim_now.strftime("%H:%M ET")
            result.trigger_events.append(TriggerRecord(
                timestamp=ts,
                time_str=time_str,
                reasons=reasons,
                trigger_score=trigger_score,
            ))

    # Capture final state.
    if trading_timestamps:
        final_ts = trading_timestamps[-1]
        for sym in config.INSTRUMENTS:
            window = [c for c in all_candles.get(sym, []) if c["timestamp"] <= final_ts]
            window = window[-config.CANDLE_LOOKBACK:]
            result.final_indicators[sym] = compute_indicators(sym, window)
            candles_5min = aggregate_to_5min(window)
            result.final_indicators_5min[sym] = compute_indicators_5min(sym, candles_5min)

        result.final_composite_score = compute_weighted_composite_score(
            result.final_indicators,
            result.final_indicators_5min,
        )

    return result


# ---------------------------------------------------------------------------
# Claude daily review
# ---------------------------------------------------------------------------

_DAILY_REVIEW_SYSTEM_PROMPT = """\
You are an expert intraday options trading analyst. Given a day's market data,
write a concise day summary that will be loaded as context before the NEXT trading session.
Focus on what matters for tomorrow: day character, key price levels, and likely setups.

The trader buys short-term options on QQQ (primary) and large-cap tech, holding 3-30 minutes,
targeting reversals at exhaustion and momentum continuation trades.

Return a JSON object and nothing else.\
"""

_DAILY_REVIEW_REQUEST = """\

Summarize this trading day in JSON. Be brief — this feeds into tomorrow's live context.

{
  "day_character": "trending_up|trending_down|range_bound|volatile|choppy",
  "summary": "<2-3 sentences: what drove the day, any notable regime change>",
  "key_levels": {
    "QQQ": {
      "support": [<up to 3 prices that held as support today>],
      "resistance": [<up to 3 prices that acted as resistance today>]
    }
  },
  "notable_patterns": ["<up to 3 patterns, e.g. 'VWAP reclaim at 10:45 led to 1hr rally'>"],
  "next_session_bias": "bullish|bearish|neutral",
  "levels_to_watch": ["<up to 3 entries: price + one-line reason>"],
  "setups_to_watch": ["<up to 3 specific trade setups to look for next session>"]
}\
"""


def _build_daily_context(result: DayWalkResult) -> str:
    """Assemble the context payload for the daily review Claude call.
    Keeps it tight — just OHLCV, closing indicators, and trigger count.
    Claude doesn't need the full trigger timeline for a day summary.
    """
    parts: list[str] = []
    session_type = "PARTIAL" if result.is_partial else "FULL"

    parts.append(
        f"DATE: {result.analysis_date} | {session_type} session | "
        f"{result.trading_minutes} minutes | {len(result.trigger_events)} system triggers fired\n"
    )

    # ── Session OHLCV ───────────────────────────────────────────────────────
    parts.append("SESSION OHLCV:")
    parts.append(f"{'Symbol':<6} {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8} {'Chg%':>7}")
    for sym in config.INSTRUMENTS:
        s = result.instrument_summaries.get(sym)
        if not s:
            continue
        parts.append(
            f"{s.symbol:<6} {s.open_price:>8.2f} {s.high_price:>8.2f} "
            f"{s.low_price:>8.2f} {s.close_price:>8.2f} {s.change_pct:>+6.2f}%"
        )
    parts.append("")

    # ── Closing indicators (QQQ only — primary instrument) ──────────────────
    parts.append("CLOSING INDICATORS (QQQ):")
    snap = result.final_indicators.get("QQQ")
    snap_5m = result.final_indicators_5min.get("QQQ")
    if snap:
        parts.append(
            f"1m: RSI {snap['rsi']:.1f} | MACD {snap['macd_state']} | "
            f"VWAP {snap['vwap_distance_pct']:+.3f}% | BB%B {snap.get('bb_pct_b', 0):.2f} | "
            f"EMA9/21 {snap.get('ema_9_21_state', 'n/a')} | Mom {snap['momentum_slope']}"
        )
    if snap_5m:
        parts.append(
            f"5m: RSI {snap_5m['rsi']:.1f} | MACD {snap_5m['macd_state']} "
            f"({snap_5m.get('macd_trend','n/a')}) | VWAP {snap_5m['vwap_distance_pct']:+.3f}% | "
            f"EMA9/21 {snap_5m.get('ema_9_21_state','n/a')} | Mom {snap_5m['momentum_slope']}"
        )
    parts.append(f"Composite score: {result.final_composite_score:+.4f} "
                 f"(-1=strongly bearish, +1=strongly bullish)")
    parts.append("")

    return "\n".join(parts)


def _call_claude_daily_review(context: str) -> Optional[dict]:
    """
    Call Claude with the daily review prompt and return parsed JSON response.
    Returns None on any failure.
    """
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set in .env")
        return None

    client = anthropic.Anthropic(api_key=api_key)
    user_message = context + "\n\n" + _DAILY_REVIEW_REQUEST

    approx_tokens = len(user_message) // 4
    print(f"  Calling Claude (~{approx_tokens} input tokens)...")

    try:
        response = client.beta.messages.create(
            model=config.SONNET_MODEL,
            max_tokens=config.DAILY_NOTES_MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": _DAILY_REVIEW_SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_message}],
            betas=["prompt-caching-2024-07-31"],
        )
    except anthropic.AuthenticationError:
        print("ERROR: Anthropic API authentication failed — check ANTHROPIC_API_KEY")
        return None
    except anthropic.RateLimitError:
        print("ERROR: Anthropic API rate limit hit — try again shortly")
        return None
    except Exception as exc:
        print(f"ERROR: Claude API call failed: {exc}")
        return None

    raw_text = response.content[0].text if response.content else ""

    input_tok = response.usage.input_tokens if response.usage else 0
    output_tok = response.usage.output_tokens if response.usage else 0
    cache_tok = getattr(response.usage, "cache_read_input_tokens", 0)
    print(f"  Tokens: {input_tok} input ({cache_tok} cached), {output_tok} output")

    # Parse JSON — strip markdown fences if present.
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(l for l in lines if not l.strip().startswith("```")).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            print("ERROR: Failed to parse Claude response as JSON")
            return None
        try:
            data = json.loads(text[start:end])
        except json.JSONDecodeError:
            print("ERROR: Failed to parse Claude response as JSON")
            return None

    return data


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _render_markdown(result: DayWalkResult, claude_response: Optional[dict]) -> str:
    """Render the daily notes markdown from raw data + Claude summary."""
    lines: list[str] = []
    session_type = "Partial" if result.is_partial else "Full"
    now_str = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")
    n_triggers = len(result.trigger_events)

    lines.append(f"# Daily Trading Notes: {result.analysis_date}")
    lines.append(f"> Generated {now_str} | {session_type} session | "
                 f"{n_triggers} triggers | composite score {result.final_composite_score:+.4f}\n")

    # ── Claude summary ──────────────────────────────────────────────────────
    if claude_response:
        char = claude_response.get("day_character", "")
        lines.append(f"## Day Summary  _{char}_")
        lines.append(claude_response.get("summary", "_(No summary available)_"))
        lines.append("")

        if claude_response.get("notable_patterns"):
            lines.append("**Notable patterns:**")
            for p in claude_response["notable_patterns"]:
                lines.append(f"- {p}")
            lines.append("")

        # Key levels
        ql = claude_response.get("key_levels", {}).get("QQQ", {})
        if ql.get("support") or ql.get("resistance"):
            lines.append("## Key Levels  _(QQQ)_")
            if ql.get("support"):
                lines.append(f"- **Support**: {', '.join(str(x) for x in ql['support'])}")
            if ql.get("resistance"):
                lines.append(f"- **Resistance**: {', '.join(str(x) for x in ql['resistance'])}")
            lines.append("")

        # Forward context
        bias = claude_response.get("next_session_bias", "neutral")
        session_label = "Rest of session" if result.is_partial else "Next session"
        lines.append(f"## {session_label}  _bias: {bias}_")
        if claude_response.get("levels_to_watch"):
            lines.append("**Levels to watch:**")
            for l in claude_response["levels_to_watch"]:
                lines.append(f"- {l}")
            lines.append("")
        if claude_response.get("setups_to_watch"):
            lines.append("**Setups to watch:**")
            for s in claude_response["setups_to_watch"]:
                lines.append(f"- {s}")
            lines.append("")
    else:
        lines.append("## Analysis")
        lines.append("_(Run without --no-claude for AI summary)_")
        lines.append("")

    # ── Session OHLCV (raw) ─────────────────────────────────────────────────
    lines.append("## Session Overview")
    lines.append("| Symbol | Open | High | Low | Close | Change |")
    lines.append("|--------|------|------|-----|-------|--------|")
    for sym in config.INSTRUMENTS:
        s = result.instrument_summaries.get(sym)
        if not s:
            continue
        lines.append(
            f"| {s.symbol} | {s.open_price:.2f} | {s.high_price:.2f} | "
            f"{s.low_price:.2f} | {s.close_price:.2f} | {s.change_pct:+.2f}% |"
        )
    lines.append("")

    # ── Trigger timeline (raw, compact) ────────────────────────────────────
    lines.append(f"## Triggers  _({n_triggers} fired)_")
    if not result.trigger_events:
        lines.append("_(None)_")
    else:
        lines.append("| Time | Score | Signal |")
        lines.append("|------|-------|--------|")
        for evt in result.trigger_events:
            clean = [r for r in evt.reasons if not r.startswith("[trigger_score:")]
            sig = "; ".join(clean)
            if len(sig) > 100:
                sig = sig[:97] + "..."
            lines.append(f"| {evt.time_str} | {evt.trigger_score:.2f} | {sig} |")
    lines.append("")

    lines.append("---")
    lines.append("*AI Trading Analysis System*")

    return "\n".join(lines)


def _save_notes(target_date: date, markdown: str) -> Path:
    """Write the markdown notes to notes/YYYY-MM-DD.md."""
    notes_dir = Path(config.NOTES_DIR)
    notes_dir.mkdir(exist_ok=True)
    filepath = notes_dir / f"{target_date}.md"
    filepath.write_text(markdown, encoding="utf-8")
    return filepath


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Generate daily trading analysis notes with Claude review."
    )
    parser.add_argument(
        "date",
        nargs="?",
        help="Date in YYYY-MM-DD format (default: today or last trading day if pre-market)",
    )
    parser.add_argument(
        "--no-claude",
        action="store_true",
        help="Skip the Claude API call — output raw trigger summary only (no cost)",
    )
    args = parser.parse_args()

    # ── Resolve date ────────────────────────────────────────────────────────
    if args.date:
        try:
            target_date = date.fromisoformat(args.date)
        except ValueError:
            print(f"ERROR: Invalid date format '{args.date}'. Use YYYY-MM-DD.")
            sys.exit(1)
    else:
        target_date = _last_trading_day()

    if target_date.weekday() >= 5:
        print(f"ERROR: {target_date} is a weekend. Please choose a weekday.")
        sys.exit(1)

    today = datetime.now(ET).date()
    if target_date > today:
        print(f"ERROR: {target_date} is in the future.")
        sys.exit(1)

    # ── Validate credentials ────────────────────────────────────────────────
    if not _check_schwab_env():
        sys.exit(1)

    if not args.no_claude and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set in .env (use --no-claude to skip)")
        sys.exit(1)

    # ── Fetch candles ───────────────────────────────────────────────────────
    print(f"\nFetching candle data for {target_date}...")
    fetcher = SchwabFetcher()
    await fetcher.start()

    try:
        await fetcher._token_mgr.get_token(fetcher._session)
    except Exception as exc:
        print(f"\nERROR: Could not authenticate with Schwab API: {exc}\n")
        await fetcher.stop()
        sys.exit(1)

    try:
        all_candles = await _fetch_day(fetcher, target_date)
    except Exception as exc:
        print(f"\nERROR: Failed to fetch candle data: {exc}\n")
        await fetcher.stop()
        sys.exit(1)
    finally:
        await fetcher.stop()

    total_candles = sum(len(c) for c in all_candles.values())
    if total_candles == 0:
        print(f"\nNo candle data found for {target_date}. Possible holiday or market closure.")
        sys.exit(0)

    # ── Walk through the day ────────────────────────────────────────────────
    print(f"\nAnalyzing {target_date}...")
    result = _walk_and_collect(all_candles, target_date)

    session_type = "partial" if result.is_partial else "full"
    print(f"  {session_type.capitalize()} session: {result.trading_minutes} minutes, "
          f"{len(result.trigger_events)} triggers found")

    # ── Call Claude (optional) ──────────────────────────────────────────────
    claude_response: Optional[dict] = None
    if not args.no_claude:
        print(f"\nGenerating Claude analysis...")
        context = _build_daily_context(result)
        claude_response = _call_claude_daily_review(context)
        if claude_response:
            print(f"  Analysis received: {claude_response.get('day_summary', '')[:80]}...")
        else:
            print("  WARNING: Claude analysis failed — generating notes without AI insights")

    # ── Render and save ─────────────────────────────────────────────────────
    markdown = _render_markdown(result, claude_response)
    filepath = _save_notes(target_date, markdown)
    print(f"\nNotes saved to: {filepath}")

    # Print a brief summary to console.
    print(f"\n{'─' * 60}")
    print(f"  Date:      {target_date} ({session_type})")
    print(f"  Triggers:  {len(result.trigger_events)}")

    qqq = result.instrument_summaries.get("QQQ")
    if qqq:
        print(f"  QQQ:       {qqq.open_price:.2f} → {qqq.close_price:.2f} ({qqq.change_pct:+.2f}%)")

    print(f"  Score:     {result.final_composite_score:+.4f}")
    if claude_response and claude_response.get("forward_notes", {}).get("bias"):
        print(f"  Bias:      {claude_response['forward_notes']['bias']}")
    print(f"{'─' * 60}\n")


if __name__ == "__main__":
    asyncio.run(main())

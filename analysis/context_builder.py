"""
analysis/context_builder.py — Assembles the context payload sent to Claude.

The payload is a structured text string composed of eight sections:
  A) Historical session summaries (last 10 trading days)
  B) Today's session by time block
  C1) Last 20 one-minute candles for each instrument
  C2) Last 10 five-minute candles for QQQ
  D) Current indicator snapshot (dual-timeframe: 1-min and 5-min)
  E) Weighted composite pre-score
  F) Trigger reason(s)
  G) Market regime context (session phase, volatility, outcome history)

Target: under 5,000 tokens per call.
"""

import logging
from datetime import date, datetime, time
from typing import Optional
from zoneinfo import ZoneInfo

import config

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Time block definitions (ET)
# ---------------------------------------------------------------------------
_TIME_BLOCKS = [
    ("Open",        time(9, 30),  time(10, 0)),
    ("Mid-Morning", time(10, 0),  time(11, 30)),
    ("Pre-Lunch",   time(11, 30), time(13, 0)),
    ("Afternoon",   time(13, 0),  time(16, 0)),
]

_SESSION_PHASES = {
    "opening":           ("09:30–10:00", "High volatility, gap fills, wide spreads"),
    "morning_momentum":  ("10:00–11:30", "Trend establishment"),
    "midday":            ("11:30–13:00", "Low volatility, mean reversion regime"),
    "afternoon":         ("13:00–15:00", "Institutional rotation"),
    "power_hour":        ("15:00–16:00", "End-of-day positioning, often trending"),
}


def _now_et() -> datetime:
    return datetime.now(ET)


def _get_session_phase(now: datetime) -> str:
    t = now.time()
    if t < time(10, 0):
        return "opening"
    if t < time(11, 30):
        return "morning_momentum"
    if t < time(13, 0):
        return "midday"
    if t < time(15, 0):
        return "afternoon"
    return "power_hour"


# ---------------------------------------------------------------------------
# Section A — Historical session summaries
# ---------------------------------------------------------------------------

def _build_section_a(session_summaries: dict[str, list[dict]]) -> str:
    lines = ["=== A) HISTORICAL SESSION SUMMARIES (last 5 trading days) ==="]

    for instrument in config.INSTRUMENTS:
        summaries = session_summaries.get(instrument, [])
        if not summaries:
            lines.append(f"\n{instrument}: No historical data available.")
            continue

        lines.append(f"\n{instrument}:")
        lines.append("Date       | O       | H       | L       | C       | Type  | Notes")
        lines.append("-" * 80)
        for s in summaries[-5:]:
            key_levels_str = ",".join(f"{k:.2f}" for k in s.get("key_levels", [])[:3])
            lines.append(
                f"{s['date']} | "
                f"{_fmt(s.get('open'))} | "
                f"{_fmt(s.get('high'))} | "
                f"{_fmt(s.get('low'))} | "
                f"{_fmt(s.get('close'))} | "
                f"{(s.get('day_type') or 'n/a'):5} | "
                f"{(s.get('notes') or '')[:50]}"
            )
            if key_levels_str:
                lines.append(f"           Key levels: {key_levels_str}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section B — Today's session by time block
# ---------------------------------------------------------------------------

def _build_section_b(candles_map: dict[str, list[dict]]) -> str:
    lines = ["=== B) TODAY'S SESSION BY TIME BLOCK ==="]
    now = _now_et()

    qqq_candles = candles_map.get(config.PRIMARY_INSTRUMENT, [])
    if not qqq_candles:
        lines.append("No intraday candles available yet.")
        return "\n".join(lines)

    for block_name, block_start, block_end in _TIME_BLOCKS:
        block_end_dt = datetime.combine(now.date(), block_end, tzinfo=ET)
        if now < block_end_dt:
            block_label = f"{block_name} (in progress)"
        else:
            block_label = block_name

        block_candles = [
            c for c in qqq_candles
            if _candle_in_block(c["timestamp"], block_start, block_end)
        ]

        if not block_candles:
            lines.append(f"\n{block_label}: No data")
            continue

        opens  = block_candles[0]["open"]
        closes = block_candles[-1]["close"]
        highs  = max(c["high"] for c in block_candles)
        lows   = min(c["low"]  for c in block_candles)
        vols   = sum(c["volume"] for c in block_candles)

        above_count = sum(
            1 for c in block_candles if c.get("vwap") and c["close"] > c["vwap"]
        )
        vwap_rel = "above" if above_count > len(block_candles) / 2 else "below"
        direction = "up" if closes > opens else "down"

        lines.append(
            f"\n{block_label}:\n"
            f"  O:{opens:.2f} H:{highs:.2f} L:{lows:.2f} C:{closes:.2f} "
            f"Vol:{vols:,} | VWAP: {vwap_rel} | Direction: {direction}"
        )

    return "\n".join(lines)


def _candle_in_block(timestamp_str: str, block_start: time, block_end: time) -> bool:
    try:
        dt = datetime.fromisoformat(timestamp_str)
        t = dt.timetz() if dt.tzinfo else dt.time()
        t_naive = t.replace(tzinfo=None)
        return block_start <= t_naive < block_end
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Section C1 — Last 20 one-minute candles
# ---------------------------------------------------------------------------

def _build_section_c1(candles_map: dict[str, list[dict]], session_date: date) -> str:
    # Primary instrument gets full 20-candle detail; supporting instruments
    # get the last 5 — enough to read recent momentum without bloating the payload.
    _PRIMARY_CANDLES = 10
    _SUPPORTING_CANDLES = 10

    lines = [f"=== C1) RECENT ONE-MINUTE CANDLES (QQQ={_PRIMARY_CANDLES}, others={_SUPPORTING_CANDLES}) ==="]
    date_prefix = session_date.isoformat()  # "YYYY-MM-DD"

    for instrument in config.INSTRUMENTS:
        candles = candles_map.get(instrument, [])
        # Filter to the current session date so previous-day EOD candles
        # (which may linger in the candles_map) are excluded.
        session_candles = [
            c for c in candles if c.get("timestamp", "")[:10] == date_prefix
        ]
        if not session_candles:
            lines.append(f"\n{instrument}: No data")
            continue

        n = _PRIMARY_CANDLES if instrument == config.PRIMARY_INSTRUMENT else _SUPPORTING_CANDLES
        recent = session_candles[-n:]
        lines.append(f"\n{instrument}:")
        lines.append(
            "Timestamp            | Open    | High    | Low     | Close   | Volume  | VWAP%   | VolRatio"
        )
        lines.append("-" * 95)

        avg_vol = sum(c["volume"] for c in recent) / len(recent) if recent else 1

        for c in recent:
            vwap = c.get("vwap")
            vwap_pct = ((c["close"] - vwap) / vwap * 100) if vwap and vwap != 0 else 0.0
            vol_ratio = c["volume"] / avg_vol if avg_vol > 0 else 1.0
            lines.append(
                f"{c['timestamp'][:19]:19} | "
                f"{c['open']:7.2f} | "
                f"{c['high']:7.2f} | "
                f"{c['low']:7.2f} | "
                f"{c['close']:7.2f} | "
                f"{c['volume']:7,} | "
                f"{vwap_pct:+6.2f}% | "
                f"{vol_ratio:.2f}x"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section C2 — Last 10 five-minute candles (QQQ only)
# ---------------------------------------------------------------------------

def _build_section_c2(candles_5min_map: dict[str, list[dict]], session_date: date) -> str:
    lines = ["=== C2) LAST 10 FIVE-MINUTE CANDLES (QQQ) ==="]
    date_prefix = session_date.isoformat()  # "YYYY-MM-DD"

    candles = candles_5min_map.get(config.PRIMARY_INSTRUMENT, [])
    # Filter to the current session date, same reason as C1.
    session_candles = [
        c for c in candles if c.get("timestamp", "")[:10] == date_prefix
    ]
    if not session_candles:
        lines.append("No 5-min data available yet.")
        return "\n".join(lines)

    recent = session_candles[-10:]
    lines.append(
        "Timestamp            | Open    | High    | Low     | Close   | Volume    | VWAP%   | VolRatio"
    )
    lines.append("-" * 98)

    avg_vol = sum(c["volume"] for c in recent) / len(recent) if recent else 1

    for c in recent:
        vwap = c.get("vwap")
        vwap_pct = ((c["close"] - vwap) / vwap * 100) if vwap and vwap != 0 else 0.0
        vol_ratio = c["volume"] / avg_vol if avg_vol > 0 else 1.0
        lines.append(
            f"{c['timestamp'][:19]:19} | "
            f"{c['open']:7.2f} | "
            f"{c['high']:7.2f} | "
            f"{c['low']:7.2f} | "
            f"{c['close']:7.2f} | "
            f"{c['volume']:9,} | "
            f"{vwap_pct:+6.2f}% | "
            f"{vol_ratio:.2f}x"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section D — Current indicator snapshot (dual-timeframe)
# ---------------------------------------------------------------------------

def _build_section_d(
    indicator_map: dict[str, Optional[dict]],
    indicator_5min_map: Optional[dict[str, Optional[dict]]] = None,
) -> str:
    if indicator_5min_map is None:
        indicator_5min_map = {}

    lines = ["=== D) CURRENT INDICATOR SNAPSHOT ==="]
    lines.append(
        f"{'Inst':6} | {'TF':3} | {'RSI':5} | {'Zone':10} | {'MACD':13} | "
        f"{'VWAP%':7} | {'VolR':5} | {'Slope':5} | {'ATR%':5} | {'BB%B':5} | {'EMA9/21':7}"
    )
    lines.append("-" * 110)

    for instrument in config.INSTRUMENTS:
        # 1-min row
        snap = indicator_map.get(instrument)
        if snap is None:
            lines.append(f"{instrument:6} | 1m  | {'N/A':^95}")
        else:
            lines.append(
                f"{instrument:6} | 1m  | "
                f"{snap['rsi']:5.1f} | "
                f"{snap['rsi_zone']:10} | "
                f"{snap['macd_state']:13} | "
                f"{snap['vwap_distance_pct']:+7.2f}% | "
                f"{snap['volume_ratio']:5.2f} | "
                f"{snap['momentum_slope']:5} | "
                f"{snap.get('atr_pct', 0):5.3f} | "
                f"{snap.get('bb_pct_b', 0.5):5.3f} | "
                f"{snap.get('ema_9_21_state', 'n/a'):7}"
            )

        # 5-min row
        snap_5m = indicator_5min_map.get(instrument)
        if snap_5m:
            lines.append(
                f"{'':6} | 5m  | "
                f"{snap_5m['rsi']:5.1f} | "
                f"{snap_5m['rsi_zone']:10} | "
                f"{snap_5m.get('macd_trend', snap_5m['macd_state']):13} | "
                f"{snap_5m['vwap_distance_pct']:+7.2f}% | "
                f"{snap_5m['volume_ratio']:5.2f} | "
                f"{snap_5m['momentum_slope']:5} | "
                f"{snap_5m.get('atr_pct', 0):5.3f} | "
                f"{'---':>5} | "
                f"{snap_5m.get('ema_9_21_state', 'n/a'):7}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section E — Weighted composite pre-score
# ---------------------------------------------------------------------------

def _build_section_e(composite_score: float, indicator_map: dict[str, Optional[dict]]) -> str:
    lines = ["=== E) WEIGHTED COMPOSITE PRE-SCORE ==="]
    lines.append(
        f"Composite momentum score: {composite_score:+.4f}  "
        f"(range -1.0 bearish <-> +1.0 bullish)"
    )
    lines.append("")
    lines.append("Per-instrument current price:")
    for instrument in config.INSTRUMENTS:
        snap = indicator_map.get(instrument)
        price = f"{snap['current_price']:.4f}" if snap else "N/A"
        weight = config.INSTRUMENTS[instrument]["weight"]
        lines.append(f"  {instrument:6} (wt {weight:.0%}): {price}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section F — Trigger reason
# ---------------------------------------------------------------------------

def _build_section_f(trigger_reasons: list[str]) -> str:
    lines = ["=== F) TRIGGER REASON(S) ==="]
    for i, reason in enumerate(trigger_reasons, start=1):
        lines.append(f"  {i}. {reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section G — Market regime context
# ---------------------------------------------------------------------------

def _build_section_g(
    indicator_map: dict[str, Optional[dict]],
    indicator_5min_map: Optional[dict[str, Optional[dict]]] = None,
    outcome_history: Optional[list[dict]] = None,
) -> str:
    if indicator_5min_map is None:
        indicator_5min_map = {}

    # Always use wall-clock ET time for session phase — this reflects the
    # actual live market phase, not the timestamp of the most recent candle
    # (which could be from a previous day if today's data hasn't arrived yet).
    now = _now_et()
    phase = _get_session_phase(now)
    phase_info = _SESSION_PHASES.get(phase, ("", ""))

    lines = ["=== G) MARKET REGIME CONTEXT ==="]
    lines.append(f"Session phase: {phase} ({phase_info[0]}) — {phase_info[1]}")

    # ATR-based volatility classification from QQQ 5-min
    qqq_5m = indicator_5min_map.get(config.PRIMARY_INSTRUMENT)
    if qqq_5m and qqq_5m.get("atr_pct"):
        atr_pct = qqq_5m["atr_pct"]
        if atr_pct > 0.3:
            vol_regime = "EXTREME"
        elif atr_pct > 0.2:
            vol_regime = "HIGH"
        elif atr_pct > 0.1:
            vol_regime = "NORMAL"
        else:
            vol_regime = "LOW"
        lines.append(f"Volatility regime: {vol_regime} (5m ATR: {atr_pct:.3f}%)")

    # Today's character so far
    qqq_1m = indicator_map.get(config.PRIMARY_INSTRUMENT)
    if qqq_1m:
        high = qqq_1m["session_high"]
        low = qqq_1m["session_low"]
        close = qqq_1m["current_price"]
        price_range = high - low
        if price_range > 0:
            close_vs_range = abs(close - (high + low) / 2) / (price_range / 2)
            if close_vs_range > 0.6:
                day_char = "trending"
            else:
                day_char = "range-bound"
        else:
            day_char = "flat"
        lines.append(f"Today's character: {day_char} (range: {price_range:.2f})")

    # 5-min trend direction
    if qqq_5m:
        ema_state = qqq_5m.get("ema_9_21_state", "neutral")
        lines.append(f"5-min trend (EMA 9/21): {ema_state}")

    # Outcome history (feedback loop)
    if outcome_history:
        lines.append("")
        lines.append("Recent signal accuracy:")
        wins = 0
        total = 0
        for o in outcome_history[-5:]:
            ts_str = o.get("timestamp", "")[:5]
            score = o.get("direction_score", 0)
            out_5 = o.get("outcome_5min_pct")
            out_15 = o.get("outcome_15min_pct")

            if out_5 is not None:
                total += 1
                # Win = direction_score sign matches price move sign
                if (score > 0 and out_5 > 0) or (score < 0 and out_5 < 0):
                    wins += 1
                    result = "correct"
                elif score == 0:
                    result = "no-trade"
                else:
                    result = "wrong"

                out_5_str = f"{out_5:+.3f}%" if out_5 is not None else "pending"
                out_15_str = f"{out_15:+.3f}%" if out_15 is not None else "pending"
                lines.append(
                    f"  {ts_str} score={score:+d} -> 5m:{out_5_str} 15m:{out_15_str} [{result}]"
                )

        if total > 0:
            lines.append(f"  Win rate today: {wins}/{total} ({wins/total*100:.0f}%)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_context(
    *,
    session_summaries: dict[str, list[dict]],
    candles_map: dict[str, list[dict]],
    indicator_map: dict[str, Optional[dict]],
    composite_score: float,
    trigger_reasons: list[str],
    candles_5min_map: Optional[dict[str, list[dict]]] = None,
    indicator_5min_map: Optional[dict[str, Optional[dict]]] = None,
    outcome_history: Optional[list[dict]] = None,
) -> str:
    """
    Assemble and return the full context string to be sent to Claude.
    """
    if candles_5min_map is None:
        candles_5min_map = {}
    if indicator_5min_map is None:
        indicator_5min_map = {}

    # Session date (ET) used to filter C1/C2 to the current trading day only,
    # preventing previous-day EOD candles from bleeding into the payload.
    session_date = _now_et().date()

    sections = [
        _build_section_a(session_summaries),
        _build_section_b(candles_map),
        _build_section_c1(candles_map, session_date),
        _build_section_c2(candles_5min_map, session_date),
        _build_section_d(indicator_map, indicator_5min_map),
        _build_section_e(composite_score, indicator_map),
        _build_section_f(trigger_reasons),
        _build_section_g(indicator_map, indicator_5min_map, outcome_history),
    ]
    context = "\n\n".join(sections)

    approx_tokens = len(context) // 4
    logger.debug("Context assembled: ~%d tokens", approx_tokens)
    if approx_tokens > 5000:
        logger.warning(
            "Context exceeds 5000 token target (~%d tokens) — consider trimming.", approx_tokens
        )

    return context


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _fmt(value, decimals: int = 2) -> str:
    """Format a numeric value or return 'N/A'."""
    if value is None:
        return "N/A    "
    try:
        return f"{float(value):{7}.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A    "

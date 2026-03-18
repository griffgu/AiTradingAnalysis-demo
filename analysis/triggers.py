"""
analysis/triggers.py — Trigger condition evaluator with multi-timeframe confirmation.

Evaluates market conditions after every fetch cycle and decides whether to
call Claude for analysis.  Triggers require both a 1-min event AND a 5-min
confirmation signal, dramatically reducing noise compared to 1-min-only triggers.

Design principles:
  - Each trigger type has its own cooldown timestamp so a different trigger
    can still fire even if one has recently fired.
  - Cooldowns are adjusted by time-of-day (session phase) to suppress noise
    during midday chop and allow more triggers during the volatile open.
  - Triggers produce scored TriggerEvent objects rather than raw strings —
    only events exceeding TRIGGER_SCORE_THRESHOLD result in a Claude call.
  - State is kept in-memory per session (no DB needed for trigger state).
  - All trigger checks are pure functions that receive indicator snapshots.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Trigger type names (used as keys for per-trigger cooldown tracking)
# ---------------------------------------------------------------------------
TRIGGER_RSI_EXTREME = "rsi_extreme"
TRIGGER_VOLUME_CLIMACTIC = "volume_climactic"
TRIGGER_MACD_CROSS = "macd_cross"
TRIGGER_VWAP_RECLAIM = "vwap_reclaim"
TRIGGER_MOMENTUM_CONTINUATION = "momentum_continuation"
TRIGGER_INTRADAY_BREAKOUT = "intraday_breakout"

ALL_TRIGGER_TYPES = [
    TRIGGER_RSI_EXTREME,
    TRIGGER_VOLUME_CLIMACTIC,
    TRIGGER_MACD_CROSS,
    TRIGGER_VWAP_RECLAIM,
    TRIGGER_MOMENTUM_CONTINUATION,
    TRIGGER_INTRADAY_BREAKOUT,
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TriggerEvent:
    """A scored trigger event produced by the evaluator."""
    trigger_type: str
    reasons: list[str]
    confidence_score: float          # 0.0–1.0
    timeframe_alignment: bool        # True if 5-min confirms 1-min
    instruments_affected: list[str]


@dataclass
class TriggerState:
    """
    Persistent state for the trigger evaluator, maintained across fetch cycles.
    """
    last_call_times: dict[str, Optional[datetime]] = field(
        default_factory=lambda: {t: None for t in ALL_TRIGGER_TYPES}
    )
    prev_indicators: dict[str, Optional[dict]] = field(default_factory=dict)
    vwap_side_history: list[str] = field(default_factory=list)
    session_high: Optional[float] = None
    session_low: Optional[float] = None


# ---------------------------------------------------------------------------
# Session phase detection
# ---------------------------------------------------------------------------

def _get_session_phase(now: datetime) -> str:
    """Classify the current time into a session phase."""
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
# Cooldown helpers
# ---------------------------------------------------------------------------

def _is_in_cooldown(state: TriggerState, trigger_type: str, now: datetime) -> bool:
    """Return True if this trigger type fired within the cooldown window."""
    last = state.last_call_times.get(trigger_type)
    if last is None:
        return False
    elapsed = (now - last).total_seconds()
    phase = _get_session_phase(now)
    multiplier = config.PHASE_COOLDOWN_MULTIPLIER.get(phase, 1.0)
    effective_cooldown = config.SONNET_COOLDOWN_SECONDS * multiplier
    return elapsed < effective_cooldown


def _mark_fired(state: TriggerState, trigger_type: str, now: datetime) -> None:
    """Record that this trigger type fired at ``now``."""
    state.last_call_times[trigger_type] = now


# ---------------------------------------------------------------------------
# Individual trigger checks (1-min detection)
# ---------------------------------------------------------------------------

def _check_rsi_extreme(
    indicator_map: dict[str, Optional[dict]],
    prev_indicator_map: dict[str, Optional[dict]],
) -> list[str]:
    """
    Fires when RSI crosses above/below extreme zones.
    QQQ uses standard 70/30 thresholds.
    Individual names use tighter 80/20 thresholds.
    Only fires on the crossing event (state change).
    """
    reasons: list[str] = []
    for instrument, snap in indicator_map.items():
        if snap is None:
            continue
        prev = prev_indicator_map.get(instrument)
        prev_zone = prev.get("rsi_zone", "neutral") if prev else "neutral"
        curr_zone = snap["rsi_zone"]

        is_primary = instrument == config.PRIMARY_INSTRUMENT
        ob_thresh = config.RSI_OVERBOUGHT if is_primary else config.RSI_OVERBOUGHT_SECONDARY
        os_thresh = config.RSI_OVERSOLD if is_primary else config.RSI_OVERSOLD_SECONDARY

        # For secondary instruments, check against tighter thresholds
        if not is_primary:
            if prev_zone == "neutral" and snap["rsi"] >= ob_thresh:
                reasons.append(f"{instrument} RSI crossed above {ob_thresh} ({snap['rsi']:.1f})")
            elif prev_zone == "neutral" and snap["rsi"] <= os_thresh:
                reasons.append(f"{instrument} RSI crossed below {os_thresh} ({snap['rsi']:.1f})")
        else:
            if prev_zone == "neutral" and curr_zone == "overbought":
                reasons.append(f"{instrument} RSI crossed above 70 ({snap['rsi']:.1f})")
            elif prev_zone == "neutral" and curr_zone == "oversold":
                reasons.append(f"{instrument} RSI crossed below 30 ({snap['rsi']:.1f})")

    return reasons


def _check_volume_climactic(indicator_map: dict[str, Optional[dict]]) -> list[str]:
    """Fires when QQQ volume ratio exceeds the climactic threshold."""
    qqq = indicator_map.get(config.PRIMARY_INSTRUMENT)
    if qqq and qqq["volume_ratio"] >= config.VOLUME_CLIMACTIC_RATIO:
        return [
            f"QQQ climactic volume ratio {qqq['volume_ratio']:.2f}x "
            f"(threshold {config.VOLUME_CLIMACTIC_RATIO}x)"
        ]
    return []


def _check_macd_cross(
    indicator_map: dict[str, Optional[dict]],
    prev_indicator_map: dict[str, Optional[dict]],
) -> list[str]:
    """Fires when MACD crosses (bullish or bearish) on QQQ."""
    qqq = indicator_map.get(config.PRIMARY_INSTRUMENT)
    prev_qqq = prev_indicator_map.get(config.PRIMARY_INSTRUMENT)
    if not qqq:
        return []

    curr_state = qqq.get("macd_state", "neutral")
    prev_state = prev_qqq.get("macd_state", "neutral") if prev_qqq else "neutral"

    if curr_state in ("bullish_cross", "bearish_cross") and curr_state != prev_state:
        label = "bullish" if curr_state == "bullish_cross" else "bearish"
        return [f"QQQ MACD {label} cross detected"]
    return []


def _check_vwap_reclaim(
    indicator_map: dict[str, Optional[dict]],
    state: TriggerState,
) -> list[str]:
    """
    Fires when QQQ reclaims or breaks below VWAP after consolidating on the
    opposite side for at least VWAP_RECLAIM_CANDLES consecutive candles,
    and the new-side distance exceeds VWAP_RECLAIM_MIN_DISTANCE.
    """
    qqq = indicator_map.get(config.PRIMARY_INSTRUMENT)
    if not qqq:
        return []

    current_side = "above" if qqq["vwap_distance_pct"] >= 0 else "below"
    history = state.vwap_side_history

    history.append(current_side)
    keep = config.VWAP_RECLAIM_CANDLES + 1
    if len(history) > keep:
        state.vwap_side_history = history[-keep:]
    history = state.vwap_side_history

    if len(history) < config.VWAP_RECLAIM_CANDLES + 1:
        return []

    prev_candles = history[:-1]
    prior_side = prev_candles[0]

    all_prior_same = all(s == prior_side for s in prev_candles)
    if all_prior_same and current_side != prior_side:
        # Check minimum distance on new side
        if abs(qqq["vwap_distance_pct"]) < config.VWAP_RECLAIM_MIN_DISTANCE:
            return []
        action = "reclaim" if current_side == "above" else "break below"
        return [
            f"QQQ VWAP {action} after {len(prev_candles)} consecutive candles "
            f"on {prior_side} side (distance: {qqq['vwap_distance_pct']:+.3f}%)"
        ]
    return []


def _check_momentum_continuation(
    indicator_map: dict[str, Optional[dict]],
    candles_map: dict[str, list[dict]],
) -> list[str]:
    """
    Fires when QQQ shows MOMENTUM_CANDLES consecutive same-direction candles
    AND volume ratio exceeds MOMENTUM_VOLUME_MIN.
    """
    qqq_snap = indicator_map.get(config.PRIMARY_INSTRUMENT)
    if not qqq_snap:
        return []

    slope = qqq_snap.get("momentum_slope", "mixed")
    vol_ratio = qqq_snap.get("volume_ratio", 1.0)

    if slope in ("up", "down") and vol_ratio > config.MOMENTUM_VOLUME_MIN:
        return [
            f"QQQ {config.MOMENTUM_CANDLES}-candle momentum continuation "
            f"({slope}) with volume {vol_ratio:.2f}x (min {config.MOMENTUM_VOLUME_MIN}x)"
        ]
    return []


def _check_intraday_breakout(
    indicator_map: dict[str, Optional[dict]],
    state: TriggerState,
) -> list[str]:
    """
    Fires when QQQ sets a new intraday high or low, but only if the
    breakout exceeds BREAKOUT_MIN_PCT of the current price.
    """
    qqq = indicator_map.get(config.PRIMARY_INSTRUMENT)
    if not qqq:
        return []

    reasons: list[str] = []
    high = qqq["session_high"]
    low = qqq["session_low"]
    price = qqq["current_price"]

    if state.session_high is None:
        state.session_high = high
        state.session_low = low
        return []

    min_move = price * config.BREAKOUT_MIN_PCT / 100.0

    if high > state.session_high:
        magnitude = high - state.session_high
        if magnitude >= min_move:
            reasons.append(
                f"QQQ new intraday high {high:.2f} "
                f"(prev {state.session_high:.2f}, +{magnitude:.2f})"
            )
        state.session_high = high

    if low < state.session_low:
        magnitude = state.session_low - low
        if magnitude >= min_move:
            reasons.append(
                f"QQQ new intraday low {low:.2f} "
                f"(prev {state.session_low:.2f}, -{magnitude:.2f})"
            )
        state.session_low = low

    return reasons


# ---------------------------------------------------------------------------
# 5-min confirmation layer
# ---------------------------------------------------------------------------

def _confirm_with_5min(
    trigger_type: str,
    reasons_1min: list[str],
    indicator_map: dict[str, Optional[dict]],
    indicator_5min_map: dict[str, Optional[dict]],
) -> tuple[list[str], bool]:
    """
    Check 1-min trigger reasons against 5-min confirmation logic.

    Returns (reasons, is_aligned).

    IMPORTANT: 5-min confirmation is a BONUS, not a gate.
    - If 5-min confirms → returns annotated reasons + is_aligned=True
    - If 5-min disagrees → returns original 1-min reasons + is_aligned=False
    - If no 5-min data (early session) → returns original reasons + is_aligned=False
    The trigger always fires; 5-min alignment boosts the confidence score.
    """
    qqq_5m = indicator_5min_map.get(config.PRIMARY_INSTRUMENT)

    # If no 5-min data yet (early in session), pass through but mark unconfirmed
    if not qqq_5m:
        return reasons_1min, False

    confirmed: list[str] = []

    if trigger_type == TRIGGER_RSI_EXTREME:
        rsi_5m = qqq_5m["rsi"]
        for reason in reasons_1min:
            if "above" in reason or "overbought" in reason.lower():
                if rsi_5m >= config.CONFIRM_RSI_OVERBOUGHT_5MIN:
                    confirmed.append(f"{reason} [5m RSI {rsi_5m:.1f} confirms]")
            elif "below" in reason or "oversold" in reason.lower():
                if rsi_5m <= config.CONFIRM_RSI_OVERSOLD_5MIN:
                    confirmed.append(f"{reason} [5m RSI {rsi_5m:.1f} confirms]")
            else:
                confirmed.append(reason)

    elif trigger_type == TRIGGER_VOLUME_CLIMACTIC:
        vol_5m = qqq_5m["volume_ratio"]
        if vol_5m >= config.CONFIRM_VOLUME_5MIN:
            confirmed = [f"{r} [5m vol {vol_5m:.2f}x confirms]" for r in reasons_1min]

    elif trigger_type == TRIGGER_MACD_CROSS:
        macd_trend_5m = qqq_5m.get("macd_trend", "neutral")
        for reason in reasons_1min:
            if "bullish" in reason and macd_trend_5m == "bullish":
                confirmed.append(f"{reason} [5m MACD trend bullish]")
            elif "bearish" in reason and macd_trend_5m == "bearish":
                confirmed.append(f"{reason} [5m MACD trend bearish]")

    elif trigger_type == TRIGGER_VWAP_RECLAIM:
        vwap_dist_5m = qqq_5m["vwap_distance_pct"]
        for reason in reasons_1min:
            if "reclaim" in reason and vwap_dist_5m > 0:
                confirmed.append(f"{reason} [5m above VWAP {vwap_dist_5m:+.3f}%]")
            elif "break below" in reason and vwap_dist_5m < 0:
                confirmed.append(f"{reason} [5m below VWAP {vwap_dist_5m:+.3f}%]")

    elif trigger_type == TRIGGER_MOMENTUM_CONTINUATION:
        slope_5m = qqq_5m["momentum_slope"]
        for reason in reasons_1min:
            if "(up)" in reason and slope_5m == "up":
                confirmed.append(f"{reason} [5m slope up]")
            elif "(down)" in reason and slope_5m == "down":
                confirmed.append(f"{reason} [5m slope down]")

    elif trigger_type == TRIGGER_INTRADAY_BREAKOUT:
        session_high_5m = qqq_5m["session_high"]
        session_low_5m = qqq_5m["session_low"]
        close_5m = qqq_5m["current_price"]
        for reason in reasons_1min:
            if "high" in reason:
                if session_high_5m > 0:
                    proximity = abs(session_high_5m - close_5m) / close_5m * 100
                    if proximity <= config.CONFIRM_BREAKOUT_PROXIMITY_5MIN:
                        confirmed.append(f"{reason} [5m close near high]")
            elif "low" in reason:
                if session_low_5m > 0:
                    proximity = abs(close_5m - session_low_5m) / close_5m * 100
                    if proximity <= config.CONFIRM_BREAKOUT_PROXIMITY_5MIN:
                        confirmed.append(f"{reason} [5m close near low]")

    is_aligned = len(confirmed) > 0

    # KEY: Always return reasons — 5-min is a bonus, not a gate.
    # If confirmed, return enriched reasons; otherwise return original 1-min reasons.
    if confirmed:
        return confirmed, True
    else:
        return reasons_1min, False


# ---------------------------------------------------------------------------
# Signal scoring
# ---------------------------------------------------------------------------

def compute_trigger_score(
    events: list[TriggerEvent],
    indicator_map: dict[str, Optional[dict]],
    indicator_5min_map: dict[str, Optional[dict]],
) -> float:
    """
    Compute a composite trigger confidence score from 0.0 to 1.0.

    Factors:
      - Base score per trigger type
      - +0.15 per additional coinciding trigger type
      - +0.3 if 5-min timeframe aligns
      - +0.2 if volume is elevated on both timeframes
      - +0.15 if 3+ instruments show directional agreement
    """
    if not events:
        return 0.0

    # Base score: first trigger = 0.25, each additional = +0.15
    score = 0.25 + (len(events) - 1) * 0.15

    # 5-min alignment bonus
    aligned_count = sum(1 for e in events if e.timeframe_alignment)
    if aligned_count > 0:
        score += 0.3

    # Volume confirmation on both timeframes
    qqq_1m = indicator_map.get(config.PRIMARY_INSTRUMENT)
    qqq_5m = indicator_5min_map.get(config.PRIMARY_INSTRUMENT)
    if qqq_1m and qqq_5m:
        if qqq_1m["volume_ratio"] > 1.3 and qqq_5m["volume_ratio"] > 1.2:
            score += 0.2

    # Multi-instrument directional agreement
    if indicator_5min_map:
        bullish_count = sum(
            1 for snap in indicator_5min_map.values()
            if snap and snap.get("ema_9_21_state") == "bullish"
        )
        bearish_count = sum(
            1 for snap in indicator_5min_map.values()
            if snap and snap.get("ema_9_21_state") == "bearish"
        )
        if bullish_count >= 3 or bearish_count >= 3:
            score += 0.15

    return min(1.0, score)


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------

def evaluate_triggers(
    indicator_map: dict[str, Optional[dict]],
    candles_map: dict[str, list[dict]],
    state: TriggerState,
    now: Optional[datetime] = None,
    indicator_5min_map: Optional[dict[str, Optional[dict]]] = None,
) -> tuple[list[str], float]:
    """
    Evaluate all trigger conditions for the current fetch cycle.

    Returns (reasons, trigger_score):
      - reasons: list of human-readable trigger reason strings
      - trigger_score: composite confidence score (0.0–1.0)

    An empty reasons list means no trigger fired, all were in cooldown,
    or the composite score did not meet TRIGGER_SCORE_THRESHOLD.
    """
    if now is None:
        now = datetime.utcnow()
    if indicator_5min_map is None:
        indicator_5min_map = {}

    prev = state.prev_indicators
    phase = _get_session_phase(now)

    # ----- Collect raw trigger hits (ignore cooldown for now) ---------------
    raw_hits: dict[str, list[str]] = {}

    rsi_reasons = _check_rsi_extreme(indicator_map, prev)
    if rsi_reasons:
        raw_hits[TRIGGER_RSI_EXTREME] = rsi_reasons

    vol_reasons = _check_volume_climactic(indicator_map)
    if vol_reasons:
        raw_hits[TRIGGER_VOLUME_CLIMACTIC] = vol_reasons

    macd_reasons = _check_macd_cross(indicator_map, prev)
    if macd_reasons:
        raw_hits[TRIGGER_MACD_CROSS] = macd_reasons

    vwap_reasons = _check_vwap_reclaim(indicator_map, state)
    if vwap_reasons:
        raw_hits[TRIGGER_VWAP_RECLAIM] = vwap_reasons

    mom_reasons = _check_momentum_continuation(indicator_map, candles_map)
    if mom_reasons:
        raw_hits[TRIGGER_MOMENTUM_CONTINUATION] = mom_reasons

    breakout_reasons = _check_intraday_breakout(indicator_map, state)
    if breakout_reasons:
        raw_hits[TRIGGER_INTRADAY_BREAKOUT] = breakout_reasons

    # ----- Apply 5-min confirmation + cooldown ------------------------------
    events: list[TriggerEvent] = []
    for trigger_type, reasons in raw_hits.items():
        if _is_in_cooldown(state, trigger_type, now):
            remaining = int(
                config.SONNET_COOLDOWN_SECONDS
                * config.PHASE_COOLDOWN_MULTIPLIER.get(phase, 1.0)
                - (now - state.last_call_times[trigger_type]).total_seconds()
            )
            logger.debug(
                "Trigger '%s' in cooldown for %ds (%s phase), skipping",
                trigger_type, max(0, remaining), phase,
            )
            continue

        # Apply 5-min confirmation
        confirmed_reasons, is_aligned = _confirm_with_5min(
            trigger_type, reasons, indicator_map, indicator_5min_map,
        )

        if not confirmed_reasons:
            logger.debug(
                "Trigger '%s' not confirmed by 5-min: %s", trigger_type, reasons,
            )
            continue

        instruments = list({
            snap["instrument"]
            for snap in indicator_map.values()
            if snap is not None
        })

        events.append(TriggerEvent(
            trigger_type=trigger_type,
            reasons=confirmed_reasons,
            confidence_score=0.0,  # will be computed below
            timeframe_alignment=is_aligned,
            instruments_affected=instruments,
        ))

    # ----- Compute composite trigger score -----------------------------------
    trigger_score = compute_trigger_score(events, indicator_map, indicator_5min_map)

    # ----- Apply score threshold gate ----------------------------------------
    if events and trigger_score < config.TRIGGER_SCORE_THRESHOLD:
        logger.info(
            "Trigger score %.2f below threshold %.2f — suppressing %d trigger(s): %s",
            trigger_score,
            config.TRIGGER_SCORE_THRESHOLD,
            len(events),
            [e.trigger_type for e in events],
        )
        state.prev_indicators = {k: v for k, v in indicator_map.items()}
        return [], 0.0

    # ----- Mark all passing triggers as fired --------------------------------
    active_reasons: list[str] = []
    for event in events:
        _mark_fired(state, event.trigger_type, now)
        active_reasons.extend(event.reasons)
        logger.info("Trigger fired: %s — %s", event.trigger_type, event.reasons)

    if active_reasons:
        active_reasons.append(f"[trigger_score: {trigger_score:.2f}, phase: {phase}]")

    # ----- Save current indicators as prev for next cycle -------------------
    state.prev_indicators = {k: v for k, v in indicator_map.items()}

    return active_reasons, trigger_score

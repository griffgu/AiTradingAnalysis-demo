"""
analysis/indicators.py — Technical indicator computation.

Uses pandas + pandas-ta to compute RSI, MACD, VWAP distance, volume ratio,
momentum slope, and session high/low proximity for each instrument.

All functions operate on a list of candle dicts (oldest → newest) and return
a structured snapshot dict that is consumed by the trigger evaluator and
context builder.
"""

import logging
from typing import Optional

import pandas as pd

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Native indicator calculations (no external TA library required)
# ---------------------------------------------------------------------------

def _calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _calc_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — measures volatility."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()


def _calc_bollinger(
    close: pd.Series, period: int = 20, std_dev: float = 2.0
) -> tuple[float, float, float, float]:
    """
    Bollinger Bands.

    Returns (upper, lower, pct_b, bandwidth) for the most recent value.
    pct_b: 0 = at lower band, 1 = at upper band.  Outside 0–1 = band breach.
    bandwidth: (upper - lower) / sma * 100 — measures squeeze.
    """
    sma = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std

    upper_val = float(upper.iloc[-1])
    lower_val = float(lower.iloc[-1])
    sma_val = float(sma.iloc[-1])
    close_val = float(close.iloc[-1])

    band_range = upper_val - lower_val
    pct_b = (close_val - lower_val) / band_range if band_range != 0 else 0.5
    bandwidth = (band_range / sma_val * 100) if sma_val != 0 else 0.0

    return upper_val, lower_val, pct_b, bandwidth


def _ema_crossover_state(close: pd.Series, fast: int = 9, slow: int = 21) -> str:
    """Return 'bullish' if fast EMA > slow EMA, else 'bearish'."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
        return "bullish"
    return "bearish"


# ---------------------------------------------------------------------------
# 5-min candle aggregation
# ---------------------------------------------------------------------------

def aggregate_to_5min(candles_1min: list[dict]) -> list[dict]:
    """
    Aggregate 1-min candles into 5-min bars.

    Groups by 5-minute boundary (9:30, 9:35, 9:40, …).
    Each 5-min bar uses the first candle's timestamp as its timestamp.
    Incomplete (current) 5-min bars are included.
    """
    if not candles_1min:
        return []

    from datetime import datetime as _dt

    buckets: dict[int, list[dict]] = {}
    for c in candles_1min:
        try:
            dt = _dt.fromisoformat(c["timestamp"])
        except (ValueError, KeyError):
            continue
        minute_of_day = dt.hour * 60 + dt.minute
        # 570 = 9:30 AM in minutes from midnight
        bucket_key = (minute_of_day - 570) // 5
        buckets.setdefault(bucket_key, []).append(c)

    bars: list[dict] = []
    for key in sorted(buckets):
        group = buckets[key]
        # Sort within bucket by timestamp to ensure correct order
        group.sort(key=lambda x: x["timestamp"])
        bar = {
            "timestamp": group[0]["timestamp"],
            "open": group[0]["open"],
            "high": max(c["high"] for c in group),
            "low": min(c["low"] for c in group),
            "close": group[-1]["close"],
            "volume": sum(c["volume"] for c in group),
        }
        # VWAP: volume-weighted average of per-candle VWAPs
        vwap_vals = [
            (c["vwap"], c["volume"])
            for c in group
            if c.get("vwap") is not None and c["volume"] > 0
        ]
        if vwap_vals:
            total_vol = sum(v for _, v in vwap_vals)
            bar["vwap"] = (
                sum(vw * v for vw, v in vwap_vals) / total_vol
                if total_vol > 0
                else vwap_vals[-1][0]
            )
        else:
            bar["vwap"] = None
        bars.append(bar)

    return bars


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _candles_to_df(candles: list[dict]) -> pd.DataFrame:
    """Convert a list of candle dicts to a pandas DataFrame with correct dtypes."""
    df = pd.DataFrame(candles)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df


def _rsi_zone(rsi: float) -> str:
    """Return 'overbought', 'oversold', or 'neutral' based on RSI value."""
    if rsi >= config.RSI_OVERBOUGHT:
        return "overbought"
    if rsi <= config.RSI_OVERSOLD:
        return "oversold"
    return "neutral"


def _macd_state(macd_line: float, signal_line: float, prev_macd: float, prev_signal: float) -> str:
    """
    Classify the MACD state by detecting crossovers.

    A bullish cross occurs when MACD crosses above signal.
    A bearish cross occurs when MACD crosses below signal.
    Otherwise neutral.
    """
    was_above = prev_macd > prev_signal
    is_above = macd_line > signal_line
    if not was_above and is_above:
        return "bullish_cross"
    if was_above and not is_above:
        return "bearish_cross"
    return "neutral"


def _momentum_slope(candles: list[dict], n: int = 3) -> str:
    """
    Evaluate the direction of the last ``n`` consecutive candles.
    Returns 'up', 'down', or 'mixed'.
    """
    if len(candles) < n:
        return "mixed"
    recent = candles[-n:]
    directions = [
        "up" if c["close"] > c["open"] else "down"
        for c in recent
    ]
    if all(d == "up" for d in directions):
        return "up"
    if all(d == "down" for d in directions):
        return "down"
    return "mixed"


# ---------------------------------------------------------------------------
# Main computation function
# ---------------------------------------------------------------------------

def compute_indicators(instrument: str, candles: list[dict]) -> Optional[dict]:
    """
    Compute all technical indicators for a single instrument.

    Parameters
    ----------
    instrument : str
        Ticker symbol (e.g. 'QQQ').
    candles : list[dict]
        At least ``config.CANDLE_MIN_FOR_INDICATORS`` candles in chronological order.

    Returns
    -------
    dict with the following keys, or None if there are insufficient candles:
      - timestamp      : ISO timestamp of the most recent candle
      - rsi            : float (last RSI-14 value)
      - rsi_zone       : 'overbought' | 'oversold' | 'neutral'
      - macd_state     : 'bullish_cross' | 'bearish_cross' | 'neutral'
      - vwap_distance_pct : float — (close - vwap) / vwap * 100
      - volume_ratio   : float — current candle volume vs 20-candle avg
      - momentum_slope : 'up' | 'down' | 'mixed'
      - session_high   : float
      - session_low    : float
      - session_high_proximity_pct : float — how close close is to session high
      - session_low_proximity_pct  : float — how close close is to session low
      - current_price  : float
    """
    if len(candles) < config.CANDLE_MIN_FOR_INDICATORS:
        logger.debug(
            "%s: only %d candles, need %d — skipping indicators",
            instrument, len(candles), config.CANDLE_MIN_FOR_INDICATORS,
        )
        return None

    try:
        df = _candles_to_df(candles)
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) >= 2 else last

        # ── RSI (14) ────────────────────────────────────────────────────────
        rsi_series = _calc_rsi(df["close"], length=14)
        rsi_val = float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0

        # ── MACD ────────────────────────────────────────────────────────────
        macd_line, signal_line = _calc_macd(df["close"])
        if len(macd_line) >= 2:
            macd_now = float(macd_line.iloc[-1])
            signal_now = float(signal_line.iloc[-1])
            macd_prev = float(macd_line.iloc[-2])
            signal_prev = float(signal_line.iloc[-2])
            macd_st = _macd_state(macd_now, signal_now, macd_prev, signal_prev)
        else:
            macd_st = "neutral"

        # ── VWAP distance ────────────────────────────────────────────────────
        # Use the pre-computed VWAP from the fetcher if present; otherwise fallback.
        current_close = float(last["close"])
        vwap = float(last["vwap"]) if pd.notna(last.get("vwap")) else current_close
        vwap_distance_pct = ((current_close - vwap) / vwap * 100) if vwap != 0 else 0.0

        # ── Volume ratio ─────────────────────────────────────────────────────
        # Current candle volume divided by the 20-candle average.
        vol_window = min(20, len(df))
        avg_volume = df["volume"].iloc[-vol_window:].mean()
        current_volume = float(last["volume"])
        volume_ratio = (current_volume / avg_volume) if avg_volume > 0 else 1.0

        # ── Momentum slope ───────────────────────────────────────────────────
        mom_slope = _momentum_slope(candles, n=config.MOMENTUM_CANDLES)

        # ── Session high / low proximity ─────────────────────────────────────
        session_high = float(df["high"].max())
        session_low = float(df["low"].min())
        price_range = session_high - session_low if session_high != session_low else 1.0
        high_proximity_pct = ((session_high - current_close) / price_range * 100)
        low_proximity_pct = ((current_close - session_low) / price_range * 100)

        # ── ATR (volatility context) ─────────────────────────────────────────
        atr_series = _calc_atr(df, period=14)
        atr_val = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0
        atr_pct = (atr_val / current_close * 100) if current_close != 0 else 0.0

        # ── Bollinger Bands (mean reversion measurement) ─────────────────────
        if len(df) >= 20:
            bb_upper, bb_lower, bb_pct_b, bb_bandwidth = _calc_bollinger(df["close"])
        else:
            bb_upper, bb_lower, bb_pct_b, bb_bandwidth = 0.0, 0.0, 0.5, 0.0

        # ── EMA 9/21 crossover state ─────────────────────────────────────────
        ema_9_21_state = _ema_crossover_state(df["close"]) if len(df) >= 21 else "neutral"

        return {
            "instrument": instrument,
            "timestamp": df.index[-1].isoformat(),
            "rsi": round(rsi_val, 2),
            "rsi_zone": _rsi_zone(rsi_val),
            "macd_state": macd_st,
            "vwap": round(vwap, 4),
            "vwap_distance_pct": round(vwap_distance_pct, 3),
            "volume_ratio": round(volume_ratio, 3),
            "momentum_slope": mom_slope,
            "session_high": round(session_high, 4),
            "session_low": round(session_low, 4),
            "session_high_proximity_pct": round(high_proximity_pct, 2),
            "session_low_proximity_pct": round(low_proximity_pct, 2),
            "current_price": round(current_close, 4),
            "atr": round(atr_val, 4),
            "atr_pct": round(atr_pct, 3),
            "bb_pct_b": round(bb_pct_b, 3),
            "bb_bandwidth": round(bb_bandwidth, 3),
            "ema_9_21_state": ema_9_21_state,
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("Indicator computation failed for %s: %s", instrument, exc, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# 5-min indicator computation
# ---------------------------------------------------------------------------

def compute_indicators_5min(instrument: str, candles_5min: list[dict]) -> Optional[dict]:
    """
    Compute technical indicators on 5-minute bars for a single instrument.

    Returns a snapshot dict similar to ``compute_indicators`` but keyed for the
    5-min timeframe, or None if there are insufficient bars.
    """
    min_bars = 5  # Need at least 5 bars (~25 min from open → available ~9:55 AM)
    if len(candles_5min) < min_bars:
        logger.debug(
            "%s 5min: only %d bars, need %d — skipping",
            instrument, len(candles_5min), min_bars,
        )
        return None

    try:
        df = _candles_to_df(candles_5min)
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) >= 2 else last

        # ── RSI on 5-min (adaptive period: use full RSI-14 when enough bars,
        #    shorter period early in session so we get usable values sooner) ──
        rsi_period = min(14, max(2, len(df) - 1))
        rsi_series = _calc_rsi(df["close"], length=rsi_period)
        rsi_val = float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0

        # ── MACD on 5-min ─────────────────────────────────────────────────
        macd_line, signal_line = _calc_macd(df["close"])
        if len(macd_line) >= 2:
            macd_now = float(macd_line.iloc[-1])
            signal_now = float(signal_line.iloc[-1])
            macd_prev = float(macd_line.iloc[-2])
            signal_prev = float(signal_line.iloc[-2])
            macd_st = _macd_state(macd_now, signal_now, macd_prev, signal_prev)
            # Also track directional trend (not just crosses)
            macd_trend = "bullish" if macd_now > signal_now else "bearish"
        else:
            macd_st = "neutral"
            macd_trend = "neutral"

        # ── VWAP distance ─────────────────────────────────────────────────
        current_close = float(last["close"])
        vwap = float(last["vwap"]) if pd.notna(last.get("vwap")) else current_close
        vwap_distance_pct = ((current_close - vwap) / vwap * 100) if vwap != 0 else 0.0

        # ── Volume ratio ──────────────────────────────────────────────────
        vol_window = min(20, len(df))
        avg_volume = df["volume"].iloc[-vol_window:].mean()
        current_volume = float(last["volume"])
        volume_ratio = (current_volume / avg_volume) if avg_volume > 0 else 1.0

        # ── Momentum slope (3 five-min candles = 15 min of trend) ─────────
        mom_slope = _momentum_slope(candles_5min, n=3)

        # ── EMA 9/21 trend ────────────────────────────────────────────────
        ema_state = _ema_crossover_state(df["close"]) if len(df) >= 21 else "neutral"

        # ── ATR on 5-min ──────────────────────────────────────────────────
        atr_series = _calc_atr(df, period=14)
        atr_val = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0
        atr_pct = (atr_val / current_close * 100) if current_close != 0 else 0.0

        # ── Session high/low from 5-min bars ──────────────────────────────
        session_high = float(df["high"].max())
        session_low = float(df["low"].min())

        return {
            "instrument": instrument,
            "timeframe": "5min",
            "timestamp": df.index[-1].isoformat(),
            "rsi": round(rsi_val, 2),
            "rsi_zone": _rsi_zone(rsi_val),
            "macd_state": macd_st,
            "macd_trend": macd_trend,
            "vwap_distance_pct": round(vwap_distance_pct, 3),
            "volume_ratio": round(volume_ratio, 3),
            "momentum_slope": mom_slope,
            "ema_9_21_state": ema_state,
            "atr": round(atr_val, 4),
            "atr_pct": round(atr_pct, 3),
            "session_high": round(session_high, 4),
            "session_low": round(session_low, 4),
            "current_price": round(current_close, 4),
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("5-min indicator computation failed for %s: %s", instrument, exc, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Composite momentum score
# ---------------------------------------------------------------------------

def compute_weighted_composite_score(
    indicator_map: dict[str, Optional[dict]],
    indicator_5min_map: Optional[dict[str, Optional[dict]]] = None,
) -> float:
    """
    Compute a single weighted composite momentum score across all instruments,
    ranging from -1.0 (strongly bearish) to +1.0 (strongly bullish).

    When 5-min indicators are available, the score blends both timeframes
    with higher weight on 5-min (represents more meaningful trend direction).

    Components per instrument (1-min, 40% weight):
      - RSI: normalised to [-1, +1]
      - Momentum slope: ±0.3
      - Bollinger %B: normalised to [-0.3, +0.3]
      - VWAP distance: capped ±0.2

    Components per instrument (5-min, 60% weight):
      - RSI: normalised to [-1, +1]
      - EMA 9/21 state: ±0.5
      - MACD trend: ±0.4
      - Momentum slope: ±0.3
    """
    if indicator_5min_map is None:
        indicator_5min_map = {}

    total_weight = 0.0
    weighted_sum = 0.0

    for instrument, snap in indicator_map.items():
        if snap is None:
            continue

        weight = config.INSTRUMENTS[instrument]["weight"]
        snap_5m = indicator_5min_map.get(instrument)

        # ── 1-min components ──────────────────────────────────────────────
        rsi_score_1m = (snap["rsi"] - 50.0) / 50.0

        slope_score_1m = {"up": 0.3, "down": -0.3, "mixed": 0.0}.get(
            snap["momentum_slope"], 0.0
        )

        # Bollinger %B: 0.5 = neutral, >1 = extremely bullish, <0 = extremely bearish
        bb_score = max(-0.3, min(0.3, (snap.get("bb_pct_b", 0.5) - 0.5) * 0.6))

        vwap_score = max(-0.2, min(0.2, snap["vwap_distance_pct"] / 10.0))

        score_1m = (rsi_score_1m + slope_score_1m + bb_score + vwap_score) / 4.0

        # ── 5-min components (if available) ───────────────────────────────
        if snap_5m:
            rsi_score_5m = (snap_5m["rsi"] - 50.0) / 50.0

            ema_score = {"bullish": 0.5, "bearish": -0.5, "neutral": 0.0}.get(
                snap_5m.get("ema_9_21_state", "neutral"), 0.0
            )

            macd_trend_score = {"bullish": 0.4, "bearish": -0.4, "neutral": 0.0}.get(
                snap_5m.get("macd_trend", "neutral"), 0.0
            )

            slope_score_5m = {"up": 0.3, "down": -0.3, "mixed": 0.0}.get(
                snap_5m["momentum_slope"], 0.0
            )

            score_5m = (rsi_score_5m + ema_score + macd_trend_score + slope_score_5m) / 4.0

            # Blend: 40% 1-min, 60% 5-min
            instrument_score = score_1m * 0.4 + score_5m * 0.6
        else:
            instrument_score = score_1m

        instrument_score = max(-1.0, min(1.0, instrument_score))
        weighted_sum += instrument_score * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0

    raw = weighted_sum / total_weight
    return round(max(-1.0, min(1.0, raw)), 4)

"""
config.py — Central configuration for the trading analysis system.
All instrument weights, model settings, timing, and feature flags live here.
"""

from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Instrument universe
# ---------------------------------------------------------------------------
INSTRUMENTS = {
    "QQQ":  {"weight": 0.40},
    "NVDA": {"weight": 0.1},
    "AAPL": {"weight": 0.1},
    "MSFT": {"weight": 0.1},
    "META": {"weight": 0.1},
    "GOOGL": {"weight": 0.1},
    "AMZN": {"weight": 0.1},
}

PRIMARY_INSTRUMENT = "QQQ"

# ---------------------------------------------------------------------------
# Anthropic / Claude settings
# ---------------------------------------------------------------------------
SONNET_MODEL = "claude-sonnet-4-6"
SONNET_MAX_TOKENS = 500

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
FETCH_INTERVAL_SECONDS = 30        # How often the data fetch loop runs
SONNET_COOLDOWN_SECONDS = 120      # Minimum seconds between Sonnet API calls (per trigger type)

MARKET_OPEN = "09:30"
MARKET_CLOSE = "16:00"
TIMEZONE = "America/New_York"
TZ = ZoneInfo(TIMEZONE)

# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------
HISTORICAL_DAYS = 10       # Session summaries to load at startup
CANDLE_LOOKBACK = 260      # 1-min candles to keep in memory (full session ~390)
CANDLE_MIN_FOR_INDICATORS = 35  # Min 1-min candles needed for indicators (MACD needs ~35)
CANDLE_LOOKBACK_5MIN = 50  # 5-min bars for indicator computation

# Trigger thresholds — 1-min
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
RSI_OVERBOUGHT_SECONDARY = 75     # Tighter RSI threshold for individual names
RSI_OVERSOLD_SECONDARY = 25       # (QQQ uses RSI_OVERBOUGHT/RSI_OVERSOLD)
VOLUME_CLIMACTIC_RATIO = 2.0      # Volume ratio threshold for climactic signal
VWAP_RECLAIM_CANDLES = 3           # Candles on one side of VWAP before reclaim counts
VWAP_RECLAIM_MIN_DISTANCE = 0.02   # Min VWAP distance % on new side for reclaim to count
MOMENTUM_CANDLES = 3               # Consecutive same-direction candles for momentum trigger
MOMENTUM_VOLUME_MIN = 1.5          # Min volume ratio for momentum trigger
BREAKOUT_MIN_PCT = 0.12            # Min breakout magnitude as % of price

# 5-min confirmation thresholds
CONFIRM_RSI_OVERBOUGHT_5MIN = 55  # 5-min RSI must exceed this to confirm 1-min overbought
CONFIRM_RSI_OVERSOLD_5MIN = 45    # 5-min RSI must be below this to confirm 1-min oversold
CONFIRM_VOLUME_5MIN = 1.2         # 5-min volume ratio to confirm 1-min climactic volume
CONFIRM_BREAKOUT_PROXIMITY_5MIN = 0.15  # 5-min close within this % of session extreme

# Signal scoring
TRIGGER_SCORE_THRESHOLD = 0.35    # Min composite score to call Claude

# Session phase cooldown multipliers
PHASE_COOLDOWN_MULTIPLIER = {
    "opening": 0.5,               # 60s effective — volatile open, more triggers ok
    "morning_momentum": 1.0,
    "midday": 1.5,                # 180s effective — moderate midday suppression
    "afternoon": 1.0,
    "power_hour": 0.75,
}

# ---------------------------------------------------------------------------
# Database / storage paths
# ---------------------------------------------------------------------------
DB_PATH = "db/trading.db"
LOG_DIR = "logs"
NOTES_DIR = "notes"

# Daily notes settings
DAILY_NOTES_MAX_TOKENS = 4096  # Enough for full daily review JSON

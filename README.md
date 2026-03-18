# AI-Assisted Trading Analysis System

A Python-based async system that monitors QQQ and large-cap tech stocks in real time, computes technical indicators, and calls **Claude** under specific market conditions to generate structured buy/sell signal analysis.

> **Analysis only — no orders are ever placed.**

---

## Features

- Real-time 1-minute OHLCV candle fetching via the Charles Schwab API (OAuth2, auto-refreshing)
- Technical indicator computation (RSI, MACD, VWAP, volume ratio, momentum, session highs/lows)
- Multi-timeframe analysis (1-min triggers + 5-min confirmation scoring)
- Configurable trigger conditions that decide *when* to call Claude
- Per-trigger cooldowns to prevent redundant analysis
- Prompt-cached system prompt to reduce Claude API costs
- SQLite storage for candles, indicators, session summaries, and Claude call records
- Auto-generated end-of-day session summaries
- Replay mode to audit past trading days without any API calls

---

**Textual TUI** (`tui.py`) 
- full-screen terminal UI showing the two most recent Claude signals side-by-side with color-coded direction, score, and reasoning; all signals persisted to `logs/signals_YYYY-MM-DD.jsonl`
- macOS `launchd` plist for autostart on login

---

## Project Structure

```
AiTradingAnalysis/
├── main.py              # Async orchestrator — run this
├── tui.py               # Textual TUI wrapper (run instead of main.py for full UI)
├── replay.py            # Replay past trading days to audit trigger events
├── config.py            # All tunable settings
├── .env.example         # Credentials template
├── requirements.txt
├── launchd/             # macOS autostart config
├── data/
│   ├── fetcher.py       # Schwab API fetcher + OAuth2 token manager
│   └── storage.py       # SQLite interface
├── analysis/
│   ├── indicators.py    # Indicator computation
│   ├── triggers.py      # Trigger condition evaluator
│   ├── context_builder.py
│   └── sonnet_analyzer.py
├── logs/                # Log files + signals_YYYY-MM-DD.jsonl (auto-created)
└── db/                  # SQLite database (auto-created)
```

---

## Prerequisites

- Python 3.11+
- A [Charles Schwab Developer](https://developer.schwab.com) account with a registered app
- An [Anthropic API key](https://console.anthropic.com)
- macOS (for launchd autostart; the core system runs on any platform)

---

## Setup

### 1. Clone and create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure credentials

```bash
cp .env.example .env
```

Fill in `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
SCHWAB_API_KEY=...
SCHWAB_API_SECRET=...
SCHWAB_REFRESH_TOKEN=...
```

### 3. Obtain a Schwab OAuth2 refresh token

1. Create an app in the [Schwab Developer Portal](https://developer.schwab.com) and set a redirect URI (e.g. `https://127.0.0.1`).
2. Visit the authorization URL, log in, and copy the `code` from the redirect.
3. Exchange the code for tokens:
   ```bash
   curl -X POST https://api.schwabapi.com/v1/oauth/token \
     -u YOUR_APP_KEY:YOUR_APP_SECRET \
     -d "grant_type=authorization_code&code=CODE&redirect_uri=https://127.0.0.1"
   ```
4. Copy the `refresh_token` into `SCHWAB_REFRESH_TOKEN` in `.env`.

The system auto-refreshes the access token on every cycle. If the refresh token expires, repeat the steps above.

### 4. Adjust configuration (optional)

Edit `config.py` to tune instruments (QQQ, SPY, AAPL, NVDA, TSLA, MSFT, AMZN), trigger thresholds, fetch interval, and cooldown duration

---

## Running

**Standard (log output only):**
```bash
source .venv/bin/activate
python3 main.py
```

**With Textual TUI (recommended):**
```bash
source .venv/bin/activate
python3 tui.py
```

The TUI shows the two most recent Claude signals in real time, streams live logs below them, and writes every signal to `logs/signals_YYYY-MM-DD.jsonl`.

The system waits for market hours, then fetches candles every 20 seconds, evaluates triggers, and calls Claude when conditions are met. It shuts down cleanly on `Ctrl+C`.

### TUI signal panel examples

**Strong call (score > +3 — bright green border):**
```
╭─ ⚡ LATEST SIGNAL ───────────────────────────────────────────────────────────────────╮
│  ▲▲ CALL  score=+4  conf=●●●○○  [REVERSAL]  QQQ  key=500.00                         │
│  2025-01-01 10:42:15 ET                                                             │
│                                                                                     │
│  QQQ 1m RSI has pierced oversold at 28.5 with climactic volume (6.79x) on the 10:42 │
│  candle — a classic exhaustion spike setup. However, the 5m trend remains bearish   │
│  (EMA 9/21 bearish, MACD bearish, RSI 38.9 not yet oversold) which limits conviction│
│  for a deep reversal; this is likely a short-term mean reversion bounce only. BB%B  │
│  at -0.39 confirms the price is significantly below the lower band, supporting a    │
│  snap-back to VWAP near 610-611.                                                    │
╰─────────────────────────────────────────────────────────────────────────────────────╯
```

**Weak put (score < 0 — red border):**
```
╭─ ⚡ LATEST SIGNAL ───────────────────────────────────────────────────────────────────╮
│  ▼  PUT   score=-2  conf=●●○○○  [REVERSAL]  NVDA  key=140.00                        │
│  2025-01-01 11:15:03 ET                                                             │
│                                                                                     │
│  QQQ shows a 1m MACD bearish cross with price drifting Lower from the 600.00-600.50 │
│  area, and the 5m MACD isl lalso bearish with extremely low volume (0.12x ratio on  │
│  5m) suggesting the prior uptrend is losing conviction.l Supporting instruments     │
│  GOOGL and AMZN show bearish EMA alignment and weak WAP%, while the composite score │
│  is marginally negative at -0.038, confirming mild bearish lean. However, the 5m    │
│  EMA 9/21 remains bullish and QQQl lis still above WAP, capping bearish             │
│                                                                                     │
│  ⚠  Low confidence — 5-min trend not yet confirmed.                                 │
╰─────────────────────────────────────────────────────────────────────────────────────╯
```

**Flat / no trade (score = 0 — yellow border):**
```
╭─   PREVIOUS SIGNAL ─────────────────────────────────────────────────────────────────╮
│  ◆  FLAT  score=+0  conf=●○○○○  [NONE]  QQQ                                         │
│  2025-01-01 10:28:47 ET                                                             │
│                                                                                     │
│  Consolidating inside prior range; no clear directional edge at this time.          │
╰─────────────────────────────────────────────────────────────────────────────────────╯
```

Color key: `bright_green` = strong call (score > +3) · `green` = weak call · `yellow` = flat · `red` = weak put · `bright_red` = strong put (score < −3). Strategy badge: `cyan` = MOMENTUM, `magenta` = REVERSAL.

---

## Replay

Replay any past trading day to audit which triggers would have fired — no Claude API calls are made.

```bash
python3 replay.py                           # last trading day
python3 replay.py 2025-01-01                # specific date
python3 replay.py 2025-01-01 --no-cooldown  # show all raw hits
python3 replay.py 2025-01-01 --no-seed      # skip DB writes
```

By default, replay also seeds the SQLite database with candles, indicators, and session summaries for that day.

---

## macOS Autostart

```bash
cp launchd/com.trading.analyst.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.trading.analyst.plist
```

To stop: `launchctl unload ~/Library/LaunchAgents/com.trading.analyst.plist`

---

## Viewing Results

```bash
sqlite3 db/trading.db "SELECT timestamp, direction_score, confidence, strategy, reasoning FROM sonnet_calls ORDER BY timestamp DESC LIMIT 10;"
```

---

## Disclaimer

This software is for informational purposes only. It does not constitute financial advice. Trading involves substantial risk. Always conduct your own due diligence.

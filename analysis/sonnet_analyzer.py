"""
analysis/sonnet_analyzer.py — Anthropic Claude Sonnet analysis layer.

Responsibilities:
  - Construct the system prompt (with prompt caching enabled)
  - Call the Anthropic API with the assembled context payload
  - Parse and validate the JSON response
  - Return a structured result dict for downstream logging and display
"""

import json
import logging
import os
import re
from datetime import datetime, time
from typing import Optional
from zoneinfo import ZoneInfo

import anthropic

import config

ET = ZoneInfo("America/New_York")
_EOD_CUTOFF = time(15, 58)  # Don't call API at or after this time

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — sent with cache_control so it is cached on repeated calls.
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """\
You are an expert options trading analyst specializing in QQQ and large-cap tech stocks.
You have deep knowledge of technical analysis, price action, momentum trading, mean reversion,
options flow, and intraday market structure. Your role is to analyze provided market data
and indicator snapshots and return a structured trading recommendation score.

You are assisting an experienced options swing day trader whose strategy focuses on:
- Buying options on reversals (mean reversion after exhaustion)
- Riding clear ongoing momentum (continuation trades)
- Holding positions for 3 to 30 minutes maximum
- Trading QQQ as the primary instrument with NVDA, AAPL, MSFT, META, GOOGL, AMZN as supporting context

IMPORTANT context you will receive:
- Both 1-minute and 5-minute indicator data. The 5-minute timeframe represents the higher
  timeframe trend context. Give MORE weight to 5-min signals — they filter out 1-min noise.
- ATR (Average True Range) as a volatility measure. Use it to gauge whether moves are
  significant relative to current volatility.
- Bollinger Band %B (0 = lower band, 1 = upper band). Values outside 0-1 indicate band
  breaches — strong mean reversion or breakout signals.
- A trigger confidence score — higher scores indicate multiple signals aligning across
  timeframes and instruments.
- Session phase (opening/morning_momentum/midday/afternoon/power_hour) — each has
  different market character. Be more cautious during midday chop.
- Recent signal accuracy history — if recent calls have been wrong, lower your confidence.

OUTPUT RULES — strictly enforced:
1. Return ONLY a single JSON object. Zero prose before or after it.
2. All commentary, warnings, and time-based notes belong in "reasoning" or "risk_note" only.
3. If candle timestamps show 15:58 or later, set direction_score=0, strategy="none", and
   put the end-of-session note in risk_note. Do NOT add prose outside the JSON.\
"""

# The user message suffix that tells Claude exactly what JSON shape to return.
_ANALYSIS_REQUEST = """\

Based on the above data (including both 1-min and 5-min timeframes), provide your analysis as a JSON object with exactly these fields:

{
  "direction_score": <integer from -10 to +10, negative = bearish/put, positive = bullish/call, 0 = no trade>,
  "confidence": <integer from 1 to 5>,
  "strategy": <"reversal" | "momentum" | "none">,
  "primary_instrument": <ticker most relevant to the signal>,
  "key_level": <price level most relevant to current setup, or null>,
  "suggested_stop": <price level for stop loss, or null>,
  "suggested_target": <price level for profit target, or null>,
  "reasoning": <string, 2-3 sentences max explaining the score — reference both timeframes>,
  "risk_note": <string, one sentence on the main risk to this setup, or null>,
  "session_context": <"early" | "mid" | "late">
}\
"""

# Fields we expect in the JSON response — used for validation.
_REQUIRED_FIELDS = {
    "direction_score",
    "confidence",
    "strategy",
    "primary_instrument",
    "key_level",
    "reasoning",
    "risk_note",
    "session_context",
}
# Optional fields that may be present.
_OPTIONAL_FIELDS = {"suggested_stop", "suggested_target"}


# ---------------------------------------------------------------------------
# Analyzer class
# ---------------------------------------------------------------------------

class SonnetAnalyzer:
    """
    Wraps the Anthropic client and handles all Sonnet API interactions.

    Prompt caching is enabled on the system prompt via the ``cache_control``
    beta header.  On the second and subsequent calls within a cache TTL window
    (typically 5 minutes), the system prompt tokens are served from cache,
    reducing cost and latency.
    """

    def __init__(self) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not set — analysis calls will fail")
        # Use the top-level client; prompt caching is requested per-call via
        # the betas parameter and cache_control in the message structure.
        self._client = anthropic.Anthropic(api_key=api_key)

    async def analyze(
        self,
        context_payload: str,
        trigger_reasons: list[str],
    ) -> Optional[dict]:
        """
        Call Claude Sonnet with the assembled context and return parsed result.

        Parameters
        ----------
        context_payload : str
            The full multi-section context string from context_builder.
        trigger_reasons : list[str]
            Trigger descriptions (already embedded in context_payload section F,
            but kept here for the DB record).

        Returns
        -------
        dict with parsed fields, or None on failure.
        """
        # --- EOD guard: skip API call if candle data is from final 2 minutes ---
        last_candle_time = _extract_last_candle_time(context_payload)
        if last_candle_time is not None and last_candle_time >= _EOD_CUTOFF:
            logger.info(
                "EOD guard triggered (last candle %s >= %s) — returning no-trade",
                last_candle_time.strftime("%H:%M"),
                _EOD_CUTOFF.strftime("%H:%M"),
            )
            return {
                "timestamp": datetime.utcnow().isoformat(),
                "trigger_reason": "; ".join(trigger_reasons),
                "context_tokens": 0,
                "response_json": "{}",
                "direction_score": 0,
                "confidence": 1,
                "strategy": "none",
                "primary_instrument": config.PRIMARY_INSTRUMENT,
                "key_level": None,
                "reasoning": "EOD guard: final minutes of session, no new positions.",
                "risk_note": f"Session ends at 16:00 ET — last candle at {last_candle_time.strftime('%H:%M')}, position impractical.",
                "session_context": "late",
            }

        user_message = context_payload + "\n\n" + _ANALYSIS_REQUEST

        # Approximate token count for logging (rough: 1 token ≈ 4 chars).
        approx_tokens = len(user_message) // 4
        logger.info(
            "Calling Sonnet (~%d tokens) for triggers: %s",
            approx_tokens,
            "; ".join(trigger_reasons),
        )

        try:
            # Use the synchronous Anthropic client in a thread executor to
            # avoid blocking the event loop.
            import asyncio
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                self._call_api,
                user_message,
            )
        except anthropic.AuthenticationError:
            logger.error(
                "Anthropic API authentication failed — ANTHROPIC_API_KEY is invalid or revoked. "
                "Check your key at console.anthropic.com."
            )
            return None
        except anthropic.RateLimitError:
            logger.warning("Anthropic API rate limit hit — will retry on next trigger.")
            return None
        except anthropic.APIConnectionError as exc:
            logger.error("Anthropic API connection error (no internet?): %s", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.error("Sonnet API call failed: %s", exc, exc_info=True)
            return None

        # ----- Parse response -----------------------------------------------
        raw_text = response.content[0].text if response.content else ""
        logger.debug("Sonnet raw response: %s", raw_text[:500])

        parsed = _parse_json_response(raw_text)
        if parsed is None:
            logger.error("Failed to parse Sonnet response as JSON: %s", raw_text[:500])
            return None

        # Build the structured result dict (includes metadata for DB storage).
        input_tokens = response.usage.input_tokens if response.usage else 0
        output_tokens = response.usage.output_tokens if response.usage else 0

        result = {
            "timestamp": datetime.utcnow().isoformat(),
            "trigger_reason": "; ".join(trigger_reasons),
            "context_tokens": input_tokens,
            "response_json": raw_text,
            "direction_score": parsed.get("direction_score"),
            "confidence": parsed.get("confidence"),
            "strategy": parsed.get("strategy"),
            "primary_instrument": parsed.get("primary_instrument"),
            "key_level": parsed.get("key_level"),
            "reasoning": parsed.get("reasoning"),
            "risk_note": parsed.get("risk_note"),
            "session_context": parsed.get("session_context"),
        }

        logger.info(
            "Sonnet result: direction_score=%s confidence=%s strategy=%s | %s",
            result["direction_score"],
            result["confidence"],
            result["strategy"],
            result["reasoning"],
        )
        logger.info(
            "Token usage: %d input (%d cached), %d output",
            input_tokens,
            getattr(response.usage, "cache_read_input_tokens", 0),
            output_tokens,
        )

        return result

    def _call_api(self, user_message: str) -> anthropic.types.Message:
        """
        Blocking Anthropic API call.  Run via executor so it doesn't block
        the event loop.

        Prompt caching via client.beta.messages.create() — the betas parameter
        only exists on the beta client, not the standard messages client.
        The system prompt is marked with cache_control so it is cached on
        repeated calls within the TTL window, reducing cost and latency.
        """
        return self._client.beta.messages.create(
            model=config.SONNET_MODEL,
            max_tokens=config.SONNET_MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": user_message,
                }
            ],
            betas=["prompt-caching-2024-07-31"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CANDLE_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T(\d{2}:\d{2}):\d{2}")


def _extract_last_candle_time(context_payload: str) -> Optional[time]:
    """
    Scan the context payload for all ISO-format candle timestamps and return
    the MAXIMUM (latest) wall-clock time found.

    We take the max rather than the last string-order match because Section C2
    (5-min candles, e.g. ending at 15:55) appears after Section C1 (1-min
    candles, ending at 15:59) in the payload — string-order last would give
    15:55, causing the EOD guard to miss the true last candle at 15:59.
    """
    matches = _CANDLE_TS_RE.findall(context_payload)
    if not matches:
        return None
    times = []
    for hhmm in matches:
        hh, mm = hhmm.split(":")
        times.append(time(int(hh), int(mm)))
    return max(times)


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _parse_json_response(raw: str) -> Optional[dict]:
    """
    Attempt to extract and parse a JSON object from the model's response.

    Claude is instructed to return ONLY JSON, but we defensively strip any
    surrounding markdown code fences just in case.
    """
    text = raw.strip()

    # Strip markdown code fences if present.
    if text.startswith("```"):
        lines = text.splitlines()
        # Remove first and last fence lines.
        inner = "\n".join(
            l for l in lines
            if not l.strip().startswith("```")
        )
        text = inner.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Last resort: try to find a JSON object within the text.
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            return None
        try:
            data = json.loads(text[start:end])
        except json.JSONDecodeError:
            return None

    # Basic field validation.
    missing = _REQUIRED_FIELDS - set(data.keys())
    if missing:
        logger.warning("Sonnet response missing fields: %s", missing)

    # Coerce numeric fields.
    try:
        data["direction_score"] = int(data.get("direction_score", 0))
        data["confidence"] = int(data.get("confidence", 1))
    except (TypeError, ValueError):
        pass

    return data

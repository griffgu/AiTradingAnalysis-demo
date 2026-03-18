"""
data/fetcher.py — Async Schwab API data fetcher.

Handles:
  - OAuth2 token refresh (client credentials + refresh token flow)
  - Concurrent 1-minute OHLCV candle fetching for all instruments
  - VWAP computation from intraday candle data
  - Per-instrument error isolation (one failure doesn't stop the rest)

Schwab API reference:
  https://developer.schwab.com/products/trader-api--individual-
"""

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import aiohttp

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schwab API endpoints
# ---------------------------------------------------------------------------
_SCHWAB_TOKEN_URL = "https://api.schwabapi.com/v1/oauth/token"
_SCHWAB_QUOTES_URL = "https://api.schwabapi.com/marketdata/v1/pricehistory"

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Token manager
# ---------------------------------------------------------------------------
class TokenManager:
    """Manages Schwab OAuth2 access tokens and auto-refreshes them."""

    def __init__(self, api_key: str, api_secret: str, refresh_token: str) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._refresh_token = refresh_token

        self._access_token: Optional[str] = None
        self._expires_at: float = 0.0  # Unix timestamp

    @property
    def is_valid(self) -> bool:
        """Return True if the current token has at least 60 seconds left."""
        return self._access_token is not None and time.time() < (self._expires_at - 60)

    async def get_token(self, session: aiohttp.ClientSession) -> str:
        """Return a valid access token, refreshing if necessary."""
        if not self.is_valid:
            await self._refresh(session)
        return self._access_token  # type: ignore[return-value]

    async def _refresh(self, session: aiohttp.ClientSession) -> None:
        """Exchange the refresh token for a new access token."""
        logger.info("Refreshing Schwab access token…")
        data = {
            "grant_type": "refresh_token",
            "refresh_token": self._refresh_token,
        }
        async with session.post(
            _SCHWAB_TOKEN_URL,
            data=data,
            auth=aiohttp.BasicAuth(self._api_key, self._api_secret),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                if resp.status == 401:
                    raise RuntimeError(
                        "Schwab token refresh failed: 401 Unauthorized — "
                        "SCHWAB_API_KEY or SCHWAB_API_SECRET is wrong."
                    )
                if resp.status == 400:
                    raise RuntimeError(
                        "Schwab token refresh failed: 400 Bad Request — "
                        "SCHWAB_REFRESH_TOKEN is invalid or expired. "
                        "You need to re-run the OAuth flow to get a new refresh token."
                    )
                raise RuntimeError(
                    f"Schwab token refresh failed ({resp.status}): {body[:300]}"
                )
            payload = await resp.json()
            self._access_token = payload.get("access_token")
            if not self._access_token:
                raise RuntimeError(
                    f"Schwab token response missing access_token. Full response: {payload}"
                )
            self._expires_at = time.time() + payload.get("expires_in", 1800)
            # If the API rotates refresh tokens, persist the new one.
            new_refresh = payload.get("refresh_token")
            if new_refresh and new_refresh != self._refresh_token:
                self._refresh_token = new_refresh
                logger.info("Schwab refresh token rotated — update SCHWAB_REFRESH_TOKEN in .env")
        logger.info("Schwab access token refreshed (expires in %ds)", payload.get("expires_in", 1800))


# ---------------------------------------------------------------------------
# VWAP helpers
# ---------------------------------------------------------------------------
def _compute_running_vwap(candles: list[dict]) -> list[float | None]:
    """
    Compute the running VWAP for a list of candles (oldest → newest).
    VWAP = cumulative(typical_price * volume) / cumulative(volume)
    """
    cum_tp_vol = 0.0
    cum_vol = 0.0
    vwap_values: list[float | None] = []
    for c in candles:
        typical_price = (c["high"] + c["low"] + c["close"]) / 3.0
        cum_tp_vol += typical_price * c["volume"]
        cum_vol += c["volume"]
        vwap_values.append(cum_tp_vol / cum_vol if cum_vol > 0 else None)
    return vwap_values


# ---------------------------------------------------------------------------
# Candle parsing
# ---------------------------------------------------------------------------
def _parse_schwab_candles(raw: dict, instrument: str) -> list[dict]:
    """
    Convert Schwab priceHistory API response into our internal candle format.
    Each candle: {timestamp, open, high, low, close, volume}
    """
    candles = []
    for bar in raw.get("candles", []):
        # Schwab returns epoch milliseconds in UTC
        ts_utc = datetime.fromtimestamp(bar["datetime"] / 1000, tz=timezone.utc)
        ts_et = ts_utc.astimezone(ET)
        candles.append(
            {
                "timestamp": ts_et.isoformat(),
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
                "volume": bar["volume"],
                "vwap": None,  # Filled in below
            }
        )
    # Attach running VWAP — reset at 9:30 AM each day.
    # We only request intraday data so all candles belong to today's session.
    vwap_vals = _compute_running_vwap(candles)
    for candle, vwap in zip(candles, vwap_vals):
        candle["vwap"] = vwap
    return candles


# ---------------------------------------------------------------------------
# Per-instrument fetch
# ---------------------------------------------------------------------------
async def _fetch_instrument(
    session: aiohttp.ClientSession,
    token: str,
    instrument: str,
) -> tuple[str, list[dict]]:
    """
    Fetch today's 1-minute candles for a single instrument.
    Returns (instrument, list_of_candles).  On error returns an empty list.
    """
    # Use explicit startDate/endDate instead of period=1.
    # "period": 1 asks for the last *complete* trading day, so on a Monday
    # morning it returns Friday's candles — not today's in-progress session.
    # Pinning startDate to today's market open (09:30 ET) guarantees we get
    # the current session's candles regardless of day-of-week.
    today = datetime.now(ET).date()
    start_dt = datetime(today.year, today.month, today.day, 9, 30, tzinfo=ET)
    end_dt = datetime.now(ET)
    params = {
        "symbol": instrument,
        "periodType": "day",
        "frequencyType": "minute",
        "frequency": 1,
        "startDate": int(start_dt.timestamp() * 1000),
        "endDate": int(end_dt.timestamp() * 1000),
        "needExtendedHoursData": "false",
    }
    headers = {"Authorization": f"Bearer {token}"}
    try:
        async with session.get(
            _SCHWAB_QUOTES_URL,
            params=params,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                if resp.status == 401:
                    logger.error(
                        "Schwab API 401 for %s — access token rejected. "
                        "Token will be refreshed next cycle.", instrument
                    )
                elif resp.status == 403:
                    logger.error(
                        "Schwab API 403 for %s — account not authorised for market data. "
                        "Check your Schwab app permissions.", instrument
                    )
                elif resp.status == 429:
                    logger.warning(
                        "Schwab API 429 for %s — rate limited. Will retry next cycle.", instrument
                    )
                else:
                    logger.error(
                        "Schwab API error for %s: %d — %s", instrument, resp.status, body[:200]
                    )
                return instrument, []
            raw = await resp.json()
            candles = _parse_schwab_candles(raw, instrument)
            logger.debug("Fetched %d candles for %s", len(candles), instrument)
            return instrument, candles
    except asyncio.TimeoutError:
        logger.error("Timeout fetching %s", instrument)
        return instrument, []
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error fetching %s: %s", instrument, exc)
        return instrument, []


# ---------------------------------------------------------------------------
# Main fetcher class
# ---------------------------------------------------------------------------
class SchwabFetcher:
    """
    Concurrently fetches 1-minute OHLCV data for all configured instruments.

    Usage::

        fetcher = SchwabFetcher()
        await fetcher.start()
        results = await fetcher.fetch_all()  # {instrument: [candles]}
        await fetcher.stop()
    """

    def __init__(self) -> None:
        api_key = os.environ.get("SCHWAB_API_KEY", "")
        api_secret = os.environ.get("SCHWAB_API_SECRET", "")
        refresh_token = os.environ.get("SCHWAB_REFRESH_TOKEN", "")

        if not all([api_key, api_secret, refresh_token]):
            logger.warning(
                "Schwab credentials not fully configured — fetcher will return empty data"
            )

        self._token_mgr = TokenManager(api_key, api_secret, refresh_token)
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self) -> None:
        """Open the shared HTTP session."""
        self._session = aiohttp.ClientSession()

    async def stop(self) -> None:
        """Close the shared HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None

    async def fetch_all(self) -> dict[str, list[dict]]:
        """
        Concurrently fetch candles for all configured instruments.

        Returns a dict mapping instrument → list[candle_dict].
        Instruments that fail return an empty list — they are skipped for
        this cycle but do not crash the process.
        """
        if not self._session:
            raise RuntimeError("SchwabFetcher not started — call await fetcher.start() first")

        # Ensure we have a valid token before spawning tasks.
        try:
            token = await self._token_mgr.get_token(self._session)
        except Exception as exc:  # noqa: BLE001
            logger.error("Cannot refresh token, skipping fetch cycle: %s", exc)
            return {sym: [] for sym in config.INSTRUMENTS}

        # Launch all instrument fetches concurrently.
        tasks = [
            _fetch_instrument(self._session, token, symbol)
            for symbol in config.INSTRUMENTS
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output: dict[str, list[dict]] = {}
        for result in results:
            if isinstance(result, Exception):
                logger.error("Unhandled exception in fetch task: %s", result)
                continue
            instrument, candles = result
            output[instrument] = candles

        # Fill in any instruments that raised exceptions.
        for sym in config.INSTRUMENTS:
            output.setdefault(sym, [])

        return output

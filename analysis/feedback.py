"""
analysis/feedback.py — Outcome tracking for Claude analysis calls.

Tracks price outcomes after each Claude call to measure signal quality.
Maintains a list of pending outcomes (calls made within the last 30 min).
On each fetch cycle, checks if any outcome windows have completed and
writes the result to the database.
"""

import logging
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)

# Outcome windows in seconds
_WINDOWS = {
    "5min": 5 * 60,
    "15min": 15 * 60,
    "30min": 30 * 60,
}


@dataclass
class _PendingOutcome:
    call_id: int
    qqq_price: float
    timestamp: datetime
    completed: dict  # {"5min": bool, "15min": bool, "30min": bool}


class OutcomeTracker:
    """
    Tracks price outcomes after each Claude call to measure signal quality.

    Usage:
        tracker = OutcomeTracker(storage)
        # After each Claude call:
        tracker.register_call(call_id, qqq_price, now)
        # On each fetch cycle:
        await tracker.check_outcomes(current_qqq_price, now)
    """

    def __init__(self, storage) -> None:
        self._storage = storage
        self._pending: list[_PendingOutcome] = []

    def register_call(
        self, call_id: int, qqq_price: float, timestamp: datetime
    ) -> None:
        """Register a new Claude call for outcome tracking."""
        self._pending.append(
            _PendingOutcome(
                call_id=call_id,
                qqq_price=qqq_price,
                timestamp=timestamp,
                completed={"5min": False, "15min": False, "30min": False},
            )
        )
        logger.debug(
            "Registered call %d for outcome tracking (price: %.2f)",
            call_id, qqq_price,
        )

    async def check_outcomes(
        self, current_qqq_price: float, now: datetime
    ) -> None:
        """Check if any pending outcomes have matured and record results."""
        if not self._pending:
            return

        still_pending: list[_PendingOutcome] = []

        for pending in self._pending:
            elapsed = (now - pending.timestamp).total_seconds()
            all_done = True

            for window_name, window_seconds in _WINDOWS.items():
                if pending.completed[window_name]:
                    continue

                if elapsed >= window_seconds:
                    # Compute price change percentage
                    pct_change = (
                        (current_qqq_price - pending.qqq_price)
                        / pending.qqq_price
                        * 100
                    )
                    await self._storage.update_sonnet_outcome(
                        pending.call_id, window_name, round(pct_change, 4)
                    )
                    pending.completed[window_name] = True
                    logger.info(
                        "Outcome recorded: call %d, %s window, "
                        "entry=%.2f current=%.2f change=%+.4f%%",
                        pending.call_id,
                        window_name,
                        pending.qqq_price,
                        current_qqq_price,
                        pct_change,
                    )
                else:
                    all_done = False

            if not all_done:
                still_pending.append(pending)

        self._pending = still_pending

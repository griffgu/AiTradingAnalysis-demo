"""
tui.py — Textual TUI for the AI trading analysis system.

Wraps the existing trading loop in a full-terminal UI:
  - Top panel: latest Sonnet signal, color-coded by direction/confidence.
  - Bottom panel: scrollable live log of all trading-loop output.

Usage:
  python3 tui.py
"""

import json
import logging
import os
import queue as _qmod
from datetime import datetime, timezone
from typing import Optional

from rich.panel import Panel
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, RichLog, Static

from zoneinfo import ZoneInfo

import config
import main as _main_mod

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Log bridge: Python logging → TUI log pane
# ---------------------------------------------------------------------------

_log_q: _qmod.SimpleQueue = _qmod.SimpleQueue()

_LOG_FMT = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"
)

_LEVEL_STYLE: dict[int, str] = {
    logging.DEBUG:    "dim",
    logging.INFO:     "white",
    logging.WARNING:  "bold yellow",
    logging.ERROR:    "bold red",
    logging.CRITICAL: "bold white on dark_red",
}


class _TuiLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            _log_q.put_nowait(record)
        except Exception:
            self.handleError(record)


# ---------------------------------------------------------------------------
# Signal panel rendering
# ---------------------------------------------------------------------------

def _render_signal(result: Optional[dict], label: str = "LATEST SIGNAL") -> Panel:
    """Build a Rich Panel from a Sonnet result dict (or a placeholder)."""
    if result is None:
        return Panel(
            Text("  Waiting for first signal…", style="dim"),
            title=label,
            border_style="dim white",
            padding=(1, 0),
        )

    score: int = result.get("direction_score", 0)
    conf: int = min(max(int(result.get("confidence", 1)), 1), 5)
    strategy: str = (result.get("strategy") or "none").upper()
    reasoning: str = result.get("reasoning") or ""
    risk_note: str = result.get("risk_note") or ""
    instrument: str = result.get("primary_instrument") or config.PRIMARY_INSTRUMENT
    key_level = result.get("key_level")
    ts_raw = result.get("timestamp", "")
    if ts_raw:
        dt_et = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).replace(tzinfo=timezone.utc).astimezone(ET)
        ts = dt_et.strftime("%Y-%m-%d %H:%M:%S ET")
    else:
        ts = ""

    # Colour scheme based on direction/magnitude
    if score > 3:
        color, border = "bright_green", "bright_green"
        arrow = "▲▲ CALL"
    elif score > 0:
        color, border = "green", "green"
        arrow = "▲  CALL"
    elif score < -3:
        color, border = "bright_red", "bright_red"
        arrow = "▼▼ PUT "
    elif score < 0:
        color, border = "red", "red"
        arrow = "▼  PUT "
    else:
        color, border = "yellow", "yellow"
        arrow = "◆  FLAT"

    strategy_color = {"MOMENTUM": "cyan", "REVERSAL": "magenta"}.get(strategy, "dim")
    conf_dots = "●" * conf + "○" * (5 - conf)

    t = Text()
    # Header row: direction / score / confidence / strategy / instrument
    t.append(f"  {arrow}  ", style=f"bold {color}")
    t.append(f"score={score:+d}  ", style=f"bold {color}")
    t.append(f"conf={conf_dots}  ", style="white")
    t.append(f"[{strategy}]", style=f"bold {strategy_color}")
    t.append(f"  {instrument}", style="bold white")
    if key_level is not None:
        t.append(f"  key={key_level}", style="dim white")
    t.append(f"\n  {ts}\n\n", style="dim")

    # Reasoning
    t.append(f"  {reasoning}\n", style="white")

    # Risk note (if any)
    if risk_note:
        t.append("\n  ⚠  ", style="bold yellow")
        t.append(risk_note, style="yellow")

    return Panel(
        t,
        title=f"[bold {border}]{label}[/bold {border}]",
        border_style=border,
        padding=(0, 0),
    )


# ---------------------------------------------------------------------------
# Textual app
# ---------------------------------------------------------------------------

class TradingTUI(App):
    """Full-terminal TUI: signal panel on top, scrolling log below."""

    CSS = """
    Screen {
        layout: vertical;
    }
    #signal-latest {
        height: auto;
        margin: 0 1 0 1;
    }
    #signal-prev {
        height: auto;
        margin: 0 1 0 1;
    }
    #log {
        height: 1fr;
        border: solid $panel-lighten-1;
        margin: 0 1 1 1;
    }
    """

    TITLE = "AI Trading Analysis"
    BINDINGS = [("q", "quit", "Quit")]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(_render_signal(None, "⚡ LATEST SIGNAL"), id="signal-latest")
        yield Static(_render_signal(None, "  PREVIOUS SIGNAL"), id="signal-prev")
        yield RichLog(id="log", highlight=False, markup=False, wrap=True, max_lines=1000)
        yield Footer()

    def on_mount(self) -> None:
        # Add TUI log handler before trading loop starts so no messages are lost.
        logging.getLogger().addHandler(_TuiLogHandler())

        # Tell main.py to skip StreamHandler and _print_status.
        _main_mod._tui_mode = True

        # Forward Sonnet results to the signal panels.
        _main_mod._signal_callback = self._on_signal

        # Drain the log queue 10×/sec.
        self.set_interval(0.1, self._flush_logs)

        # Start the trading loop.
        self._launch_trading_loop()

    def _on_signal(self, result: dict) -> None:
        """Called from the trading loop coroutine when a Sonnet result arrives."""
        # Demote current latest → previous, then set new latest.
        latest_widget = self.query_one("#signal-latest", Static)
        prev_widget = self.query_one("#signal-prev", Static)
        # Re-render the existing latest as "previous" before replacing it.
        current_latest = getattr(self, "_latest_result", None)
        if current_latest is not None:
            prev_widget.update(_render_signal(current_latest, "  PREVIOUS SIGNAL"))
        self._latest_result = result
        latest_widget.update(_render_signal(result, "⚡ LATEST SIGNAL"))
        self._persist_signal(result)

    def _persist_signal(self, result: dict) -> None:
        """Append signal result as a JSON line to logs/signals_YYYY-MM-DD.jsonl."""
        try:
            os.makedirs(config.LOG_DIR, exist_ok=True)
            today = datetime.now(ET).strftime("%Y-%m-%d")
            log_path = os.path.join(config.LOG_DIR, f"signals_{today}.jsonl")
            with open(log_path, "a") as f:
                f.write(json.dumps(result) + "\n")
        except Exception as exc:
            logging.getLogger(__name__).warning("Failed to persist signal: %s", exc)

    def _flush_logs(self) -> None:
        log_w = self.query_one("#log", RichLog)
        while True:
            try:
                rec = _log_q.get_nowait()
            except _qmod.Empty:
                break
            style = _LEVEL_STYLE.get(rec.levelno, "white")
            log_w.write(Text(_LOG_FMT.format(rec), style=style))

    @work
    async def _launch_trading_loop(self) -> None:
        try:
            await _main_mod.main()
        except SystemExit:
            self.exit()
        except Exception as exc:
            self.query_one("#log", RichLog).write(
                Text(f"[FATAL] Trading loop crashed: {exc}", style="bold red")
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    TradingTUI().run()

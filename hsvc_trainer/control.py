"""Clean stops that also work on Windows: a stop file, a line on stdin, or Ctrl+C."""

from __future__ import annotations

import os
import signal
import sys
import threading


class StopRequested(Exception):
    """Raised between steps once a stop was asked for."""


class StopControl:
    def __init__(self, stop_file: str, watch_stdin: bool = False):
        self.stop_file = stop_file
        self.reason = ""
        self._event = threading.Event()
        # a leftover file from the last run would stop this one right away
        if os.path.exists(stop_file):
            os.remove(stop_file)
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self._on_signal)
        if watch_stdin:
            threading.Thread(target=self._read_stdin, daemon=True).start()

    def _on_signal(self, signum, frame) -> None:
        # a second Ctrl+C means now
        if self._event.is_set():
            raise KeyboardInterrupt
        self.request("signal")

    def _read_stdin(self) -> None:
        try:
            for line in sys.stdin:
                if line.strip().lower() in ("stop", "quit", "exit"):
                    self.request("stdin")
                    return
        except (OSError, ValueError):
            return

    def request(self, reason: str) -> None:
        self.reason = self.reason or reason
        self._event.set()

    def requested(self) -> bool:
        if not self._event.is_set() and os.path.exists(self.stop_file):
            self.request("stop file")
        return self._event.is_set()

    def check(self) -> None:
        if self.requested():
            raise StopRequested(self.reason)

    def clear(self) -> None:
        if os.path.exists(self.stop_file):
            try:
                os.remove(self.stop_file)
            except OSError:
                pass

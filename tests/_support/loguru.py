"""Minimal ``loguru`` stand-in for offline test environments.

The real package is declared in ``requirements.txt``; this stub only exists so
the model bridges can be imported (and exercised end-to-end) when no wheel
index is reachable.  It intentionally keeps the familiar ``logger`` surface
used across the code base.
"""

from __future__ import annotations

import sys


class _BoundLogger:
    def __init__(self, sink=None):
        self._sink = sink if sink is not None else sys.stderr

    def _emit(self, level, message, *args):
        text = str(message)
        if args:
            try:
                text = text % args
            except TypeError:
                text = " ".join([text, *map(str, args)])
        self._sink.write(f"[{level}] {text}\n")

    def trace(self, message, *args, **kwargs):
        self._emit("TRACE", message, *args)

    def debug(self, message, *args, **kwargs):
        self._emit("DEBUG", message, *args)

    def info(self, message, *args, **kwargs):
        self._emit("INFO", message, *args)

    def success(self, message, *args, **kwargs):
        self._emit("SUCCESS", message, *args)

    def warning(self, message, *args, **kwargs):
        self._emit("WARNING", message, *args)

    def error(self, message, *args, **kwargs):
        self._emit("ERROR", message, *args)

    def exception(self, message, *args, **kwargs):
        self._emit("ERROR", message, *args)

    def critical(self, message, *args, **kwargs):
        self._emit("CRITICAL", message, *args)

    def bind(self, **kwargs):
        return self

    def opt(self, **kwargs):
        return self


logger = _BoundLogger()


def remove(*args, **kwargs):
    return None


def add(*args, **kwargs):
    return 0

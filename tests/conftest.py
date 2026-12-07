"""Pytest bootstrap for the offline test environment.

Real deployments install every dependency from ``requirements.txt``.  This
sandbox has no package index, so before any product module is imported we put
the lightweight, behaviour-preserving stubs under ``tests/_support`` on
``sys.path`` (loguru/markdown/gradio/...).  Streaming/SSE code itself only
uses the standard library and is always tested against the real code.

When genuine packages are installed they take precedence: stubs are appended
after normal site-packages rather than shadowing anything.
"""

from __future__ import annotations

import os
import sys


ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
SUPPORT = os.path.join(ROOT, "tests", "_support")

for path in (ROOT, SUPPORT):
    if path not in sys.path:
        sys.path.append(path)

os.environ.setdefault("GPT_ACADEMIC_USE_PROXY", "False")
os.environ.setdefault("GPT_ACADEMIC_proxies", "None")
os.environ.setdefault("GPT_ACADEMIC_TIMEOUT_SECONDS", "5")
os.environ.setdefault("GPT_ACADEMIC_MAX_RETRY", "3")

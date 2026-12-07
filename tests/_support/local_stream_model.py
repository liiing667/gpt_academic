"""A local streaming "model" driven through the real ``requests`` pipeline.

The sandbox forbids opening TCP sockets, but it still provides the genuine
``requests`` streaming stack (``iter_lines``, ``iter_content`` and
``ChunkedEncodingError``).  We therefore feed scripted SSE bytes into a real
:class:`requests.Response` whose ``raw`` object replays socket-like byte
segments through the same ``stream()`` interface urllib3 exposes.  The model
bridges consequently exercise their actual production transport code --
incremental line reads, reconnect logic and the exact production exception
types -- instead of a hand-written fake object.

The scripted conversation deliberately covers every protocol point named in
the task:

* ``data:`` with and without the optional single space,
* comment/keep-alive lines (``: keep-alive``) that carry no model text,
* ``id:`` fields enabling Last-Event-ID based reconnect,
* an abrupt mid-code-fence connection drop followed by replay + completion,
* ``[DONE]`` and an ``event: error`` terminal frame.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import requests


def sse_chunk(content: str, *, space: bool, event_id: Optional[str] = None,
              finish_reason: Optional[str] = None) -> bytes:
    """Build one OpenAI chat-completion SSE event (mixed space/no-space)."""

    choice = {
        "delta": {"content": content} if content else {},
        "finish_reason": finish_reason,
    }
    payload = json.dumps({"choices": [choice]}, ensure_ascii=False)
    prefix = "data: " if space else "data:"
    frame = f"id: {event_id}\n" if event_id is not None else ""
    frame += f"{prefix}{payload}\n\n"
    return frame.encode("utf-8")


def comment_frame(text: str = "keep-alive") -> bytes:
    return f": {text}\n\n".encode("utf-8")


def done_frame(space: bool = False) -> bytes:
    return (("data: " if space else "data:") + "[DONE]\n\n").encode("utf-8")


def error_frame(message: str) -> bytes:
    payload = json.dumps({"error": {"message": message, "code": "bad_gateway"}})
    return f"event: error\ndata: {payload}\n\n".encode("utf-8")


class _ChunkedRawResponse:
    """urllib3-compatible raw response fed by a scripted chunk queue.

    ``requests.Response.iter_content`` only talks to ``raw.stream()`` and a
    handful of lifecycle methods.  Replaying a queue of byte chunks is the
    faithful way to model a streaming connection: each chunk is the data one
    ``recv`` would return, and the queue can end either with clean EOF or with
    a genuine :class:`requests.exceptions.ChunkedEncodingError`.

    Unlike a naive byte stream, chunk boundaries here are preserved exactly,
    so the last chunk of a confirmed frame always ends on its SSE blank line
    and reaches ``iter_lines`` before the failure is raised on the following
    iteration.
    """

    def __init__(self, chunks: List[bytes], drop: bool):
        self._chunks = list(chunks)
        self._drop = drop
        self._closed = False

    def stream(self, amt, decode_content=None):
        for chunk in self._chunks:
            if chunk:
                yield chunk
        if self._drop:
            # This is the precise type requests raises when a socket dies in
            # the middle of a chunked transfer; the bridge catches it on the
            # very same code path as a production disconnect.
            raise requests.exceptions.ChunkedEncodingError(
                "Connection broken: local model closed the socket"
            )

    def read(self, amt=None, decode_content=None):
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def release_conn(self):
        self._closed = True

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed

    @property
    def chunked(self):
        return True

    def supports_chunked_reads(self):
        return True


def _segment(data: bytes, cap: int = 8) -> List[bytes]:
    """Split scripted bytes into small, socket-like segments."""

    return [data[i : i + cap] for i in range(0, len(data), cap)]


class LocalStreamModel:
    """Scripted OpenAI-compatible endpoint backed by real response objects."""

    def __init__(self, scripts: Optional[List[List[bytes]]] = None):
        # Each POST consumes the next script; a ``None`` entry inside a script
        # marks the byte offset where the socket must die.
        self._scripts: List[List[Optional[bytes]]] = list(scripts or [])
        self.calls: List[Dict[str, Any]] = []

    def add_script(self, frames: List[Optional[bytes]]) -> None:
        self._scripts.append(frames)

    def post(self, url: str, *, headers: Optional[Dict[str, str]] = None,
             proxies=None, json: Any = None, stream: bool = True,
             timeout: Any = None) -> requests.Response:
        headers = headers or {}
        last_event_id = headers.get("Last-Event-ID")
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "json": json,
                "last_event_id": last_event_id,
            }
        )
        if not self._scripts:
            raise RuntimeError("LocalStreamModel: no more scripted responses")
        frames = self._scripts.pop(0)

        blob = bytearray()
        drop_when_drained = False
        for frame in frames:
            if frame is None:
                # Every preceding frame is a confirmed, fully-delimited SSE
                # event.  After flushing them (plus any in-flight partial
                # frame that follows in the script) the socket dies.
                drop_when_drained = True
                continue
            blob.extend(frame)

        raw = _ChunkedRawResponse(
            _segment(bytes(blob)), drop=drop_when_drained
        )
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
        response.headers["Cache-Control"] = "no-cache"
        response.raw = raw
        return response

    @property
    def resume_count(self) -> int:
        return sum(1 for call in self.calls if call["last_event_id"] is not None)


def mixed_space_script(prefix: str, suffix: str) -> List[bytes]:
    """Happy path: comment + mixed ``data:`` spacing + [DONE]."""

    return [
        comment_frame("keep-alive"),
        sse_chunk(prefix[:5], space=False, event_id="1"),
        sse_chunk(prefix[5:], space=True, event_id="2"),
        sse_chunk(suffix, space=False, event_id="3", finish_reason="stop"),
        done_frame(space=True),
    ]


def interrupted_code_scripts(
    full_answer: str, cut_at: int
) -> Tuple[List[Optional[bytes]], List[bytes]]:
    """Two scripts: first connection dies mid code fence, replay completes."""

    head, tail = full_answer[:cut_at], full_answer[cut_at:]
    before: List[Optional[bytes]] = [
        comment_frame(),
        # Confirmed part: a fully delimited, id-tagged event.
        sse_chunk(head, space=True, event_id="10"),
        # The socket breaks before any further frame is confirmed.
        None,
    ]
    after: List[bytes] = [
        # Replay uses the no-space spelling to cover both variants.
        sse_chunk(tail, space=False, event_id="11", finish_reason="stop"),
        done_frame(space=False),
    ]
    return before, after


def error_script() -> List[bytes]:
    return [comment_frame(), error_frame("simulated upstream failure")]

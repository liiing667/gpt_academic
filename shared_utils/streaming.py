"""Server-Sent Events (SSE) transport helpers.

The web UI has three different pieces of state that used to be conflated:

* the bytes/lines coming back from an LLM endpoint (transport),
* the assistant text produced by the model (the original answer), and
* the HTML/Markdown preview shown in the chat window (presentation).

This module keeps the first two independent from the third.  In particular,
the code-fence repair used while a reply is still streaming is only applied
when rendering; it must never become part of the saved/copyable answer.

Only the Python standard library is used here so the protocol can be tested
without importing gradio or any particular model bridge.
"""

from __future__ import annotations

import codecs
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class SSEEvent:
    """A single dispatched SSE event.

    ``data`` follows the event-stream specification: multiple ``data:``
    fields are joined with ``\\n`` and exactly one optional space after the
    colon is removed.  ``comments`` are kept for diagnostics but never
    interpreted as model output.
    """

    data: str = ""
    event: str = "message"
    id: Optional[str] = None
    retry: Optional[int] = None
    comments: List[str] = field(default_factory=list)
    raw: str = ""
    complete: bool = True

    def json(self) -> Any:
        """Decode the data field as JSON, raising ``JSONDecodeError``."""

        return json.loads(self.data)

    @property
    def is_comment(self) -> bool:
        return not bool(self.data) and bool(self.comments)


# A few callers/tests use American spelling.
SseEvent = SSEEvent


def _split_field(line: str) -> tuple[str, str]:
    """Split one SSE field line according to the WHATWG event-stream rules."""

    if line.startswith(":"):
        return "", line[1:]
    if ":" not in line:
        return line, ""
    field_name, value = line.split(":", 1)
    # Exactly one leading U+0020 belongs to the framing, not the value.
    if value.startswith(" "):
        value = value[1:]
    return field_name, value


def parse_sse_line(line: str) -> tuple[str, str]:
    """Public helper for parsing a line of an event stream."""

    return _split_field(line)


def _extract_lines(buffer: str, final: bool = False) -> tuple[List[str], str]:
    """Extract complete logical lines from *buffer*.

    ``\\r\\n``, lone ``\\n`` and lone ``\\r`` are all accepted.  A trailing
    ``\\r`` is deliberately kept in the buffer until the next feed, because
    it may be the first half of ``\\r\\n``.
    """

    lines: List[str] = []
    pos = 0
    length = len(buffer)
    while pos < length:
        cr = buffer.find("\r", pos)
        lf = buffer.find("\n", pos)
        candidates = [p for p in (cr, lf) if p >= 0]
        if not candidates:
            break
        end = min(candidates)
        if buffer[end] == "\r":
            if end + 1 >= length:
                if not final:
                    break
                lines.append(buffer[pos:end])
                pos = end + 1
                continue
            if buffer[end + 1] == "\n":
                lines.append(buffer[pos:end])
                pos = end + 2
            else:
                lines.append(buffer[pos:end])
                pos = end + 1
        else:
            lines.append(buffer[pos:end])
            pos = end + 1
    if final and pos < length:
        lines.append(buffer[pos:])
        pos = length
    return lines, buffer[pos:]


class SSEParser:
    """Incremental SSE parser.

    ``feed`` accepts either text or bytes and returns *dispatched* events.
    An event is dispatched only after the blank line required by the SSE
    protocol.  If the connection ends in the middle of an event, ``finish``
    keeps that frame in :attr:`unconfirmed_event` instead of silently
    discarding it.  This is what makes a reconnect/replay able to recover the
    last fragment without presenting it as confirmed model output.
    """

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._buffer = ""
        self._data_lines: List[str] = []
        self._comments: List[str] = []
        self._event_name: Optional[str] = None
        self._event_id: Optional[str] = None
        self._retry: Optional[int] = None
        self._raw_lines: List[str] = []
        self._has_data = False
        self.last_event_id: Optional[str] = None
        self.retry: Optional[int] = None
        self.unconfirmed_event: Optional[SSEEvent] = None

    @property
    def unconfirmed_data(self) -> str:
        """Return the data accumulated in an incomplete event, if any."""

        if not self._has_data:
            return ""
        return "\n".join(self._data_lines)

    def feed(self, chunk: Any) -> List[SSEEvent]:
        if isinstance(chunk, bytes):
            text = self._decoder.decode(chunk)
        else:
            text = str(chunk)
        if not text:
            return []
        # A UTF-8 BOM is allowed at the very beginning of a stream.
        if not self._buffer and text.startswith("\ufeff"):
            text = text[1:]
        self._buffer += text
        lines, self._buffer = _extract_lines(self._buffer)
        return self._consume_lines(lines)

    def feed_line(self, line: Any) -> List[SSEEvent]:
        """Convenience method for line-oriented consumers (e.g. iter_lines)."""

        if isinstance(line, bytes):
            text = self._decoder.decode(line)
        else:
            text = str(line)
        return self.feed(text + "\n")

    def finish(self) -> List[SSEEvent]:
        """Flush the decoder and retain, but do not dispatch, a partial frame."""

        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._buffer += tail
        lines, self._buffer = _extract_lines(self._buffer, final=True)
        events = self._consume_lines(lines, dispatch_last=False)
        if self._buffer:
            self._raw_lines.append(self._buffer)
            self._buffer = ""

        if self._has_data or self._event_name or self._comments:
            self.unconfirmed_event = self._make_event(complete=False)
        else:
            self.unconfirmed_event = None
        return events

    def _consume_lines(self, lines: Iterable[str], dispatch_last: bool = True) -> List[SSEEvent]:
        events: List[SSEEvent] = []
        for line in lines:
            if line == "":
                events.extend(self._dispatch(complete=True))
                continue

            self._raw_lines.append(line)
            field_name, value = _split_field(line)
            if field_name == "":
                # A comment line.  It is intentionally not a data field.
                self._comments.append(value)
            elif field_name == "data":
                self._has_data = True
                self._data_lines.append(value)
            elif field_name == "event":
                self._event_name = value
            elif field_name == "id":
                # Per spec an id containing NUL is ignored.
                if "\x00" not in value:
                    self._event_id = value
            elif field_name == "retry":
                try:
                    retry = int(value)
                except ValueError:
                    pass
                else:
                    if retry >= 0:
                        self._retry = retry
                        self.retry = retry
            # Unknown fields are ignored, as required by the SSE protocol.

        if dispatch_last:
            # This is only true for explicitly dispatched frames.  The
            # trailing-buffer case is handled by finish().
            pass
        return events

    def _dispatch(self, complete: bool) -> List[SSEEvent]:
        # The SSE specification only dispatches an event when at least one
        # data field was present.  Comment-only keep-alives must not leak into
        # the next real event.
        if not self._has_data:
            self._reset()
            return []
        event = self._make_event(complete=complete)
        if event.id is not None:
            self.last_event_id = event.id
        self._reset()
        return [event]

    def _reset(self) -> None:
        self._data_lines = []
        self._comments = []
        self._event_name = None
        self._event_id = None
        self._retry = None
        self._raw_lines = []
        self._has_data = False

    def _make_event(self, complete: bool) -> SSEEvent:
        return SSEEvent(
            data="\n".join(self._data_lines),
            event=self._event_name or "message",
            id=self._event_id,
            retry=self._retry,
            comments=list(self._comments),
            raw="\n".join(self._raw_lines),
            complete=complete,
        )


def parse_sse_events(source: Any) -> List[SSEEvent]:
    """Parse a complete SSE source (text/bytes/iterable of chunks)."""

    parser = SSEParser()
    events: List[SSEEvent] = []
    if isinstance(source, (str, bytes)):
        events.extend(parser.feed(source))
    else:
        for chunk in source:
            events.extend(parser.feed(chunk))
    events.extend(parser.finish())
    if parser.unconfirmed_event is not None:
        # Expose the preserved frame through the returned event's raw/data
        # fields without pretending it was protocol-confirmed.
        events.append(parser.unconfirmed_event)
    return events


@dataclass
class StreamEvent:
    """An interpreted event, separate from its SSE framing."""

    kind: str  # chunk | comment | done | error | invalid
    content: str = ""
    reasoning_content: str = ""
    finish_reason: Optional[str] = None
    event: Optional[SSEEvent] = None
    error: Optional[str] = None
    raw_data: str = ""

    @property
    def terminal(self) -> bool:
        return self.kind in {"done", "error"}


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # Some providers stream content as a list of text parts.
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text is None and isinstance(item.get("content"), str):
                    text = item["content"]
                if text is not None:
                    parts.append(str(text))
        return "".join(parts)
    return str(value)


def decode_openai_event(event: SSEEvent) -> StreamEvent:
    """Interpret one OpenAI-compatible SSE event.

    The transport is SSE, but OpenAI-compatible servers put JSON in ``data``.
    We also accept a bare JSON object (some local/proxy servers omit the SSE
    framing) and bare text (some local servers stream plain chunks).
    """

    if event.is_comment or (event.comments and not event.data):
        return StreamEvent(kind="comment", event=event, raw_data=event.data)

    data = event.data
    stripped = data.strip()
    if stripped == "[DONE]":
        return StreamEvent(kind="done", event=event, raw_data=data, finish_reason="stop")

    if not stripped:
        # An empty data field is a legal event, but carries no model text.
        return StreamEvent(kind="chunk", event=event, raw_data=data)

    # Some providers use event: error with a JSON or plain-text data payload.
    if event.event in {"error", "failed", "failure"}:
        return StreamEvent(
            kind="error",
            event=event,
            raw_data=data,
            error=_error_message_from_raw(stripped, event.event),
        )

    try:
        payload = json.loads(stripped)
    except (TypeError, ValueError):
        # A legal SSE event whose data is not JSON is still valid transport;
        # for OpenAI-compatible streams it is useful as a plain text chunk
        # (local test servers commonly do this).
        return StreamEvent(kind="chunk", event=event, content=data, raw_data=data)

    if not isinstance(payload, dict):
        return StreamEvent(kind="chunk", event=event, content=_as_text(payload), raw_data=data)

    if "error" in payload:
        return StreamEvent(
            kind="error",
            event=event,
            raw_data=data,
            error=_error_message(payload["error"]),
        )

    choices = payload.get("choices")
    if not choices:
        # A terminal event may carry usage/status without choices.  It is not
        # model content, but callers still need to see the finish state.
        finish_reason = payload.get("finish_reason")
        if finish_reason in {"stop", "length", "content_filter", "tool_calls"}:
            return StreamEvent(
                kind="done" if finish_reason == "stop" else "error",
                event=event,
                raw_data=data,
                finish_reason=finish_reason,
                error=None if finish_reason == "stop" else f"finish_reason: {finish_reason}",
            )
        return StreamEvent(kind="chunk", event=event, raw_data=data)

    choice = choices[0] if isinstance(choices, list) and choices else {}
    if not isinstance(choice, dict):
        return StreamEvent(kind="chunk", event=event, raw_data=data)

    delta = choice.get("delta")
    if not isinstance(delta, dict):
        delta = {}
    message = choice.get("message")
    if not isinstance(message, dict):
        message = {}

    content = _as_text(
        delta.get("content", message.get("content"))
        if "content" in delta
        else message.get("content")
    )
    reasoning = _as_text(
        delta.get("reasoning_content", message.get("reasoning_content"))
        if "reasoning_content" in delta
        else message.get("reasoning_content")
    )
    finish_reason = choice.get("finish_reason")
    if finish_reason is None:
        finish_reason = delta.get("finish_reason")

    return StreamEvent(
        kind="chunk",
        content=content,
        reasoning_content=reasoning,
        finish_reason=finish_reason,
        event=event,
        raw_data=data,
    )


def _error_message(error: Any) -> str:
    if isinstance(error, dict):
        message = error.get("message") or error.get("code") or error.get("type")
        return str(message) if message is not None else json.dumps(error, ensure_ascii=False)
    return str(error)


def _error_message_from_raw(raw: str, event_name: str) -> str:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return raw or event_name
    if isinstance(payload, dict) and "error" in payload:
        return _error_message(payload["error"])
    return raw


def decode_sse_data(data: str) -> StreamEvent:
    """Interpret a single data payload without constructing a frame."""

    return decode_openai_event(SSEEvent(data=data))


def decode_single_sse_chunk(chunk: Any) -> tuple[str, Optional[SSEEvent], StreamEvent]:
    """Decode one line/chunk as a complete event for legacy bridge helpers.

    Model bridges receive one line at a time from ``requests.iter_lines()``.
    This helper tolerates both ``data:`` and ``data: `` (and, for local
    servers, bare JSON/plain text).  It is deliberately stateless for backward
    compatibility; the streaming loops use :class:`SSEParser` when they need
    comments, event names, or resumable framing.
    """

    if isinstance(chunk, bytes):
        text = chunk.decode("utf-8", errors="replace")
    else:
        text = str(chunk)
    parser = SSEParser()
    framed = text
    first = framed.lstrip()
    # A local OpenAI-compatible server may return a bare JSON object (or
    # plain text) instead of SSE framing.  Treat it as one data event.
    if first and not first.startswith(":") and not (
        first.startswith("data:")
        or first.startswith("event:")
        or first.startswith("id:")
        or first.startswith("retry:")
    ):
        framed = "data: " + framed
    if framed and not framed.endswith(("\n", "\r")):
        framed += "\n"
    events = parser.feed(framed + "\n")
    event = events[-1] if events else None
    if event is None:
        return text, None, StreamEvent(kind="comment", raw_data=text)
    return text, event, decode_openai_event(event)


@dataclass
class StreamingReply:
    """The model answer and its lifecycle, kept apart from presentation.

    ``raw_text`` is exactly what the model produced.  ``render_text`` may add
    a temporary closing code fence so an in-progress preview remains
    renderable; that addition is never stored in ``raw_text`` or archives.
    """

    raw_text: str = ""
    reasoning_text: str = ""
    status: str = "streaming"  # streaming | complete | interrupted | error
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    last_event_id: Optional[str] = None
    retry: Optional[int] = None
    unconfirmed_data: str = ""
    unconfirmed_text: str = ""
    events_received: int = 0

    def apply(self, event: StreamEvent) -> None:
        self.events_received += 1
        if event.event is not None and event.event.id is not None:
            self.last_event_id = event.event.id
        if event.event is not None and event.event.retry is not None:
            self.retry = event.event.retry

        if event.kind == "comment":
            return
        if event.kind == "chunk":
            self.raw_text += event.content
            self.reasoning_text += event.reasoning_content
            if event.finish_reason is not None:
                self.finish_reason = event.finish_reason
                if event.finish_reason == "stop":
                    self.status = "complete"
                elif event.finish_reason in {"length", "content_filter"}:
                    self.status = "error"
                    self.error = f"finish_reason: {event.finish_reason}"
            return
        if event.kind == "done":
            self.status = "complete"
            self.finish_reason = event.finish_reason or "stop"
            return
        if event.kind == "error":
            self.status = "error"
            self.error = event.error or "stream error"
            self.finish_reason = event.finish_reason
            return
        # invalid/unknown events do not add content, but they do not discard
        # the text already confirmed either.

    def mark_interrupted(
        self,
        unconfirmed_data: str = "",
        unconfirmed_event: Optional[SSEEvent] = None,
    ) -> None:
        if self.status != "error":
            self.status = "interrupted"
        self.unconfirmed_data = unconfirmed_data
        if unconfirmed_event is not None:
            interpreted = decode_openai_event(unconfirmed_event)
            self.unconfirmed_text = interpreted.content

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def can_resume(self) -> bool:
        return self.status in {"streaming", "interrupted"}

    def resume_headers(self) -> Dict[str, str]:
        """Headers suitable for an SSE reconnect request."""

        headers: Dict[str, str] = {"Accept": "text/event-stream"}
        if self.last_event_id is not None:
            headers["Last-Event-ID"] = self.last_event_id
        return headers

    def render_text(self) -> str:
        # Imported lazily so this module remains dependency-free.
        from shared_utils.advanced_markdown_format import close_up_code_segment_during_stream

        return close_up_code_segment_during_stream(self.raw_text)

    def provisional_text(self) -> str:
        """Raw text plus the last unconfirmed fragment, for display only."""

        return self.raw_text + self.unconfirmed_text

    def snapshot(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "reasoning_text": self.reasoning_text,
            "status": self.status,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "last_event_id": self.last_event_id,
            "unconfirmed_data": self.unconfirmed_data,
            "unconfirmed_text": self.unconfirmed_text,
        }

    @classmethod
    def restore(cls, state: Dict[str, Any]) -> "StreamingReply":
        return cls(
            raw_text=state.get("raw_text", ""),
            reasoning_text=state.get("reasoning_text", ""),
            status=state.get("status", "interrupted"),
            finish_reason=state.get("finish_reason"),
            error=state.get("error"),
            last_event_id=state.get("last_event_id"),
            unconfirmed_data=state.get("unconfirmed_data", ""),
            unconfirmed_text=state.get("unconfirmed_text", ""),
        )


class StreamedText(str):
    """A string result that still carries the stream lifecycle metadata.

    Model bridges historically return ``str`` from their
    ``predict_no_ui_long_connection`` functions.  Keeping that API while
    exposing ``stream_state`` lets callers check whether a reply was complete
    or interrupted without changing every plugin in the repository.
    """

    def __new__(cls, value: str, stream_state: Optional[Dict[str, Any]] = None):
        obj = str.__new__(cls, value)
        obj.stream_state = stream_state or {}
        return obj


def openai_chunk_to_compat(data: str) -> tuple[Optional[Dict[str, Any]], StreamEvent]:
    """Decode one payload for the legacy ``decode_chunk`` bridges."""

    interpreted = decode_sse_data(data)
    payload: Optional[Dict[str, Any]] = None
    stripped = data.strip()
    if stripped and stripped != "[DONE]":
        try:
            candidate = json.loads(stripped)
        except (TypeError, ValueError):
            candidate = None
        if isinstance(candidate, dict):
            payload = candidate
    return payload, interpreted


__all__ = [
    "SSEEvent",
    "SseEvent",
    "SSEParser",
    "StreamEvent",
    "StreamingReply",
    "StreamedText",
    "decode_openai_event",
    "decode_sse_data",
    "openai_chunk_to_compat",
    "parse_sse_events",
    "parse_sse_line",
]

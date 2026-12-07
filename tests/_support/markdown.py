"""Tiny ``markdown`` stand-in used only by the offline test-suite.

The project renders chat messages with the full ``Markdown`` package plus
``pymdownx`` extensions.  Those wheels are unavailable in the sandbox, but the
behaviour the streaming work cares about (fenced code blocks, paragraphs and
inline markup) is small enough to reproduce with the standard library.  Real
deployments keep using the genuine package declared in ``requirements.txt``.
"""

from __future__ import annotations

import html as _html
import re


_FENCE_RE = re.compile(
    r"^```([^\n]*)\n(.*?)```[ \t]*$",
    flags=re.DOTALL,
)


def _render_inline(text: str) -> str:
    escaped = _html.escape(text, quote=False)
    escaped = re.sub(
        r"`([^`]+)`",
        lambda m: "<code>" + m.group(1) + "</code>",
        escaped,
    )
    escaped = re.sub(
        r"\*\*([^*]+)\*\*",
        lambda m: "<strong>" + m.group(1) + "</strong>",
        escaped,
    )
    return escaped


def _render_fence(language: str, body: str) -> str:
    lang = language.strip().split()[0] if language.strip() else ""
    cls = f' class="language-{lang}"' if lang else ""
    return (
        '<div class="codehilite"><pre>'
        f"<code{cls}>"
        + _html.escape(body, quote=False)
        + "</code></pre></div>"
    )


def markdown(text="", extensions=None, extension_configs=None, **kwargs):
    """Render the subset of Markdown exercised by the streaming tests."""

    if not isinstance(text, str):
        text = "" if text is None else str(text)
    fence = _FENCE_RE.match(text.strip("\n"))
    if fence is not None and fence.group(0).strip("\n") == text.strip("\n"):
        return _render_fence(fence.group(1), fence.group(2))

    blocks = []
    for raw_block in re.split(r"\n{2,}", text.strip("\n")):
        block = raw_block.strip("\n")
        if not block:
            continue
        fence = _FENCE_RE.match(block)
        if fence is not None:
            blocks.append(_render_fence(fence.group(1), fence.group(2)))
            continue
        lines = block.split("\n")
        rendered_lines = []
        for line in lines:
            heading = re.match(r"^(#{1,6})\s+(.*)$", line)
            if heading:
                level = len(heading.group(1))
                rendered_lines.append(
                    f"<h{level}>{_render_inline(heading.group(2))}</h{level}>"
                )
            else:
                rendered_lines.append(_render_inline(line))
        blocks.append("<p>" + "<br />\n".join(rendered_lines) + "</p>")
    return "\n".join(blocks)


class Markdown:
    def __init__(self, *args, **kwargs):
        pass

    def render(self, text):
        return markdown(text)

    def convert(self, text):
        return markdown(text)

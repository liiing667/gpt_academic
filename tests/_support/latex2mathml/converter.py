"""Minimal TeX -> MathML stand-in (keeps the source text in an annotation)."""

from __future__ import annotations

from xml.sax.saxutils import escape


def convert(content, *args, **kwargs):
    display = kwargs.get("display")
    open_tag = "<math display='block'>" if display else "<math>"
    return f"{open_tag}<semantics><annotation encoding='application/x-tex'>{escape(content)}</annotation></semantics></math>"

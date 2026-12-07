"""Minimal ``gradio`` stand-in for offline import of the model bridges."""

from __future__ import annotations


class Request:  # pragma: no cover - structural placeholder
    username = None
    client = type("client", (), {"host": "127.0.0.1"})()


def update(*args, **kwargs):
    return kwargs


class _Component:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs


Chatbot = _Component
Textbox = _Component
Button = _Component
Dropdown = _Component
File = _Component
Slider = _Component
State = _Component
Accordion = _Component
Tab = _Component
TabItem = _Component
Row = _Component
Column = _Component
Group = _Component
Markdown = _Component
HTML = _Component
Audio = _Component
Video = _Component
Image = _Component
Checkbox = _Component
Number = _Component
DataFrame = _Component
Gallery = _Component

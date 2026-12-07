"""Minimal ``pydantic`` stand-in for offline plugin-template imports.

Only the tiny declarative subset used by ``plugin_class_template`` is needed;
real environments use the genuine pydantic wheel from requirements.txt.
"""

from __future__ import annotations

import json


class FieldInfo:
    def __init__(self, default=None, description=None):
        self.default = default
        self.description = description


def Field(default=None, description=None, **kwargs):
    return FieldInfo(default=default, description=description)


class BaseModel:
    def __init__(self, **kwargs):
        for name, value in type(self).__dict__.items():
            if isinstance(value, FieldInfo):
                setattr(self, name, kwargs.get(name, value.default))
        for name, value in kwargs.items():
            setattr(self, name, value)

    def model_dump(self):
        return {
            name: getattr(self, name)
            for name in vars(self)
            if not name.startswith("_")
        }

    def model_dump_json(self):
        return json.dumps(self.model_dump(), ensure_ascii=False)

    def dict(self):  # pydantic v1 spelling
        return self.model_dump()

    def json(self):  # pydantic v1 spelling
        return self.model_dump_json()

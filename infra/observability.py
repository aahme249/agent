import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    name: str
    start: float
    end: float | None = None
    attrs: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def duration_ms(self) -> float | None:
        if self.end is None:
            return None
        return (self.end - self.start) * 1000


class ObservabilityLayer:
    def __init__(self) -> None:
        self._enabled = bool(os.environ.get("LOG_SPANS"))
        self._spans: list[Span] = []

    def log(self, level: str, msg: str, **attrs: Any) -> None:
        if not self._enabled:
            return
        record = {"ts": time.time(), "level": level, "msg": msg, **attrs}
        print(json.dumps(record), flush=True)

    @contextmanager
    def span(self, name: str, **attrs: Any):
        s = Span(name=name, start=time.time(), attrs=attrs)
        self._spans.append(s)
        try:
            yield s
        finally:
            s.end = time.time()
            if self._enabled:
                record = {
                    "span": name,
                    "duration_ms": s.duration_ms(),
                    **attrs,
                }
                print(json.dumps(record), flush=True)

    def all_spans(self) -> list[Span]:
        return list(self._spans)

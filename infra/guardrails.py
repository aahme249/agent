import re


class GuardrailViolation(Exception):
    pass


_PII_PATTERNS = [
    # email
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    # SSN
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # credit card (basic 16-digit)
    re.compile(r"\b(?:\d[ -]?){15,16}\d\b"),
]

_MAX_INPUT_CHARS = 100_000


class Guardrails:
    def input_check(self, text: str) -> str:
        if len(text) > _MAX_INPUT_CHARS:
            raise GuardrailViolation(
                f"Input length {len(text)} exceeds limit {_MAX_INPUT_CHARS}"
            )
        return text

    def output_check(self, text: str) -> str:
        for pattern in _PII_PATTERNS:
            text = pattern.sub("[REDACTED]", text)
        return text

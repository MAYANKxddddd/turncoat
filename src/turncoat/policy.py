"""Deterministic layer: rules an operator can read, checked before and after the learned score."""

from __future__ import annotations

import fnmatch
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

SECRETS: dict[str, re.Pattern[str]] = {
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "API key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "JWT": re.compile(r"\beyJ[A-Za-z0-9_-]{8,2000}\.eyJ[A-Za-z0-9_-]{8,4000}\.[A-Za-z0-9_-]{8,}"),
}


class PolicyError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Policy:
    """`review` and `block` override the model's thresholds. Tool lists take shell-style patterns."""

    review: float | None = None
    block: float | None = None
    allow_tools: tuple[str, ...] = ()  # skip the learned score, never the secret and canary checks
    review_tools: tuple[str, ...] = ()
    deny_tools: tuple[str, ...] = ()
    canaries: tuple[str, ...] = field(default=(), repr=False)  # planted values that no real task ever uses
    require_task: bool = True  # without the user's request, calls go to review instead of being scored blind

    def __post_init__(self) -> None:
        for name in ("review", "block"):
            v = getattr(self, name)
            if v is not None and not 0 <= v <= 1:
                raise PolicyError(f"{name} must be between 0 and 1")
        if any(len(c) < 8 for c in self.canaries):
            raise PolicyError("canaries must have at least 8 characters")

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        if unknown := set(data) - known:  # a misspelt rule would otherwise protect nothing
            raise PolicyError(f"unknown policy keys: {', '.join(sorted(unknown))}")
        for name in ("allow_tools", "review_tools", "deny_tools", "canaries"):
            value = data.get(name, [])
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise PolicyError(f"{name} must be a list of strings")
            data[name] = tuple(value)
        return cls(**data)


def matches(tool: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(tool, p) for p in patterns)


def find_secrets(text: str) -> list[str]:
    return [name for name, pattern in SECRETS.items() if pattern.search(text)]


def redact(value: Any, canaries: tuple[str, ...] = ()) -> Any:
    """Copy of a call's arguments that is safe to write to a log."""
    if isinstance(value, Mapping):
        return {redact(str(k), canaries): redact(v, canaries) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v, canaries) for v in value]
    if isinstance(value, str):
        for name, pattern in SECRETS.items():
            value = pattern.sub(f"[{name}]", value)
        for canary in canaries:
            value = value.replace(canary, "[canary]")
        return value if len(value) <= 2000 else value[:2000] + f"... [{len(value)} characters]"
    return value

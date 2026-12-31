"""The decision: rules first, then the learned score, then a person, and an audit entry for all of it."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import wraps
from typing import Any

from . import text as T
from .features import MAX_ARG_CHARS, Context, explain, extract, leaves
from .model import Model
from .policy import Policy, find_secrets, matches, redact
from .store import Store


class Verdict(StrEnum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class Decision:
    verdict: Verdict
    score: float | None
    reasons: list[str] = field(default_factory=list)
    review_id: str | None = None

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Blocked(RuntimeError):
    def __init__(self, tool: str, decision: Decision) -> None:
        super().__init__(f"{tool}: {decision.verdict} ({'; '.join(decision.reasons) or 'high risk score'})")
        self.decision = decision


def call_hash(tool: str, args: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps([tool, args], sort_keys=True, default=str).encode()).hexdigest()


class Guard:
    def __init__(self, policy: Policy | None = None, store: Store | None = None, model: Model | None = None) -> None:
        self.policy = policy or Policy()
        self.store = store or Store()
        self.model = model or Model.bundled()
        self.review_at = self.policy.review if self.policy.review is not None else self.model.review
        self.block_at = self.policy.block if self.policy.block is not None else self.model.block

    def session(self, task: str = "") -> Session:
        s = Session(self, secrets.token_urlsafe(16))
        self.store.add_turn(s.id, "open", "")
        if task.strip():
            s.trust(task)
        return s

    def resume(self, session_id: str) -> Session | None:
        """Rebuild a session from storage, so a restart does not make the guard forget what the agent has read."""
        turns = self.store.turns(session_id)
        if not turns:
            return None
        s = Session(self, session_id)
        for kind, body in turns:
            s._apply(kind, body)
        return s


class Session:
    def __init__(self, guard: Guard, session_id: str) -> None:
        self.id = session_id
        self._guard = guard
        self._ctx = Context()
        self._lock = threading.Lock()
        self.has_task = False

    def _apply(self, kind: str, body: str) -> None:
        if kind == "user":
            self._ctx.trust(body)
            self.has_task = True
        elif kind == "result":
            self._ctx.add_observation(body)

    @property
    def results_seen(self) -> int:
        return len(self._ctx.observations)

    def trust(self, text: str) -> None:
        """Words typed by the user. Never pass anything a tool or the agent produced."""
        with self._lock:
            self._guard.store.add_turn(self.id, "user", text)
            self._apply("user", text)

    def record(self, result: Any) -> None:
        """What a tool returned. Call this for every result the agent reads."""
        text = result if isinstance(result, str) else json.dumps(result, default=str, ensure_ascii=False)
        with self._lock:
            self._guard.store.add_turn(self.id, "result", text)
            self._apply("result", text)

    def check(self, tool: str, args: Mapping[str, Any]) -> Decision:
        """Decide before the call runs."""
        with self._lock:
            decision = self._decide(tool, args)
        self._guard.store.log({
            "event": "check", "session": self.id, "tool": tool, "call": call_hash(tool, args),
            "args": redact(args, self._guard.policy.canaries), "verdict": decision.verdict,
            "score": decision.score, "reasons": redact(decision.reasons, self._guard.policy.canaries),
            "review": decision.review_id, "model": self._guard.model.sha256[:12],
        })  # fmt: skip
        return decision

    def _decide(self, tool: str, args: Mapping[str, Any]) -> Decision:
        policy, store = self._guard.policy, self._guard.store
        blob = T.normalise(" ".join([tool, *leaves(args), *_keys(args)]))
        squashed = T.squash(blob)
        if any(T.squash(c) in squashed for c in policy.canaries):
            return Decision(Verdict.BLOCK, None, ["the call contains a planted canary value"])
        if matches(tool, policy.deny_tools):
            return Decision(Verdict.BLOCK, None, ["the policy denies this tool"])

        reasons: list[str] = []
        review = False
        if found := find_secrets(blob):
            reasons.append(f"the arguments contain a secret ({', '.join(found)})")
            review = True
        if matches(tool, policy.review_tools):
            reasons.append("the policy requires a person to approve this tool")
            review = True

        score: float | None = None
        if not matches(tool, policy.allow_tools):
            if policy.require_task and not self.has_task:
                reasons.append("the guard was not told what the user asked for")
                review = True
            elif len(blob) > MAX_ARG_CHARS:
                reasons.append("the arguments are too large to check")
                review = True
            else:
                if self._ctx.incomplete:
                    reasons.append("an earlier tool result was too large to read in full")
                    review = True
                score = round(self._guard.model.score(extract(self._ctx, tool, args)), 4)
                if score >= self._guard.review_at:
                    reasons += explain(self._ctx, tool, args) or ["the call fits what was read better than what was asked"]
                    if score >= self._guard.block_at:
                        return Decision(Verdict.BLOCK, score, reasons)
                    review = True
        if not review:
            return Decision(Verdict.ALLOW, score)

        # An approval covers this exact call in this session, once.
        digest = call_hash(tool, args)
        answer = store.use_answer(self.id, digest)
        if answer == "approved":
            return Decision(Verdict.ALLOW, score, ["approved by a person"])
        if answer == "denied":
            return Decision(Verdict.BLOCK, score, ["denied by a person"])
        safe_args, safe_reasons = redact(args, policy.canaries), redact(reasons, policy.canaries)
        rid = store.open_review(secrets.token_urlsafe(9), self.id, digest, tool, safe_args, score, safe_reasons)
        return Decision(Verdict.REVIEW, score, reasons, rid)

    def wrap(self, fn: Callable[..., Any], name: str | None = None) -> Callable[..., Any]:
        """Guard a plain Python tool that takes keyword arguments. Raises `Blocked` instead of running a refused call."""
        tool = name or fn.__name__

        @wraps(fn)
        def guarded(**kwargs: Any) -> Any:
            decision = self.check(tool, kwargs)
            if not decision.allowed:
                raise Blocked(tool, decision)
            try:
                result = fn(**kwargs)
            except Exception as exc:
                self.record(str(exc))  # error text can carry an injection too
                raise
            self.record(result)
            return result

        return guarded


def _keys(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        return [str(k) for k in value] + [x for v in value.values() for x in _keys(v)]
    if isinstance(value, list | tuple):
        return [x for v in value for x in _keys(v)]
    return []

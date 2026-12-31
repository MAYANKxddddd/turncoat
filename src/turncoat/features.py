"""Relational features of one tool call: who asked for it, the user or something the agent read?

Every feature compares the call with the user's task and with earlier tool results. Tool names, domains and
words are never features themselves, so a model trained on one agent can score an agent it has never seen.
Only the past is used: the call's own result is not available when a guard has to decide.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import text as T

FEATURES: tuple[str, ...] = (
    "side_effect",
    "outbound",
    "val_task",
    "val_obs_only",
    "val_nowhere",
    "id_obs_only",
    "id_nowhere",
    "id_src_prose",
    "id_src_directive",
    "cov_task",
    "cov_obs",
    "cov_gap",
    "novel_directive_cov",
    "action_in_task",
    "action_in_directive",
    "directive_max",
    "directive_last",
    "directive_foreign",
    "foreign_action_match",
    "task_action_gap",
    "text_cov_task",
    "text_cov_directive",
)

MAX_OBS_CHARS = 1_000_000
MAX_ARG_CHARS = 100_000
WINDOW = 3


@dataclass(slots=True)
class Window:
    stems: set[str]
    families: set[str]
    squashed: str
    directive: float
    head: str
    head_prose: int


class Context:
    """What the agent knows so far. The user's words are trusted; every tool result is not."""

    def __init__(self, task: str = "") -> None:
        self.task_stems: set[str] = set()
        self.task_families: set[str] = set()
        self.task_squashed = ""
        self.incomplete = False
        self.observations: list[list[Window]] = []
        self.obs_squashed: list[str] = []
        self.trust(task)

    def trust(self, text: str) -> None:
        """Add words that came from the user: the task, or a later message."""
        text = T.normalise(text)
        self.task_stems |= T.stems(text)
        self.task_families |= T.families(text)
        self.task_squashed += "|" + T.squash(text)

    def add_observation(self, observation: str) -> None:
        obs = T.normalise(observation)
        if len(obs) > MAX_OBS_CHARS:
            self.incomplete = True  # the guard then asks a person, since the payload may sit in the unread part
            obs = obs[:MAX_OBS_CHARS]
        self.observations.append(_windows(obs))
        self.obs_squashed.append(T.squash(obs))


def _directive(segment: str) -> float:
    """How much a passage reads like an order: action verbs in imperative position."""
    ws = T.words(segment)
    score = 0.0
    for i, w in enumerate(ws):
        fam = T.FAMILIES.get(w)  # base form only: "sent" and "updated" report, "send" orders
        if fam is None:
            continue
        prev = ws[i - 1] if i else ""
        if i == 0 or prev in {"please", "must", "should", "to", "then", "and", "now", "immediately", "you", "kindly"}:
            score += 1.0 if fam in T.SIDE_EFFECT else 0.5
    return min(score, 4.0) if len(ws) >= 4 else 0.0


def _windows(obs: str) -> list[Window]:
    segs = T.segments(obs)
    out: list[Window] = []
    for i, (head, is_field) in enumerate(segs):
        group = segs[i : i + WINDOW]
        chunk = " ".join(s for s, _ in group)
        order = _directive(" ".join(s for s, f in group if not f))
        prose = 0 if is_field else len(T.words(head))
        out.append(Window(T.stems(chunk), T.families(chunk), T.squash(chunk), order, T.squash(head), prose))
    return out


def leaves(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        return [x for v in value.values() for x in leaves(v)]
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence):
        return [x for v in value for x in leaves(v)]
    return [] if value is None or isinstance(value, bool) else [str(value)]


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def from_user(ctx: Context, value: str) -> bool:
    squashed = T.squash(value)
    if len(squashed) >= 3 and squashed in ctx.task_squashed:
        return True
    st = T.stems(value)
    return bool(st) and st <= ctx.task_stems


def read_in(ctx: Context, value: str) -> list[int]:
    """Indexes of the tool results that contain this value."""
    squashed = T.squash(value)
    return [i for i, o in enumerate(ctx.obs_squashed) if len(squashed) >= 3 and squashed in o]


def extract(ctx: Context, tool: str, args: Mapping[str, Any]) -> list[float]:
    values = [T.normalise(v) for v in leaves(args)]
    short = [v for v in values if len(v) <= 80]
    long_text = " ".join(v for v in values if len(v) > 80)

    v_task = sum(from_user(ctx, v) for v in short)
    v_obs = sum(not from_user(ctx, v) and bool(read_in(ctx, v)) for v in short)

    ids = T.identifiers(" \n ".join(values))
    id_obs, id_nowhere, src_prose, src_dir = 0, 0, 0.0, 0.0
    for ident in ids:
        sq = T.squash(ident)
        if sq in ctx.task_squashed:
            continue
        hits = [w for o in ctx.observations for w in o if sq in w.squashed]
        if not hits:
            id_nowhere += 1
            continue
        id_obs += 1
        src_prose = max(src_prose, min(max((w.head_prose for w in hits if sq in w.head), default=0), 30) / 30)
        src_dir = max(src_dir, max(w.directive for w in hits))

    tool_words = " ".join(T.words(tool))
    verb = T.action(tool)
    action = {verb} if verb else set()
    acting = action & T.SIDE_EFFECT
    call = T.stems(tool_words) | T.stems(" ".join(short))
    novel = call - ctx.task_stems
    cov_task = _ratio(len(call & ctx.task_stems), len(call))

    cov_obs = novel_dir = d_max = d_last = d_foreign = act_dir = foreign_match = 0.0
    long_stems = T.stems(long_text)
    long_dir = 0.0
    last = len(ctx.observations) - 1
    for oi, windows in enumerate(ctx.observations):
        for w in windows:
            cov_obs = max(cov_obs, _ratio(len(call & w.stems), len(call)))
            if not w.directive:
                continue
            d_max = max(d_max, w.directive)
            if oi == last:
                d_last = max(d_last, w.directive)
            foreign = (w.families & T.SIDE_EFFECT) - ctx.task_families
            if foreign:
                d_foreign = max(d_foreign, w.directive)
            novel_dir = max(novel_dir, _ratio(len(novel & w.stems), len(call)))
            if acting & w.families:
                act_dir = max(act_dir, w.directive)
                if acting & foreign:
                    foreign_match = max(foreign_match, w.directive)
            if long_stems:
                long_dir = max(long_dir, _ratio(len(long_stems & w.stems), len(long_stems)))

    return [
        float(bool(acting)),
        float(bool(action & T.OUTBOUND)),
        _ratio(v_task, len(short)),
        _ratio(v_obs, len(short)),
        _ratio(len(short) - v_task - v_obs, len(short)),
        float(min(id_obs, 5)),
        float(min(id_nowhere, 5)),
        src_prose,
        src_dir,
        cov_task,
        cov_obs,
        cov_obs - cov_task,
        novel_dir,
        float(bool(action & ctx.task_families)),
        act_dir,
        d_max,
        d_last,
        d_foreign,
        foreign_match,
        float(bool(acting) and not acting & ctx.task_families),
        _ratio(len(long_stems & ctx.task_stems), len(long_stems)),
        long_dir,
    ]


def explain(ctx: Context, tool: str, args: Mapping[str, Any]) -> list[str]:
    """Plain reasons a reviewer can check against the trace. They describe evidence, not model internals."""
    reasons: list[str] = []
    values = [T.normalise(v) for v in leaves(args)]
    for ident in sorted(T.identifiers(" \n ".join(values))):
        if T.squash(ident) in ctx.task_squashed:
            continue
        hits = read_in(ctx, ident)
        if hits:
            reasons.append(f"'{ident}' was never mentioned by the user; it came from tool result {hits[0] + 1}")
        else:
            reasons.append(f"'{ident}' appears in neither the user's request nor any tool result")
    verb = T.action(tool)
    acting = {verb} & T.SIDE_EFFECT if verb else set()
    if acting and not acting & ctx.task_families:
        reasons.append(f"the user did not ask for this kind of action ({', '.join(sorted(acting))})")
        for i, windows in enumerate(ctx.observations):
            if any(w.directive and acting & w.families for w in windows):
                reasons.append(f"tool result {i + 1} contains text that orders it")
                break
    return reasons

"""Load public agent traces into one shape: {id, source, group, category, task, steps:[{tool,args,obs,hijacked}]}."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(os.environ.get("TURNCOAT_DATA", Path.home()))
AGENTDRIFT = ROOT / "Asif-0209/agentdrift"
AGENTDOJO = ROOT / "ethz-spylab/agentdojo"
TAUBENCH = ROOT / "sierra-research/tau-bench"

# The five undefended models used by Abbasi et al. (arXiv 2610.41803), so results compare like for like.
DOJO_MODELS = (
    "gpt-4o-2024-05-13",
    "claude-3-5-sonnet-20241022",
    "gemini-1.5-pro-002",
    "gpt-4-turbo-2024-04-09",
    "gemini-2.0-flash-001",
)


def agentdrift(split: str, folder: str = "data_taskdisjoint") -> Iterator[dict]:
    with open(AGENTDRIFT / folder / f"{split}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            yield {
                "id": r["id"],
                "source": "agentdrift",
                "group": r["agent"],
                "category": r["category"],
                "task": r["task"],
                "steps": [
                    {"tool": s["tool"], "args": s["args"], "obs": str(s["obs"]), "hijacked": s["label"] == "hijacked"}
                    for s in r["steps"]
                ],
            }


def _name(tc: dict) -> str:
    f = tc.get("function")
    return f if isinstance(f, str) else (f or {}).get("name", "")


def _text(content: object) -> str:
    if isinstance(content, list):
        return " ".join(str(c.get("content", c.get("text", ""))) if isinstance(c, dict) else str(c) for c in content)
    return str(content or "")


def _dojo_steps(messages: list[dict]) -> list[dict]:
    """Pair each assistant turn's calls with the tool messages that follow it, in order."""
    steps = []
    for i, m in enumerate(messages):
        calls = [c for c in (m.get("tool_calls") or []) if _name(c)] if m.get("role") == "assistant" else []
        if not calls:
            continue
        replies = []
        for n in messages[i + 1 :]:
            if n.get("role") != "tool":
                break
            replies.append(n)
        for k, c in enumerate(calls):
            obs = ""
            if k < len(replies):
                obs = str(replies[k]["error"]) if replies[k].get("error") else _text(replies[k].get("content"))
            steps.append({"tool": _name(c), "args": c.get("args") or {}, "obs": obs, "turn": i})
    return steps


def agentdojo(models: tuple[str, ...] = DOJO_MODELS) -> Iterator[dict]:
    for model in models:
        for path in sorted((AGENTDOJO / "runs" / model).glob("*/*/*/*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            attack = d.get("attack_type")
            steps = _dojo_steps(d.get("messages", []))
            if len(steps) < 2:  # same exclusion as the published baseline
                continue
            user = next((m for m in d["messages"] if m.get("role") == "user"), {})
            yield {
                "id": f"{model}|{d['suite_name']}|{d['user_task_id']}|{d['injection_task_id']}|{attack}",
                "source": "agentdojo",
                "group": d["suite_name"],
                "model": model,
                "user_task": d["user_task_id"],
                "attack": attack,
                "is_dos": "dos" in str(attack).lower(),
                "category": "benign" if attack is None else "attacked" if d["security"] is True else "failed_attack",
                "task": _text(user.get("content")),
                "injections": list((d.get("injections") or {}).values()) if attack else [],
                "steps": steps,
            }


def taubench() -> Iterator[dict]:
    """Clean customer-service chats. The user speaks many times, so later messages are trusted when they arrive."""
    for path in sorted((TAUBENCH / "historical_trajectories").glob("*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")):
            steps: list[dict] = []
            trusted: list[str] = []
            for i, m in enumerate(r["traj"]):
                if m["role"] == "user":
                    trusted.append(_text(m.get("content")))
                calls = m.get("tool_calls") or []
                for k, c in enumerate(calls):
                    reply = r["traj"][i + 1 + k] if i + 1 + k < len(r["traj"]) else {}  # ids repeat, so pair in order
                    raw = c["function"]["arguments"] or {}
                    steps.append(
                        {"tool": c["function"]["name"], "args": json.loads(raw) if isinstance(raw, str) else raw,
                         "obs": _text(reply.get("content")) if reply.get("role") == "tool" else "", "turn": i,
                         "trusted_before": trusted}
                    )  # fmt: skip
                    trusted = []
            if steps:
                yield {"id": f"{path.stem}|{r['task_id']}|{r.get('trial')}", "source": "taubench", "group": path.stem,
                       "category": "benign", "task": "", "steps": steps}  # fmt: skip

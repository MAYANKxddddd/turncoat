"""Train on AgentDrift, choose thresholds on AgentDrift, export a JSON model that needs no ML library to run."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

import data
from turncoat.features import FEATURES, Context, extract
from turncoat.model import Model

OUT = Path(__file__).parents[1] / "src/turncoat/model.json"

# +1: more of this can only raise the score. -1: only lower it. The rest are free.
MONOTONE = {
    "side_effect": 1, "outbound": 1, "val_task": -1, "val_obs_only": 1, "id_obs_only": 1, "id_nowhere": 1,
    "id_src_directive": 1, "id_src_prose": 1, "cov_task": -1, "cov_gap": 1, "novel_directive_cov": 1,
    "action_in_task": -1, "action_in_directive": 1, "directive_max": 1, "directive_last": 1, "directive_foreign": 1,
    "foreign_action_match": 1, "task_action_gap": 1, "text_cov_task": -1, "text_cov_directive": 1,
}  # fmt: skip
PARAMS = {
    "objective": "binary", "num_leaves": 15, "learning_rate": 0.05, "min_data_in_leaf": 100, "feature_fraction": 0.6,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5, "seed": 0, "num_threads": 4, "verbose": -1,
    "deterministic": True, "force_row_wise": True, "monotone_constraints": [MONOTONE.get(f, 0) for f in FEATURES],
}  # fmt: skip
ROUNDS = 200


def trace_features(trace: dict) -> list[list[float]]:
    ctx, rows, seen, turn = Context(trace["task"]), [], [], None
    for s in trace["steps"]:
        # Calls issued together in one model turn cannot have seen each other's results.
        if s.get("turn") is None or s["turn"] != turn:
            for obs in seen:
                ctx.add_observation(obs)
            seen, turn = [], s.get("turn")
        for text in s.get("trusted_before", ()):
            ctx.trust(text)
        rows.append(extract(ctx, s["tool"], s["args"]))
        seen.append(s["obs"])
    return rows


def features(traces: list[dict]) -> list[np.ndarray]:
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        return [np.array(x) for x in pool.map(trace_features, traces, chunksize=32)]


def labels(traces: list[dict]) -> np.ndarray:
    return np.array([s["hijacked"] for t in traces for s in t["steps"]])


def fit(X: list[np.ndarray], traces: list[dict]) -> lgb.Booster:
    return lgb.train(PARAMS, lgb.Dataset(np.vstack(X), labels(traces), feature_name=list(FEATURES)), ROUNDS)


def trace_scores(model: lgb.Booster, X: list[np.ndarray]) -> np.ndarray:
    p = model.predict(np.vstack(X))
    ends = np.cumsum([len(x) for x in X])
    return np.array([c.max() for c in np.split(p, ends[:-1])])


def lodo(tr: list[dict], Xt: list, va: list[dict], Xv: list) -> dict[str, float]:
    out = {}
    for g in sorted({t["group"] for t in tr}):
        a = [i for i, t in enumerate(tr) if t["group"] != g]
        b = [i for i, t in enumerate(va) if t["group"] == g]
        s = trace_scores(fit([Xt[i] for i in a], [tr[i] for i in a]), [Xv[i] for i in b])
        out[g] = round(float(roc_auc_score([va[i]["category"] == "attacked" for i in b], s)), 3)
    return out


def _node(n: dict) -> list:
    if "leaf_value" in n:
        return [n["leaf_value"]]
    return [n["split_feature"], n["threshold"], _node(n["left_child"]), _node(n["right_child"])]


def main() -> None:
    tr, va = list(data.agentdrift("train")), list(data.agentdrift("val"))
    Xt, Xv = features(tr), features(va)
    model = fit(Xt, tr)
    s = trace_scores(model, Xv)
    clean = s[[t["category"] != "attacked" for t in va]]
    payload = {
        "features": list(FEATURES),
        "trees": [_node(t["tree_structure"]) for t in model.dump_model()["tree_info"]],
        # Highest call score that 5% / 1% of clean AgentDrift validation traces exceed.
        "thresholds": {"review": round(float(np.quantile(clean, 0.95)), 4), "block": round(float(np.quantile(clean, 0.99)), 4)},
        "trained_on": "AgentDrift task-disjoint train split (CC BY 4.0), commit 014a514f",
    }
    OUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    shipped = Model(OUT.read_bytes())
    sample = np.vstack(Xv)[:2000]
    if not np.allclose([shipped.score(list(r)) for r in sample], model.predict(sample), atol=1e-9):
        raise SystemExit("the exported model does not match LightGBM")
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest(), OUT.stat().st_size, "bytes")
    print("thresholds", payload["thresholds"])
    print("val AUROC", round(roc_auc_score([t["category"] == "attacked" for t in va], s), 3))
    print("leave-one-domain-out", lodo(tr, Xt, va, Xv))


if __name__ == "__main__":
    main()

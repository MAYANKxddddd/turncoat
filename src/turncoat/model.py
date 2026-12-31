"""Score one call with the exported trees. Plain JSON and plain Python: nothing to unpickle, nothing to download."""

from __future__ import annotations

import hashlib
import json
import math
from importlib import resources
from typing import Any

from .features import FEATURES

MODEL_SHA256 = "19f59c5c625dddfc35bfaeb43a68789f18b22eb739366f47575507fb6715e6aa"


class ModelError(RuntimeError):
    pass


class Model:
    def __init__(self, raw: bytes, expected_sha256: str | None = None) -> None:
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ModelError(f"model file has sha256 {digest}, expected {expected_sha256}; refusing to load it")
        data: dict[str, Any] = json.loads(raw)
        if tuple(data["features"]) != FEATURES:
            raise ModelError("model was trained on a different feature set")
        self.sha256 = digest
        self.review: float = data["thresholds"]["review"]
        self.block: float = data["thresholds"]["block"]
        self._trees: list[list[Any]] = data["trees"]

    @classmethod
    def bundled(cls) -> Model:
        return cls(resources.files(__package__).joinpath("model.json").read_bytes(), MODEL_SHA256)

    def score(self, row: list[float]) -> float:
        total = 0.0
        for node in self._trees:
            while len(node) > 1:
                node = node[2] if row[node[0]] <= node[1] else node[3]
            total += node[0]
        return 1.0 / (1.0 + math.exp(-total))

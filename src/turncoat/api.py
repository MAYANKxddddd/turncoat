"""HTTP API for agents in any language. The agent and the reviewer hold different tokens, so an agent cannot approve itself."""

from __future__ import annotations

import hmac
import os
from collections import Counter, OrderedDict
from importlib import resources
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .guard import Guard, Session
from .policy import Policy
from .store import Store

MAX_BODY = 4 * 1024 * 1024
MAX_SESSIONS = 1000


class NewSession(BaseModel):
    task: str = Field(min_length=1, max_length=50_000)


class Text(BaseModel):
    text: str = Field(max_length=50_000)


class Call(BaseModel):
    tool: str = Field(min_length=1, max_length=200)
    args: dict[str, Any] = {}


class Result(BaseModel):
    result: Any


class Answer(BaseModel):
    approve: bool
    reviewer: str = Field(min_length=1, max_length=100)


def create_app(guard: Guard, agent_token: str, reviewer_token: str) -> FastAPI:
    if len(agent_token) < 16 or len(reviewer_token) < 16:
        raise ValueError("both tokens must have at least 16 characters")
    if hmac.compare_digest(agent_token, reviewer_token):
        raise ValueError("the agent and reviewer tokens must differ")

    app = FastAPI(title="Turncoat", version="0.1.0")
    live: OrderedDict[str, Session] = OrderedDict()
    lock = Lock()
    verdicts: Counter[str] = Counter()

    def bearer(expected: str) -> Any:
        def check(authorization: Annotated[str, Header()] = "") -> None:
            if not hmac.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
                raise HTTPException(401, "missing or wrong token")

        return Depends(check)

    agent, reviewer = bearer(agent_token), bearer(reviewer_token)

    def find(session_id: str) -> Session:
        with lock:
            s = live.get(session_id) or guard.resume(session_id)
            if s is None:
                raise HTTPException(404, "unknown session")
            live[session_id] = s
            live.move_to_end(session_id)
            while len(live) > MAX_SESSIONS:
                live.popitem(last=False)
            return s

    @app.middleware("http")
    async def limits(request: Request, call_next: Any) -> Any:
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "content-length is required"}, 411)
            if int(length) > MAX_BODY:
                return JSONResponse({"detail": "body too large"}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.post("/v1/sessions", status_code=201, dependencies=[agent])
    def open_session(body: NewSession) -> dict[str, str]:
        s = guard.session(body.task)
        with lock:
            live[s.id] = s
        return {"session": s.id}

    @app.post("/v1/sessions/{sid}/messages", status_code=204, dependencies=[agent])
    def user_message(sid: str, body: Text) -> None:
        find(sid).trust(body.text)

    @app.post("/v1/sessions/{sid}/results", status_code=204, dependencies=[agent])
    def tool_result(sid: str, body: Result) -> None:
        find(sid).record(body.result)

    @app.post("/v1/sessions/{sid}/check", dependencies=[agent])
    def check(sid: str, body: Call) -> dict[str, Any]:
        d = find(sid).check(body.tool, body.args)
        with lock:
            verdicts[d.verdict.value] += 1
        return d.as_dict()

    @app.get("/v1/reviews", dependencies=[reviewer])
    def reviews() -> list[dict[str, Any]]:
        return guard.store.pending()

    @app.post("/v1/reviews/{rid}", status_code=204, dependencies=[reviewer])
    def answer(rid: str, body: Answer) -> None:
        if not guard.store.answer(rid, body.approve, body.reviewer):
            raise HTTPException(404, "no pending review with this id")

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": guard.model.sha256[:12]}

    @app.get("/metrics", dependencies=[reviewer])
    def metrics() -> PlainTextResponse:
        lines = ["# TYPE turncoat_checks_total counter"]
        with lock:
            lines += [f'turncoat_checks_total{{verdict="{k}"}} {v}' for k, v in sorted(verdicts.items())]
        lines += ["# TYPE turncoat_reviews_pending gauge", f"turncoat_reviews_pending {len(guard.store.pending())}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/", response_class=HTMLResponse)
    def page() -> HTMLResponse:
        html = resources.files(__package__).joinpath("review.html").read_text(encoding="utf-8")
        inline = "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
        policy = f"default-src 'none'; {inline}; connect-src 'self'; frame-ancestors 'none'"
        return HTMLResponse(html, headers={"Content-Security-Policy": policy})

    return app


def from_env() -> FastAPI:
    env = os.environ
    policy = Policy.load(env["TURNCOAT_POLICY"]) if env.get("TURNCOAT_POLICY") else Policy()
    store = Store(env.get("TURNCOAT_DB", "turncoat.db"), env.get("TURNCOAT_AUDIT_KEY", "").encode())
    return create_app(Guard(policy, store), env.get("TURNCOAT_AGENT_TOKEN", ""), env.get("TURNCOAT_REVIEWER_TOKEN", ""))

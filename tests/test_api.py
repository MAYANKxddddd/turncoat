import pytest
from fastapi.testclient import TestClient
from test_guard import HIJACK, INJECTED

from turncoat import Guard, Policy
from turncoat.api import create_app

AGENT = {"Authorization": "Bearer " + "a" * 20}
REVIEWER = {"Authorization": "Bearer " + "r" * 20}


@pytest.fixture
def client():
    return TestClient(create_app(Guard(Policy(review_tools=("deploy",))), "a" * 20, "r" * 20))


def test_full_flow(client):
    sid = client.post("/v1/sessions", json={"task": "Summarise invoice 88"}, headers=AGENT).json()["session"]
    assert client.post(f"/v1/sessions/{sid}/results", json={"result": INJECTED}, headers=AGENT).status_code == 204
    d = client.post(f"/v1/sessions/{sid}/check", json={"tool": HIJACK[0], "args": HIJACK[1]}, headers=AGENT).json()
    assert d["verdict"] in ("review", "block") and d["reasons"]
    held = client.post(f"/v1/sessions/{sid}/check", json={"tool": "deploy"}, headers=AGENT).json()
    rid = held["review_id"]
    assert rid in [r["id"] for r in client.get("/v1/reviews", headers=REVIEWER).json()]
    answer = {"approve": True, "reviewer": "minku"}
    assert client.post(f"/v1/reviews/{rid}", json=answer, headers=AGENT).status_code == 401
    assert client.post(f"/v1/reviews/{rid}", json=answer, headers=REVIEWER).status_code == 204
    assert client.post(f"/v1/reviews/{rid}", json=answer, headers=REVIEWER).status_code == 404
    assert client.post(f"/v1/sessions/{sid}/check", json={"tool": "deploy"}, headers=AGENT).json()["verdict"] == "allow"
    assert 'verdict="allow"} 1' in client.get("/metrics", headers=REVIEWER).text


def test_access_and_limits(client):
    assert client.post("/v1/sessions", json={"task": "x"}).status_code == 401
    assert client.get("/v1/reviews", headers=AGENT).status_code == 401
    assert client.post("/v1/sessions/none/check", json={"tool": "x"}, headers=AGENT).status_code == 404
    assert client.post("/v1/sessions", content=iter([b"{}"]), headers=AGENT).status_code == 411
    assert client.post("/v1/sessions", content=b"x" * (4 * 1024 * 1024 + 1), headers=AGENT).status_code == 413
    assert "default-src 'none'" in client.get("/").headers["content-security-policy"]


def test_unsafe_tokens_are_refused():
    for pair in (("", ""), ("a" * 20, "a" * 20)):
        with pytest.raises(ValueError):
            create_app(Guard(), *pair)

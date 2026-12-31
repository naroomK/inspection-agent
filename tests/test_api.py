"""The HTTP trigger, with the agent stubbed out."""

import cv2
import pytest
from fastapi.testclient import TestClient

import triggers.api as api
from agent.loop import RunResult
from conftest import make_board


@pytest.fixture
def client(monkeypatch):
    def fake_run(image, name, **kw):
        return RunResult(
            report={"image": name, "verdict": "PASS", "summary": "clean",
                    "recommended_action": "ship", "regions": [],
                    "escalations": [], "detector": {}},
            turns=2, seconds=1.0, input_tokens=10, output_tokens=5)
    monkeypatch.setattr(api, "run_inspection", fake_run)
    return TestClient(api.app)


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_inspect_accepts_an_upload(client):
    ok, buf = cv2.imencode(".png", make_board())
    r = client.post("/inspect",
                    files={"file": ("board.png", buf.tobytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["verdict"] == "PASS"
    assert r.json()["report"]["image"] == "board.png"


def test_inspect_rejects_a_non_image(client):
    r = client.post("/inspect",
                    files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_inspect_rejects_an_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    ok, buf = cv2.imencode(".png", make_board())
    r = client.post("/inspect",
                    files={"file": ("b.png", buf.tobytes(), "image/png")})
    assert r.status_code == 413

import json

import pytest
from fastapi.testclient import TestClient

import main
from controllers import analyze as analyze_controller
from models.analyze import TranscriptAnalysis
from tests.test_llm import ANALYSIS
from utils import auth

client = TestClient(main.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("header, status", [(None, 422), ("wrong", 401)])
def test_internal_routes_reject_missing_or_wrong_secret(monkeypatch, header, status):
    monkeypatch.setattr(auth, "KORAS_INTERNAL_SECRET", "right")
    headers = {"x-koras-secret": header} if header else {}

    response = client.post("/generate-daily-plan", json={}, headers=headers)

    assert response.status_code == status


def test_internal_routes_fail_closed_when_secret_unset(monkeypatch):
    monkeypatch.setattr(auth, "KORAS_INTERNAL_SECRET", "")

    response = client.post("/generate-daily-plan", json={}, headers={"x-koras-secret": ""})

    assert response.status_code == 401


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replace ffmpeg, Praat, Whisper and Claude with fixed results."""
    words = " ".join(["word"] * 130)
    features = {"duration": 60.0, "std_f0": 50.0, "mean_f0": 180.0, "hnr": 20.0,
                "pause_count": 2, "long_pause_count": 0}
    state = {"transcript": words, "coach_error": None}

    async def transcribe(_wav):
        return {"text": state["transcript"]}

    async def analyze_transcript(_text):
        return TranscriptAnalysis(**ANALYSIS)

    async def coach(_scores, _analysis):
        if state["coach_error"]:
            raise state["coach_error"]
        return "Great energy."

    monkeypatch.setattr(analyze_controller, "normalize_audio", lambda data, name: b"wav")
    monkeypatch.setattr(analyze_controller, "extract_features", lambda wav: features)
    monkeypatch.setattr(analyze_controller, "transcribe", transcribe)
    monkeypatch.setattr(analyze_controller, "analyze_transcript", analyze_transcript)
    monkeypatch.setattr(analyze_controller, "generate_coach_feedback", coach)
    return state


def _upload(data=b"audio-bytes"):
    return client.post("/analyze", files={"audio": ("clip.webm", data, "audio/webm")})


def test_analyze_happy_path(fake_pipeline):
    response = _upload()

    assert response.status_code == 200
    body = response.json()
    assert body["coach_feedback"] == "Great energy."
    assert body["metrics"]["words_per_minute"] == 130.0
    assert body["transcript_analysis"]["filler_analysis"]["rate_per_minute"] == 3.0
    assert set(body["scores"]) == {"pitch", "pace", "clarity", "resonance", "confidence", "overall"}


def test_analyze_rejects_empty_upload(fake_pipeline):
    assert _upload(b"").status_code == 400


def test_analyze_rejects_oversized_upload(fake_pipeline, monkeypatch):
    monkeypatch.setattr(analyze_controller, "MAX_UPLOAD_BYTES", 5)
    assert _upload(b"123456").status_code == 413


def test_analyze_rejects_too_few_words(fake_pipeline):
    fake_pipeline["transcript"] = "too short"
    response = _upload()

    assert response.status_code == 400
    assert "at least 10 words" in response.json()["detail"]


def test_analyze_falls_back_when_coach_feedback_fails(fake_pipeline):
    fake_pipeline["coach_error"] = RuntimeError("rate limited")
    response = _upload()

    assert response.status_code == 200
    assert response.json()["coach_feedback"].startswith("Nice work on this take.")

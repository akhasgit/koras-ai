import json
from types import SimpleNamespace

import pytest

from models.analyze import TranscriptAnalysis, VoiceScores
from services import llm

ANALYSIS = {
    "topic_summary": "A short self-introduction.",
    "filler_analysis": {"count": 3, "rate_per_minute": 6.0, "fillers_used": ["um", "like"],
                        "worst_sentences": ["Um, like, I think so."]},
    "phrasing_rewrites": [{"original": "I guess I'm good", "stronger": "I'm good", "why": "Drops the hedge."}],
    "clarity_issues": [],
    "confidence_markers": {"hedging_words": ["I guess"], "count": 1},
    "suggested_revision": "I'm good at this.",
}


class FakeAnthropic:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)])


async def test_analyze_transcript_parses_fenced_reply(monkeypatch):
    fake = FakeAnthropic("```json\n" + json.dumps(ANALYSIS) + "\n```")
    monkeypatch.setattr(llm, "anthropic_client", fake)

    result = await llm.analyze_transcript("Um, like, I think so.")

    assert result.filler_analysis.count == 3
    assert result.phrasing_rewrites[0].stronger == "I'm good"
    assert result.confidence_markers.hedging_words == ["I guess"]
    assert "Um, like, I think so." in fake.calls[0]["messages"][0]["content"]


async def test_analyze_transcript_reports_invalid_json(monkeypatch):
    monkeypatch.setattr(llm, "anthropic_client", FakeAnthropic("I could not analyse this."))

    with pytest.raises(RuntimeError, match="invalid JSON"):
        await llm.analyze_transcript("hello")


async def test_coach_feedback_strips_quotes(monkeypatch):
    analysis = TranscriptAnalysis(**ANALYSIS)
    scores = VoiceScores(pitch=70, pace=70, clarity=70, resonance=70, confidence=70, overall=70)
    fake = FakeAnthropic('"Slow down a little."')
    monkeypatch.setattr(llm, "anthropic_client", fake)

    assert await llm.generate_coach_feedback(scores, analysis) == "Slow down a little."
    assert "Filler words: 3" in fake.calls[0]["messages"][0]["content"]

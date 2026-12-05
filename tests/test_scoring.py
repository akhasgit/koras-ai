import pytest

from models.analyze import ConfidenceMarkers, FillerAnalysis, TranscriptAnalysis, VoiceScores
from services import scoring


def _analysis(fillers=0, hedges=0):
    return TranscriptAnalysis(
        topic_summary="",
        filler_analysis=FillerAnalysis(count=fillers, rate_per_minute=0, fillers_used=[], worst_sentences=[]),
        phrasing_rewrites=[],
        clarity_issues=[],
        confidence_markers=ConfidenceMarkers(hedging_words=[], count=hedges),
        suggested_revision="",
    )


def _features(duration=60.0, std_f0=50.0, hnr=20.0):
    return {"duration": duration, "std_f0": std_f0, "mean_f0": 180.0, "hnr": hnr,
            "pause_count": 3, "long_pause_count": 1}


def test_weights_sum_to_one():
    assert sum(scoring.SCORE_WEIGHTS.values()) == pytest.approx(1.0)
    assert sum(scoring.INTERVIEW_SCORE_WEIGHTS.values()) == pytest.approx(1.0)


def test_weighted_overall_defaults_missing_dimensions_to_50():
    assert scoring.weighted_overall({}) == 50
    assert scoring.weighted_overall({k: 100 for k in scoring.SCORE_WEIGHTS}) == 100


@pytest.mark.parametrize(
    "score, band",
    [(100, 9.0), (92, 9.0), (91, 8.5), (72, 7.0), (65, 6.5), (45, 5.0), (38, 4.5), (0, 4.0)],
)
def test_score_to_band_boundaries(score, band):
    assert scoring.score_to_band(score) == band


def test_practice_band_averages_and_rounds_to_half():
    overall, per = scoring.compute_practice_band(
        {"fluencyCoherence": 92, "lexicalResource": 82, "grammarRangeAccuracy": 72, "pronunciation": 65}
    )
    assert per == {"fluencyCoherence": 9.0, "lexicalResource": 8.0,
                   "grammarRangeAccuracy": 7.0, "pronunciation": 6.5}
    assert overall == 7.5  # mean 7.625 rounds to the nearest half band


def test_ideal_delivery_scores_100():
    # 130 words in 60 s is the target pace; std_f0 50 Hz and HNR 20 dB hit the caps.
    transcript = {"text": " ".join(["word"] * 130)}
    scores, metrics = scoring.compute_voice_scores(_features(), transcript, _analysis())

    assert scores == VoiceScores(pitch=100, pace=100, clarity=100, resonance=100, confidence=100, overall=100)
    assert metrics.words_per_minute == 130.0


def test_fillers_and_hedges_lower_clarity_and_confidence():
    transcript = {"text": " ".join(["word"] * 130)}
    scores, _ = scoring.compute_voice_scores(_features(), transcript, _analysis(fillers=4, hedges=5))

    assert scores.clarity == 40      # 4 fillers a minute x 15 points
    assert scores.confidence == 60   # 5 hedges x 8 points
    assert scores.overall < 100


def test_zero_duration_does_not_divide_by_zero():
    scores, metrics = scoring.compute_voice_scores(_features(duration=0, hnr=0), {"text": "hi"}, _analysis())

    assert metrics.words_per_minute == 0
    assert scores.pace == 50
    assert scores.resonance == 50


@pytest.mark.parametrize(
    "scores, archetype",
    [
        (dict(pitch=60, pace=60, clarity=60, resonance=90, confidence=60), "The Warm Communicator"),
        (dict(pitch=60, pace=60, clarity=90, resonance=60, confidence=60), "The Precise Speaker"),
        (dict(pitch=90, pace=60, clarity=60, resonance=60, confidence=60), "The Natural Storyteller"),
        (dict(pitch=60, pace=60, clarity=60, resonance=60, confidence=90), "The Grounded Voice"),
        (dict(pitch=50, pace=78, clarity=76, resonance=50, confidence=50), "The Clear Thinker"),
        (dict(pitch=72, pace=74, clarity=50, resonance=50, confidence=50), "The Energetic Presenter"),
        (dict(pitch=40, pace=40, clarity=40, resonance=40, confidence=40), "The Developing Voice"),
    ],
)
def test_pick_archetype(scores, archetype):
    assert scoring.pick_archetype(VoiceScores(overall=0, **scores)) == archetype

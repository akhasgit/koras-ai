import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import run_transcript_eval  # noqa: E402


def test_cases_are_well_formed():
    cases = run_transcript_eval.load_cases()
    assert len(cases) >= 12
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert set(case) == {"id", "transcript", "fillers", "hedges"}
        # The API rejects transcripts under 10 words, so every case must clear that bar.
        assert len(case["transcript"].split()) >= 10


def test_summarise_row():
    row = run_transcript_eval.summarise("x", [(3, 3), (2, 3), (0, 4)])
    assert row == "| x | 1/3 | 2/3 | 1.67 |"

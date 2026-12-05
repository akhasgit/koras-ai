"""Check how accurately the transcript analysis counts fillers and hedges.

Each case in transcript_cases.jsonl is a short self-introduction labelled by hand
with its filler and hedge counts, using the definitions in prompts/analyze.py.
The script sends every transcript through services.llm.analyze_transcript (Claude)
and compares the counts. It also scores utils.text.count_fillers, the regex
baseline, so the two methods can be compared.

Usage, from the repo root with ANTHROPIC_API_KEY set:
    python evals/run_transcript_eval.py
    python evals/run_transcript_eval.py --show-misses
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.llm import analyze_transcript  # noqa: E402
from utils.text import count_fillers  # noqa: E402

CASES = Path(__file__).with_name("transcript_cases.jsonl")


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(name: str, pairs: list[tuple[int, int]]) -> str:
    """pairs holds (expected, predicted). Returns one markdown table row."""
    n = len(pairs)
    exact = sum(e == p for e, p in pairs)
    within_one = sum(abs(e - p) <= 1 for e, p in pairs)
    mae = sum(abs(e - p) for e, p in pairs) / n
    return f"| {name} | {exact}/{n} | {within_one}/{n} | {mae:.2f} |"


async def run(show_misses: bool) -> None:
    cases = load_cases()
    analyses = await asyncio.gather(*(analyze_transcript(c["transcript"]) for c in cases))

    llm_fillers = [(c["fillers"], a.filler_analysis.count) for c, a in zip(cases, analyses)]
    llm_hedges = [(c["hedges"], a.confidence_markers.count) for c, a in zip(cases, analyses)]
    regex_fillers = [(c["fillers"], count_fillers(c["transcript"])) for c in cases]

    print(f"Transcript eval on {len(cases)} cases\n")
    print("| Method | Exact | Within 1 | Mean abs. error |")
    print("| --- | --- | --- | --- |")
    print(summarise("Claude filler count", llm_fillers))
    print(summarise("Regex filler count (baseline)", regex_fillers))
    print(summarise("Claude hedge count", llm_hedges))

    if show_misses:
        print("\nMisses:")
        for c, (ef, pf), (eh, ph) in zip(cases, llm_fillers, llm_hedges):
            if ef != pf or eh != ph:
                print(f"- {c['id']}: fillers {pf} (expected {ef}), hedges {ph} (expected {eh})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-misses", action="store_true")
    asyncio.run(run(parser.parse_args().show_misses))

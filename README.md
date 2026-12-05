# Koras AI backend

[![Tests](https://github.com/akhasgit/koras-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/akhasgit/koras-ai/actions/workflows/tests.yml)

The speech-coaching API behind Koras. It takes a voice recording, measures how it was said (pitch, pace, voice quality, pauses), transcribes it with Whisper, has Claude analyse what was said, and returns scores with coaching feedback. The same pipeline powers practice modes for IELTS speaking, job interviews, reading aloud, listening comprehension, vocabulary and pronunciation.

**Stack:** Python 3.11 · FastAPI · Pydantic · OpenAI Whisper and TTS · Anthropic Claude · Praat (parselmouth) and librosa · ffmpeg · Docker and gunicorn

## How a recording is scored

```mermaid
flowchart LR
    A[Audio upload<br/>webm, m4a, mp3, wav] --> N[ffmpeg<br/>16 kHz mono WAV]
    N --> F[Acoustic features<br/>Praat + librosa]
    N --> W[Transcript<br/>Whisper]
    F --> S[Rule-based scores<br/>services/scoring.py]
    W --> C[Transcript analysis<br/>Claude, strict JSON]
    C --> S
    S --> K[Coach feedback<br/>Claude]
    S --> R[Response<br/>scores, metrics, analysis, feedback]
    K --> R
```

Feature extraction and transcription run in parallel, and CPU-heavy work is capped by a semaphore sized to the machine. The scores are deterministic: pitch variation, pace against a 130 words-per-minute target, filler rate, harmonics-to-noise ratio and hedging each map to a 0 to 100 score, so the model explains the score but never decides it. If the coach-feedback call fails, the endpoint still returns scores with a fallback message.

## Endpoints

`/health` and `/analyze` are public. Every other route needs the `x-koras-secret` header to match `KORAS_INTERNAL_SECRET`, and the check fails closed when the secret is unset.

| Area | Endpoints |
| --- | --- |
| Voice sample | `POST /analyze` |
| IELTS speaking | `POST /analyze-ielts-speaking` |
| Interview practice | `POST /generate-interview-questions`, `POST /analyze-interview-answer` |
| AI tutor | `POST /analyze-ai-tutor` |
| Daily plan | `POST /generate-daily-plan` |
| Reading | `POST /generate-reading-program`, `POST /generate-reading-stage`, `POST /analyze-reading` |
| Listening | `POST /synthesize-listening-audio`, `POST /analyze-listening-response` |
| Vocabulary | `POST /generate-vocabulary-words`, `POST /analyze-vocabulary-sentence`, `POST /analyze-vocabulary-speech`, `POST /analyze-pronunciation` |
| Speech clarity | `POST /generate-clarity-passage`, `POST /analyze-clarity-read`, `POST /generate-clarity-drills`, `POST /score-clarity-drill`, `POST /synthesize-clarity-audio` |
| Speech check | `POST /analyze-speech-check`, `POST /rescore-speech-check` |
| Health | `GET /health` |

Full request and response schemas are at `/docs` when the server is running.

### Example: `POST /analyze`

```bash
curl -X POST -F "audio=@clip.webm" http://localhost:8000/analyze
```

```jsonc
{
  "scores":   { "pitch": 82, "pace": 74, "clarity": 88, "resonance": 79, "confidence": 70, "overall": 79 },
  "metrics":  { "duration_seconds": 28.4, "words_per_minute": 152.3, "mean_pitch_hz": 189.1,
                "pitch_std_hz": 42.7, "hnr_db": 18.2, "pause_count": 4, "long_pause_count": 1 },
  "transcript": "Hi, my name is...",
  "transcript_analysis": { "filler_analysis": { "count": 3, "...": "..." }, "...": "..." },
  "coach_feedback": "There's a real warmth in how you land on key words...",
  "archetype": "The Warm Communicator"
}
```

## Project layout

```
routes/       HTTP layer: one router per feature, auth dependencies
controllers/  request handling: validation, orchestration, error mapping
services/     audio processing, model calls, scoring logic
prompts/      prompt templates, one file per feature
models/       Pydantic request and response schemas
utils/        auth, JSON fence stripping, filler counting, logging
tests/        pytest suite, runs offline
evals/        labelled cases and scorers for model behaviour
```

## Run locally

```bash
cp .env.example .env          # add OPENAI_API_KEY, ANTHROPIC_API_KEY, KORAS_INTERNAL_SECRET
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

ffmpeg must be installed on the machine (`brew install ffmpeg` or `apt install ffmpeg`).

### Docker

```bash
docker build -t koras-ai .
docker run --env-file .env -p 8000:8000 koras-ai
```

The image runs gunicorn with four uvicorn workers and a 180-second timeout for long recordings.

### Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes | Whisper transcription and text-to-speech |
| `ANTHROPIC_API_KEY` | Yes | Transcript analysis, grading and feedback |
| `KORAS_INTERNAL_SECRET` | Yes | Shared secret for internal routes |
| `CLAUDE_MODEL` | No | Defaults to `claude-sonnet-4-5` |
| `ALLOWED_ORIGINS` | No | Comma-separated CORS origins |
| `KORAS_PHONE_URL` | No | Optional phoneme-alignment service for pronunciation scoring |

## Testing

The suite covers the scoring formulas and band boundaries, archetype selection, JSON recovery from model replies, the auth check, and the `/analyze` endpoint end to end with ffmpeg, Whisper and Claude replaced by fakes. It runs offline in about two seconds and on every push through GitHub Actions.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Evaluation

`evals/transcript_cases.jsonl` holds 12 short self-introductions, each labelled by hand with its filler and hedge counts using the definitions in `prompts/analyze.py`. `evals/run_transcript_eval.py` runs them through the Claude analysis and also scores the regex filler counter in `utils/text.py` as a baseline. It prints exact-match, within-one and mean-absolute-error figures for each.

```bash
ANTHROPIC_API_KEY=sk-ant-... python evals/run_transcript_eval.py --show-misses
```

<!-- Paste the latest results table here after running the eval. -->

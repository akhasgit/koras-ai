import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# config.py builds the OpenAI and Anthropic clients at import time. Dummy keys let
# that succeed; every test replaces the network calls, so nothing is sent.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("KORAS_INTERNAL_SECRET", "test-secret")

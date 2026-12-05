import json

from utils import text


def test_strip_fences_removes_markdown_fence():
    assert json.loads(text.strip_fences('```json\n{"a": 1}\n```')) == {"a": 1}


def test_strip_fences_cuts_prose_around_json():
    raw = 'Sure! Here is the analysis:\n{"a": {"b": 2}}\nLet me know if you need more.'
    assert json.loads(text.strip_fences(raw)) == {"a": {"b": 2}}


def test_count_fillers_matches_whole_words_only():
    assert text.count_fillers("Um, I mean, it was like, kind of good. I liked it, you know.") == 5


def test_clamp():
    assert text.clamp(-5) == 0
    assert text.clamp(150) == 100
    assert text.clamp(42.9) == 42


def test_slugify_question():
    assert text.slugify_question("Tell me about yourself?", 2) == "gen-2-tell-me-about-yourself"
    assert text.slugify_question("???", 0) == "gen-0"

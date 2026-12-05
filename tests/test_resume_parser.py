"""Tests use a fake LLM client, so they run offline with no API key."""
import json

import pytest

from app.llm import StructuredOutputError, generate_structured
from app.resume_parser import clean_text, parse_resume_text
from app.schemas import CandidateProfile

VALID = {
    "name": "Test Candidate",
    "email": "test@example.com",
    "skills": ["Python", "python", "PyTorch"],
    "education": [{"degree": "M.Tech AI", "institution": "DTU", "start_year": 2025}],
    "experience": [{"title": "Engineer", "company": "Cisco", "start": "Oct 2022", "end": "Oct 2023"}],
    "projects": [{"name": "Emotion Detection", "tech_stack": ["PyTorch"], "summary": "Detects emotion."}],
    "total_experience_months": 12,
    "preferred_roles": ["ML Engineer"],
}


class FakeClient:
    """Returns pre-set replies in order and records the messages it got."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def test_parses_valid_json_and_dedupes_skills():
    client = FakeClient([json.dumps(VALID)])
    profile = parse_resume_text("some resume text", client)
    assert profile.name == "Test Candidate"
    assert profile.skills == ["Python", "PyTorch"]  # duplicate removed
    assert len(client.calls) == 1


def test_handles_markdown_code_fences():
    client = FakeClient(["```json\n" + json.dumps(VALID) + "\n```"])
    assert parse_resume_text("text", client).email == "test@example.com"


def test_self_repair_retry_fixes_bad_output():
    bad = {**VALID, "total_experience_months": -5}  # violates ge=0
    client = FakeClient([json.dumps(bad), json.dumps(VALID)])
    profile = parse_resume_text("text", client)
    assert profile.total_experience_months == 12
    assert len(client.calls) == 2
    # The retry message must include the validation error for the model to fix.
    assert "did not match the schema" in client.calls[1][-1]["content"]


def test_gives_up_after_max_retries():
    client = FakeClient(["not json"] * 3)
    with pytest.raises(StructuredOutputError):
        generate_structured(client, CandidateProfile, "sys", "user", max_retries=2)


def test_empty_resume_rejected():
    with pytest.raises(ValueError):
        parse_resume_text("   ", FakeClient([]))


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\n\n\n\nc") == "a b\n\nc"

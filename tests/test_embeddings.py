"""Offline tests for Step 2 (no model download, no database needed)."""
import numpy as np
import pytest

from app.embeddings import cosine_similarity, job_to_text, profile_to_text
from app.jobs import load_jobs
from app.schemas import CandidateProfile, Experience, Project


def test_sample_jobs_file_is_valid():
    jobs = load_jobs("data/jobs_sample.json")
    assert len(jobs) == 20
    assert len({j.id for j in jobs}) == 20  # ids are unique


def test_cosine_similarity_basics():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)                      # same direction
    assert cosine_similarity(a, np.array([0.0, 1.0])) == pytest.approx(0.0)   # unrelated
    assert cosine_similarity(a, np.array([-1.0, 0.0])) == pytest.approx(-1.0) # opposite
    assert cosine_similarity(a, np.array([5.0, 0.0])) == pytest.approx(1.0)   # length doesn't matter


def test_job_to_text_contains_key_fields():
    job = load_jobs("data/jobs_sample.json")[1]
    text = job_to_text(job)
    assert job.title in text and "RAG" in text and job.description in text


def test_profile_to_text_skips_empty_sections():
    p = CandidateProfile(
        name="A",
        skills=["Python"],
        experience=[Experience(title="Engineer", company="Cisco")],
        projects=[Project(name="Bot", summary="A chatbot")],
    )
    text = profile_to_text(p)
    assert "Skills: Python" in text
    assert "Engineer at Cisco" in text
    assert "Target roles" not in text  # empty list -> line left out

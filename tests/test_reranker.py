"""Tests for Step 3 re-ranking. Pure Python: no model, no database."""
import pytest

from app.jobs import JobResult
from app.reranker import experience_fit, normalise_skill, rerank, skill_overlap
from app.schemas import CandidateProfile


def job(id, skills, min_exp=0, similarity=0.6):
    return JobResult(id=id, title=id, company="X", location="Delhi", work_mode="Remote",
                     min_experience_months=min_exp, skills=skills, description="d",
                     similarity=similarity)


def test_normalise_skill_handles_brackets_and_aliases():
    assert normalise_skill("Large Language Models (LLMs)") == {"llms"}
    assert normalise_skill("HuggingFace Transformers") == {"hugging face transformers"}
    assert normalise_skill(" Python ") == {"python"}


def test_skill_overlap_counts_matches_and_missing():
    score, matched, missing = skill_overlap(
        ["Python", "Large Language Models (LLMs)"], ["Python", "LLMs", "Spark", "Airflow"]
    )
    assert score == pytest.approx(0.5)
    assert matched == ["Python", "LLMs"]
    assert missing == ["Spark", "Airflow"]


def test_experience_fit():
    assert experience_fit(12, 0) == 1.0
    assert experience_fit(12, 12) == 1.0
    assert experience_fit(6, 12) == pytest.approx(0.5)
    assert experience_fit(0, 12) == 0.0


def test_rerank_lets_skills_beat_a_slightly_higher_similarity():
    profile = CandidateProfile(name="N", skills=["Python", "LLMs", "RAG"], total_experience_months=12)
    jobs = [
        job("data-engineer", ["Python", "Spark", "Airflow", "AWS"], similarity=0.62),
        job("llm-engineer", ["Python", "LLMs", "RAG"], similarity=0.60),
    ]
    results = rerank(profile, jobs, k=2)
    assert results[0].id == "llm-engineer"           # re-ranking changed the order
    assert results[0].skill_score == pytest.approx(1.0)
    assert results[1].missing_skills == ["Spark", "Airflow", "AWS"]


def test_rerank_penalises_unmet_experience():
    profile = CandidateProfile(name="N", skills=["Python"], total_experience_months=0)
    jobs = [job("senior", ["Python"], min_exp=24), job("fresher", ["Python"], min_exp=0)]
    assert rerank(profile, jobs, k=1)[0].id == "fresher"


def test_implied_skills_count_as_matched():
    score, matched, missing = skill_overlap(["PostgreSQL", "pgvector"], ["SQL", "Vector Databases", "Spark"])
    assert matched == ["SQL", "Vector Databases"]
    assert missing == ["Spark"]

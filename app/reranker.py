"""Step 3: re-ranking.

Two-stage search (how Google, LinkedIn and Naukri-style systems work):
  Stage 1 - retrieval: pgvector quickly picks the top N jobs by meaning (fast, rough).
  Stage 2 - re-ranking: we re-score only those N jobs with exact checks (slower, smarter).

Final score = weighted mix of three scores, each between 0 and 1:
  semantic   : cosine similarity from Stage 1 (does the overall meaning match?)
  skills     : share of the job's skills the candidate has (exact check)
  experience : does the candidate meet the minimum experience? (hard rule)
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from app.jobs import JobResult
from app.schemas import CandidateProfile

WEIGHTS = {"semantic": 0.5, "skills": 0.35, "experience": 0.15}

# Different spellings of the same skill -> one canonical name.
# Add to this as you notice mismatches; it is a simple, explainable fix.
ALIASES = {
    "llm": "llms",
    "large language models": "llms",
    "huggingface transformers": "hugging face transformers",
    "transformers": "hugging face transformers",
    "ml": "machine learning",
    "dl": "deep learning",
    "rest api": "rest apis",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "retrieval-augmented generation": "rag",
    "vector database": "vector databases",
    "aws cloud": "aws",
}

# Knowing one skill implies knowing another (but not the other way round):
# anyone who uses PostgreSQL knows SQL; pgvector is a vector database.
IMPLIES = {
    "postgresql": {"sql"},
    "mysql": {"sql"},
    "sqlite": {"sql"},
    "oracle database": {"sql"},
    "pgvector": {"vector databases"},
    "langchain": {"llms"},
    "pytorch": {"deep learning"},
    "tensorflow": {"deep learning"},
    "django": {"django orm"},
}


class MatchResult(JobResult):
    """A job after re-ranking, with the score broken down so it can be explained."""
    final_score: float
    semantic_score: float
    skill_score: float
    experience_score: float
    matched_skills: list[str]
    missing_skills: list[str]


def normalise_skill(skill: str) -> set[str]:
    """Return every name a skill could match under.
    'Large Language Models (LLMs)' -> {'large language models', 'llms'}"""
    names: set[str] = set()
    s = skill.lower().strip()
    inside = re.findall(r"\(([^)]+)\)", s)          # text in brackets: '(LLMs)'
    outside = re.sub(r"\([^)]*\)", "", s).strip()   # text without brackets
    for name in [outside, *inside]:
        name = re.sub(r"\s+", " ", name).strip(" .")
        if name:
            names.add(ALIASES.get(name, name))
    return names


def skill_overlap(candidate_skills: list[str], job_skills: list[str]) -> tuple[float, list[str], list[str]]:
    """Share of the job's skills the candidate has, plus which matched and which are missing."""
    have: set[str] = set()
    for s in candidate_skills:
        have |= normalise_skill(s)
    for name in list(have):
        have |= IMPLIES.get(name, set())
    matched = [s for s in job_skills if normalise_skill(s) & have]
    missing = [s for s in job_skills if s not in matched]
    score = len(matched) / len(job_skills) if job_skills else 0.0
    return score, matched, missing


def experience_fit(candidate_months: int, required_months: int) -> float:
    """1.0 if the candidate meets the requirement, otherwise partial credit.
    e.g. 6 months vs 12 required -> 0.5"""
    if required_months <= 0 or candidate_months >= required_months:
        return 1.0
    return candidate_months / required_months


def rerank(profile: CandidateProfile, jobs: list[JobResult], k: int = 5) -> list[MatchResult]:
    results: list[MatchResult] = []
    for job in jobs:
        skill_score, matched, missing = skill_overlap(profile.skills, job.skills)
        exp_score = experience_fit(profile.total_experience_months, job.min_experience_months)
        semantic = max(0.0, job.similarity)  # cosine can be negative; treat that as 0
        final = (
            WEIGHTS["semantic"] * semantic
            + WEIGHTS["skills"] * skill_score
            + WEIGHTS["experience"] * exp_score
        )
        results.append(
            MatchResult(
                **job.model_dump(),
                final_score=round(final, 4),
                semantic_score=round(semantic, 4),
                skill_score=round(skill_score, 4),
                experience_score=round(exp_score, 4),
                matched_skills=matched,
                missing_skills=missing,
            )
        )
    results.sort(key=lambda r: r.final_score, reverse=True)
    return results[:k]

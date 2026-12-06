"""Embeddings: turn text into vectors (lists of numbers) that capture meaning.

Texts with similar meaning get vectors that point in similar directions.
Every vector is normalised to length 1, so cosine similarity becomes a plain
dot product (multiply matching numbers and add them up).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.config import settings
from app.jobs import Job
from app.schemas import CandidateProfile


class Embedder:
    """Wraps a sentence-transformers model. Runs locally: free, no API key."""

    def __init__(self, model_name: str) -> None:
        # Imported here so tests don't need the (large) library installed.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        # First run downloads the model (~90 MB); later runs load it from disk.
        self._model = SentenceTransformer(model_name)
        # Newer sentence-transformers renamed this method; support both names.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        self.dim = get_dim()  # 384 for MiniLM

    def embed(self, texts: list[str]) -> np.ndarray:
        """One row (vector) per text, each scaled to length 1."""
        return self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


@lru_cache
def get_embedder() -> Embedder:
    """Load the model once and reuse it (loading takes a few seconds)."""
    return Embedder(settings.embedding_model)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """From -1 (opposite) to 1 (same meaning). Written out in full so you can
    see the formula; for normalised vectors it equals np.dot(a, b)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def job_to_text(job: Job) -> str:
    """The text we embed for a job. What goes in here decides what 'similar' means."""
    return f"{job.title}\nSkills: {', '.join(job.skills)}\n{job.description}"


def profile_to_text(profile: CandidateProfile) -> str:
    """The text we embed for a candidate. Empty sections are left out,
    so they don't add noise to the vector."""
    lines: list[str] = []
    if profile.preferred_roles:
        lines.append(f"Target roles: {', '.join(profile.preferred_roles)}")
    if profile.skills:
        lines.append(f"Skills: {', '.join(profile.skills)}")
    if profile.experience:
        lines.append("Experience: " + "; ".join(f"{e.title} at {e.company}" for e in profile.experience))
    if profile.projects:
        lines.append("Projects: " + " ".join(p.summary for p in profile.projects))
    return "\n".join(lines)

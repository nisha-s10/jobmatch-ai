"""The Job schema and loading jobs from a JSON file."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class Job(BaseModel):
    id: str
    title: str
    company: str
    location: str
    work_mode: str = Field(description="On-site, Remote or Hybrid")
    min_experience_months: int = Field(default=0, ge=0)
    skills: list[str] = Field(default_factory=list)
    description: str


class JobResult(Job):
    """A job returned from search, with how similar it is to the query."""
    similarity: float


def load_jobs(path: str | Path) -> list[Job]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Job.model_validate(item) for item in data]

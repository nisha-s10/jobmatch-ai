"""Pydantic schemas: the structured output contract for the LLM."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Education(BaseModel):
    degree: str = Field(description="e.g. 'M.Tech in Artificial Intelligence'")
    institution: str
    score: str | None = Field(default=None, description="CGPA or percentage as written")
    start_year: int | None = None
    end_year: int | None = Field(default=None, description="None if ongoing")


class Experience(BaseModel):
    title: str
    company: str
    start: str | None = Field(default=None, description="e.g. 'Oct 2022'")
    end: str | None = Field(default=None, description="e.g. 'Oct 2023' or 'Present'")
    highlights: list[str] = Field(default_factory=list, description="Short bullet summaries")


class Project(BaseModel):
    name: str
    tech_stack: list[str] = Field(default_factory=list)
    summary: str = Field(description="One-sentence summary of what the project does")


class CandidateProfile(BaseModel):
    name: str
    email: str | None = None
    phone: str | None = None
    skills: list[str] = Field(default_factory=list, description="Normalised technical skills")
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    total_experience_months: int = Field(
        default=0, ge=0, description="Total professional experience in months"
    )
    preferred_roles: list[str] = Field(
        default_factory=list, description="Roles this candidate is a good fit for"
    )

    @field_validator("skills")
    @classmethod
    def dedupe_skills(cls, v: list[str]) -> list[str]:
        """Remove duplicate skills case-insensitively, keeping first spelling."""
        seen: set[str] = set()
        out: list[str] = []
        for s in v:
            key = s.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(s.strip())
        return out

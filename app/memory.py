"""Long-term memory: what the agent remembers about a user between conversations.

Stored as one small JSON file per user in data/memory/ (ignored by git,
because it holds personal data). A real product would use a database table.
"""
from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.schemas import CandidateProfile

MEMORY_DIR = Path(__file__).resolve().parent.parent / "data" / "memory"
MAX_PREFERENCES = 20


class UserMemory(BaseModel):
    profile: CandidateProfile | None = None
    preferences: list[str] = Field(default_factory=list, description="e.g. 'prefers remote NLP roles'")


class MemoryStore:
    def __init__(self, directory: Path = MEMORY_DIR) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, user_id: str) -> Path:
        # Only letters, digits, - and _ in file names, so a user id can't escape the folder.
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", user_id)[:64] or "default"
        return self.directory / f"{safe}.json"

    def load(self, user_id: str) -> UserMemory:
        path = self._path(user_id)
        if not path.exists():
            return UserMemory()
        return UserMemory.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, user_id: str, memory: UserMemory) -> None:
        self._path(user_id).write_text(memory.model_dump_json(indent=2), encoding="utf-8")

    def save_profile(self, user_id: str, profile: CandidateProfile) -> None:
        memory = self.load(user_id)
        memory.profile = profile
        self.save(user_id, memory)

    def add_preference(self, user_id: str, preference: str) -> list[str]:
        memory = self.load(user_id)
        pref = preference.strip()
        if pref and pref.lower() not in {p.lower() for p in memory.preferences}:
            memory.preferences.append(pref)
            memory.preferences = memory.preferences[-MAX_PREFERENCES:]  # keep the newest
            self.save(user_id, memory)
        return memory.preferences

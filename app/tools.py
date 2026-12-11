"""The agent's tools: normal Python functions the LLM is allowed to call.

Each tool has two parts:
  1. A JSON schema (TOOL_SCHEMAS) - the "menu" sent to the LLM: name, what it
     does, and which arguments it takes. The LLM reads this to decide what to call.
  2. A Python method on JobTools that actually runs when the LLM asks for it.

The LLM never runs code itself. It only replies "please call search_jobs with
{...}". OUR code runs the function and sends the result back.
"""
from __future__ import annotations

import json
from typing import Callable

from app.jobs import Job, JobResult
from app.memory import MemoryStore
from app.reranker import experience_fit, rerank, skill_overlap

SearchFn = Callable[[str, int], list[JobResult]]   # (query, how_many) -> jobs with similarity
GetJobFn = Callable[[str], Job | None]              # job_id -> job or None

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_profile",
            "description": "Get the user's saved resume profile (skills, experience, roles) "
                           "and their saved preferences. Call this before searching.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search jobs by meaning and rank them for this user's profile. "
                           "Returns job ids, titles, scores and missing skills.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'NLP engineer transformers'"},
                    "work_mode": {"type": "string", "enum": ["Remote", "Hybrid", "On-site"],
                                  "description": "Only if the user asked for one"},
                    "location": {"type": "string", "description": "City, only if the user asked for one"},
                    "k": {"type": "integer", "description": "How many jobs to return (1-10)", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_fit",
            "description": "Explain how well the user fits ONE job: matched skills, missing "
                           "skills, experience fit and the job description.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "e.g. 'j002'"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_preference",
            "description": "Remember a lasting job preference the user stated, e.g. "
                           "'prefers remote roles' or 'wants NLP or LLM jobs'.",
            "parameters": {
                "type": "object",
                "properties": {"preference": {"type": "string"}},
                "required": ["preference"],
            },
        },
    },
]


class JobTools:
    def __init__(self, user_id: str, memory: MemoryStore, search_fn: SearchFn, get_job_fn: GetJobFn) -> None:
        self.user_id = user_id
        self.memory = memory
        self.search_fn = search_fn
        self.get_job_fn = get_job_fn

    # ---- the tools -------------------------------------------------------

    def get_profile(self) -> dict:
        mem = self.memory.load(self.user_id)
        if mem.profile is None:
            return {"error": "No profile saved yet. Ask the user to upload their resume."}
        p = mem.profile
        return {
            "name": p.name,
            "skills": p.skills,
            "total_experience_months": p.total_experience_months,
            "suggested_roles": p.preferred_roles,
            "projects": [pr.name for pr in p.projects],
            "saved_preferences": mem.preferences,
        }

    def search_jobs(self, query: str, work_mode: str | None = None,
                    location: str | None = None, k: int = 5) -> dict:
        k = max(1, min(int(k), 10))
        pool = self.search_fn(query, 30)  # Stage 1: 30 closest by meaning
        if work_mode:
            pool = [j for j in pool if j.work_mode.lower() == work_mode.lower()]
        if location:
            pool = [j for j in pool if location.lower() in j.location.lower()]
        if not pool:
            return {"jobs": [], "note": "No jobs match these filters. Try fewer filters."}

        profile = self.memory.load(self.user_id).profile
        if profile is None:  # no profile: rank by meaning only
            ranked = sorted(pool, key=lambda j: j.similarity, reverse=True)[:k]
            return {"jobs": [{"id": j.id, "title": j.title, "company": j.company,
                              "location": j.location, "work_mode": j.work_mode,
                              "similarity": round(j.similarity, 3)} for j in ranked]}
        ranked = rerank(profile, pool, k)  # Stage 2 (Step 3)
        return {"jobs": [{"id": r.id, "title": r.title, "company": r.company,
                          "location": r.location, "work_mode": r.work_mode,
                          "score": r.final_score, "missing_skills": r.missing_skills} for r in ranked]}

    def explain_fit(self, job_id: str) -> dict:
        job = self.get_job_fn(job_id)
        if job is None:
            return {"error": f"No job with id '{job_id}'. Use an id from search_jobs."}
        profile = self.memory.load(self.user_id).profile
        if profile is None:
            return {"error": "No profile saved yet."}
        score, matched, missing = skill_overlap(profile.skills, job.skills)
        return {
            "job": {"id": job.id, "title": job.title, "company": job.company,
                    "description": job.description, "min_experience_months": job.min_experience_months},
            "skill_match": f"{len(matched)} of {len(job.skills)} skills ({score:.0%})",
            "matched_skills": matched,
            "missing_skills": missing,
            "experience_fit": experience_fit(profile.total_experience_months, job.min_experience_months),
            "candidate_experience_months": profile.total_experience_months,
        }

    def save_preference(self, preference: str) -> dict:
        prefs = self.memory.add_preference(self.user_id, preference)
        return {"saved": preference, "all_preferences": prefs}

    # ---- running a tool the LLM asked for --------------------------------

    def execute(self, name: str, arguments_json: str) -> str:
        """Run a tool by name with JSON arguments from the LLM. Always returns a
        JSON string; errors go back to the LLM as data so it can try again."""
        handlers = {
            "get_profile": self.get_profile,
            "search_jobs": self.search_jobs,
            "explain_fit": self.explain_fit,
            "save_preference": self.save_preference,
        }
        if name not in handlers:
            return json.dumps({"error": f"Unknown tool '{name}'. Available: {list(handlers)}"})
        try:
            args = json.loads(arguments_json or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            result = handlers[name](**args)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            result = {"error": f"Bad arguments for {name}: {e}"}
        return json.dumps(result, ensure_ascii=False)

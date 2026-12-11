"""FastAPI app. Run with:  uvicorn app.main:app --reload"""
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile

import uuid

from pydantic import BaseModel, Field

from app.agent import AgentReply, OpenAIToolClient, ToolChatClient, run_agent
from app.db import connect, get_job, search_jobs
from app.memory import MemoryStore, UserMemory
from app.tools import JobTools
from app.embeddings import get_embedder, profile_to_text
from app.jobs import JobResult
from app.reranker import MatchResult, rerank
from app.llm import ChatClient, OpenAICompatibleClient, StructuredOutputError
from app.resume_parser import parse_resume_pdf
from app.schemas import CandidateProfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="JobMatch AI", version="0.4.0")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@lru_cache
def get_llm_client() -> ChatClient:
    return OpenAICompatibleClient()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


async def _read_pdf(file: UploadFile) -> bytes:
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Please upload a PDF file")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    return data


def _parse(data: bytes, client: ChatClient) -> CandidateProfile:
    try:
        return parse_resume_pdf(data, client)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except StructuredOutputError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:  # LLM API errors: timeout, wrong model, bad key, rate limit
        name = type(e).__name__
        if name in {"APITimeoutError", "NotFoundError", "AuthenticationError",
                    "RateLimitError", "APIConnectionError", "BadRequestError"}:
            raise HTTPException(502, f"LLM API error ({name}): {e}") from e
        raise


@app.post("/resumes/parse", response_model=CandidateProfile)
async def parse_resume(
    file: UploadFile = File(...),
    client: ChatClient = Depends(get_llm_client),
) -> CandidateProfile:
    """Step 1: resume PDF -> structured profile."""
    return _parse(await _read_pdf(file), client)


@app.get("/jobs/search", response_model=list[JobResult])
def search(
    q: str = Query(..., min_length=2, description="e.g. 'NLP job with transformers'"),
    k: int = Query(5, ge=1, le=50),
) -> list[JobResult]:
    """Step 2: semantic search. Finds jobs by MEANING, not exact keywords."""
    query_vec = get_embedder().embed_one(q)
    with connect() as conn:
        return search_jobs(conn, query_vec, k)


def _match(profile: CandidateProfile, k: int, candidates: int) -> list[MatchResult]:
    """Two-stage search for a parsed profile (shared by both match endpoints)."""
    query_vec = get_embedder().embed_one(profile_to_text(profile))
    with connect() as conn:
        pool = search_jobs(conn, query_vec, max(candidates, k))
    return rerank(profile, pool, k)


@app.post("/profiles/match", response_model=list[MatchResult])
def match_profile(
    profile: CandidateProfile,
    k: int = Query(5, ge=1, le=50),
    candidates: int = Query(20, ge=1, le=200),
) -> list[MatchResult]:
    """Match an already-parsed profile (the JSON from /resumes/parse).
    No LLM call, so the same profile always gives the same result."""
    return _match(profile, k, candidates)


@app.post("/resumes/match", response_model=list[MatchResult])
async def match_resume(
    file: UploadFile = File(...),
    k: int = Query(5, ge=1, le=50, description="How many jobs to return"),
    candidates: int = Query(20, ge=1, le=200, description="Stage 1 pool size to re-rank"),
    client: ChatClient = Depends(get_llm_client),
) -> list[MatchResult]:
    """Step 3: resume -> profile -> two-stage search.
    Stage 1: pgvector finds the `candidates` closest jobs by meaning.
    Stage 2: re-rank them by skill overlap and experience fit, return the top k
    with a score breakdown (matched and missing skills)."""
    profile = _parse(await _read_pdf(file), client)
    return _match(profile, k, candidates)


# ---------------- Step 4: agent with tools + memory ----------------

memory_store = MemoryStore()
# Short-term memory: the messages of each chat session. Kept in RAM, so it is
# lost when the server restarts (long-term memory lives in data/memory/).
sessions: dict[str, list[dict]] = {}


@lru_cache
def get_agent_llm() -> ToolChatClient:
    return OpenAIToolClient()


def db_search(query: str, k: int) -> list[JobResult]:
    with connect() as conn:
        return search_jobs(conn, get_embedder().embed_one(query), k)


def db_get_job(job_id: str):
    with connect() as conn:
        return get_job(conn, job_id)


@app.put("/users/{user_id}/profile", response_model=UserMemory)
def save_profile(user_id: str, profile: CandidateProfile) -> UserMemory:
    """Save a parsed profile (JSON from /resumes/parse) to the user's long-term memory."""
    memory_store.save_profile(user_id, profile)
    return memory_store.load(user_id)


@app.get("/users/{user_id}/memory", response_model=UserMemory)
def read_memory(user_id: str) -> UserMemory:
    """See what the agent remembers about a user."""
    return memory_store.load(user_id)


class ChatRequest(BaseModel):
    user_id: str = Field(examples=["nisha"])
    message: str = Field(min_length=1, examples=["Find me remote LLM jobs and tell me what I'm missing"])
    session_id: str | None = Field(default=None, description="Leave empty to start a new chat")


class ChatResponse(AgentReply):
    session_id: str


@app.post("/agent/chat", response_model=ChatResponse)
def agent_chat(req: ChatRequest, llm: ToolChatClient = Depends(get_agent_llm)) -> ChatResponse:
    """Chat with the agent. Send the returned session_id with your next message
    so it remembers the conversation."""
    session_id = req.session_id or uuid.uuid4().hex[:12]
    history = sessions.setdefault(session_id, [])
    tools = JobTools(req.user_id, memory_store, db_search, db_get_job)
    try:
        result = run_agent(llm, tools, history, req.message)
    except Exception as e:
        name = type(e).__name__
        if name in {"APITimeoutError", "NotFoundError", "AuthenticationError",
                    "RateLimitError", "APIConnectionError", "BadRequestError"}:
            raise HTTPException(502, f"LLM API error ({name}): {e}") from e
        raise
    return ChatResponse(session_id=session_id, **result.model_dump())

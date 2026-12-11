"""PostgreSQL + pgvector: a normal SQL database that can also store and search vectors."""
from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.config import settings
from app.jobs import Job, JobResult


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")  # turn on pgvector
    register_vector(conn)  # lets psycopg send/receive numpy arrays as vectors
    return conn


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    """Create the jobs table. `embedding vector(dim)` is the special pgvector column."""
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS jobs (
            id                    TEXT PRIMARY KEY,
            title                 TEXT NOT NULL,
            company               TEXT NOT NULL,
            location              TEXT NOT NULL,
            work_mode             TEXT NOT NULL,
            min_experience_months INT  NOT NULL DEFAULT 0,
            skills                TEXT[] NOT NULL DEFAULT '{{}}',
            description           TEXT NOT NULL,
            embedding             vector({dim}) NOT NULL
        )
        """
    )
    # HNSW index = a "shortcut map" so search stays fast with millions of jobs,
    # instead of comparing the query with every single row.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS jobs_embedding_idx "
        "ON jobs USING hnsw (embedding vector_cosine_ops)"
    )


def upsert_jobs(conn: psycopg.Connection, jobs: list[Job], embeddings: np.ndarray) -> None:
    """Insert jobs; if a job id already exists, update it (insert + update = 'upsert')."""
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO jobs (id, title, company, location, work_mode,
                              min_experience_months, skills, description, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title, company = EXCLUDED.company,
                location = EXCLUDED.location, work_mode = EXCLUDED.work_mode,
                min_experience_months = EXCLUDED.min_experience_months,
                skills = EXCLUDED.skills, description = EXCLUDED.description,
                embedding = EXCLUDED.embedding
            """,
            [
                (j.id, j.title, j.company, j.location, j.work_mode,
                 j.min_experience_months, j.skills, j.description, emb)
                for j, emb in zip(jobs, embeddings, strict=True)
            ],
        )


def search_jobs(conn: psycopg.Connection, query_embedding: np.ndarray, k: int = 10) -> list[JobResult]:
    """Find the k jobs whose embeddings are closest to the query.
    `<=>` is pgvector's cosine DISTANCE operator (0 = identical), so
    similarity = 1 - distance."""
    rows = conn.execute(
        """
        SELECT id, title, company, location, work_mode, min_experience_months,
               skills, description, 1 - (embedding <=> %s) AS similarity
        FROM jobs
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (query_embedding, query_embedding, k),
    ).fetchall()
    cols = ["id", "title", "company", "location", "work_mode", "min_experience_months",
            "skills", "description", "similarity"]
    return [JobResult(**dict(zip(cols, r))) for r in rows]


def get_job(conn: psycopg.Connection, job_id: str) -> Job | None:
    """Fetch one job by id (no vector needed)."""
    row = conn.execute(
        "SELECT id, title, company, location, work_mode, min_experience_months, skills, description "
        "FROM jobs WHERE id = %s",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    cols = ["id", "title", "company", "location", "work_mode", "min_experience_months", "skills", "description"]
    return Job(**dict(zip(cols, row)))

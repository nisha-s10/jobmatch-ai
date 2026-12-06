"""Step 2B: embed every job and store it in PostgreSQL + pgvector.

Run (with the database running):  python -m scripts.load_jobs
Optional: python -m scripts.load_jobs path/to/other_jobs.json
"""
import sys
import time

from app.db import connect, init_schema, upsert_jobs
from app.embeddings import get_embedder, job_to_text
from app.jobs import load_jobs

path = sys.argv[1] if len(sys.argv) > 1 else "data/jobs_sample.json"

jobs = load_jobs(path)
print(f"Loaded {len(jobs)} jobs from {path}")

embedder = get_embedder()
start = time.perf_counter()
embeddings = embedder.embed([job_to_text(j) for j in jobs])
print(f"Embedded {len(jobs)} jobs in {time.perf_counter() - start:.1f}s "
      f"-> each job is now {embedder.dim} numbers")

with connect() as conn:
    init_schema(conn, embedder.dim)
    upsert_jobs(conn, jobs, embeddings)
    count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
print(f"Done. The jobs table now has {count} rows.")

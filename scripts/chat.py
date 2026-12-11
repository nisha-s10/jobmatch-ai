"""Chat with the agent in your terminal (Docker database must be running).

First time, save your profile:  python -m scripts.chat --user nisha --resume path/to/resume.pdf
After that, just:               python -m scripts.chat --user nisha
Type 'quit' to exit, 'memory' to see what the agent remembers.
"""
import argparse
import json
from pathlib import Path

from app.agent import OpenAIToolClient, run_agent
from app.llm import OpenAICompatibleClient
from app.main import db_get_job, db_search
from app.memory import MemoryStore
from app.resume_parser import parse_resume_pdf
from app.tools import JobTools

parser = argparse.ArgumentParser()
parser.add_argument("--user", default="nisha")
parser.add_argument("--resume", help="PDF to parse and save as your profile (only needed once)")
args = parser.parse_args()

memory = MemoryStore()
if args.resume:
    print("Parsing resume with the LLM (once)...")
    profile = parse_resume_pdf(Path(args.resume).read_bytes(), OpenAICompatibleClient())
    memory.save_profile(args.user, profile)
    print(f"Saved profile for {profile.name} with {len(profile.skills)} skills.\n")

tools = JobTools(args.user, memory, db_search, db_get_job)
llm = OpenAIToolClient()
history: list[dict] = []  # short-term memory for this chat

print("JobMatch AI agent. Ask about jobs. ('quit' to exit, 'memory' to inspect)\n")
while True:
    text = input("You: ").strip()
    if text.lower() in {"quit", "exit"}:
        break
    if text.lower() == "memory":
        print(json.dumps(memory.load(args.user).model_dump(), indent=2)[:2000], "\n")
        continue
    if not text:
        continue
    try:
        result = run_agent(llm, tools, history, text)
    except Exception as e:  # e.g. timeout: keep the chat alive instead of crashing
        detail = getattr(e, "body", None) or e  # API errors carry Google's explanation in .body
        print(f"\n  [error] {type(e).__name__}: {detail}\n  Please try again.\n")
        continue
    for step in result.steps:  # show the agent's "thinking" as tool calls
        print(f"  [tool] {step.tool}({json.dumps(step.arguments) if isinstance(step.arguments, dict) else step.arguments})")
    print(f"\nAgent: {result.reply}\n")

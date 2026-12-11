"""Step 4 tests: the agent loop, tools and memory, with a scripted fake LLM.
No API key, no database, no internet."""
import json

from app.agent import run_agent
from app.jobs import Job, JobResult
from app.memory import MemoryStore
from app.schemas import CandidateProfile
from app.tools import JobTools

JOBS = [
    Job(id="j1", title="LLM Engineer", company="A", location="Gurugram", work_mode="Remote",
        skills=["Python", "LLMs", "RAG"], description="Build RAG apps"),
    Job(id="j2", title="Django Developer", company="B", location="Noida", work_mode="On-site",
        skills=["Python", "Django"], description="Build portals"),
]


def fake_search(query, k):
    return [JobResult(**j.model_dump(), similarity=0.6) for j in JOBS][:k]


def fake_get_job(job_id):
    return next((j for j in JOBS if j.id == job_id), None)


def make_tools(tmp_path, with_profile=True):
    store = MemoryStore(tmp_path)
    if with_profile:
        store.save_profile("nisha", CandidateProfile(name="Nisha", skills=["Python", "LLMs"],
                                                     total_experience_months=12))
    return JobTools("nisha", store, fake_search, fake_get_job)


def tool_call(id, name, args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedLLM:
    """Plays back pre-written assistant messages, and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def test_agent_calls_tools_then_answers(tmp_path):
    tools = make_tools(tmp_path)
    llm = ScriptedLLM([
        {"role": "assistant", "tool_calls": [tool_call("c1", "get_profile", {})]},
        {"role": "assistant", "tool_calls": [tool_call("c2", "search_jobs", {"query": "LLM", "work_mode": "Remote"})]},
        {"role": "assistant", "content": "LLM Engineer at A is your best match."},
    ])
    history = []
    result = run_agent(llm, tools, history, "Find remote LLM jobs")

    assert result.reply == "LLM Engineer at A is your best match."
    assert [s.tool for s in result.steps] == ["get_profile", "search_jobs"]
    assert result.steps[1].result["jobs"][0]["id"] == "j1"           # Remote filter worked
    assert len(result.steps[1].result["jobs"]) == 1
    # Each tool result went back to the LLM, linked to the call that asked for it.
    tool_msgs = [m for m in llm.seen[2] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]


def test_history_is_kept_between_turns(tmp_path):
    tools = make_tools(tmp_path)
    llm = ScriptedLLM([{"role": "assistant", "content": "Hi!"}, {"role": "assistant", "content": "Sure."}])
    history = []
    run_agent(llm, tools, history, "hello")
    run_agent(llm, tools, history, "and again")
    user_msgs = [m["content"] for m in llm.seen[1] if m["role"] == "user"]
    assert user_msgs == ["hello", "and again"]   # second turn saw the first


def test_step_limit_stops_endless_tool_calls(tmp_path):
    tools = make_tools(tmp_path)
    llm = ScriptedLLM([{"role": "assistant", "tool_calls": [tool_call(f"c{i}", "get_profile", {})]}
                       for i in range(10)])
    result = run_agent(llm, tools, [], "loop forever", max_steps=3)
    assert len(result.steps) == 3
    assert "step limit" in result.reply


def test_save_preference_is_remembered_across_tool_objects(tmp_path):
    make_tools(tmp_path).save_preference("prefers remote NLP roles")
    again = make_tools(tmp_path)   # a new conversation later
    assert again.get_profile()["saved_preferences"] == ["prefers remote NLP roles"]


def test_tool_errors_go_back_as_data(tmp_path):
    tools = make_tools(tmp_path)
    assert "Unknown tool" in tools.execute("delete_everything", "{}")
    assert "Bad arguments" in tools.execute("search_jobs", "not json")
    assert "No job with id" in tools.execute("explain_fit", json.dumps({"job_id": "j999"}))


def test_explain_fit_lists_missing_skills(tmp_path):
    result = json.loads(make_tools(tmp_path).execute("explain_fit", json.dumps({"job_id": "j1"})))
    assert result["missing_skills"] == ["RAG"]
    assert result["skill_match"] == "2 of 3 skills (67%)"


def test_no_profile_gives_helpful_error(tmp_path):
    assert "upload their resume" in make_tools(tmp_path, with_profile=False).get_profile()["error"]


def test_hidden_fields_on_tool_calls_are_sent_back_unchanged(tmp_path):
    """Gemini 3 attaches a 'thought signature' to each tool call and rejects the next
    request (400 error) if it is missing. The agent must keep the message as-is."""
    call = tool_call("c1", "get_profile", {})
    call["extra_content"] = {"google": {"thought_signature": "abc123"}}
    llm = ScriptedLLM([{"role": "assistant", "tool_calls": [call]},
                       {"role": "assistant", "content": "Done."}])
    run_agent(llm, make_tools(tmp_path), [], "hi")
    sent_back = next(m for m in llm.seen[1] if m.get("tool_calls"))
    assert sent_back["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "abc123"

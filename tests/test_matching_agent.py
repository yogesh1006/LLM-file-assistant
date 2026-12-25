"""Conversation flows through the same interrupt/resume API as the CLI."""
import json

import pytest
from langchain_core.documents import Document

from matching_agent import MatchingAgent


class Index:
    def __init__(self, count=3):
        self.data = []
        for i in range(count):
            name = ["John Doe", "Jane Smith", "Robin Lee"][i] if i < 3 else f"Person {i}"
            skills = ["React", "SQL"] if i % 2 == 0 else ["React"]
            meta = dict(candidate_name=name, resume_path=f"resumes/{i}.txt",
                        skills=json.dumps(skills), experience_years=i + 3)
            work = "using React" if i != 1 else "building apps"
            for section, text in [("Skills", ", ".join(skills)), ("Experience", f"{i+3} years {work}")]:
                doc = Document(page_content=text, metadata=dict(meta, section=section))
                self.data.append((doc, (count - i) / (count * 5)))

    def get(self, include):
        return {"ids": list(range(len(self.data))), "metadatas": [d.metadata for d, _ in self.data]}

    def similarity_search_with_score(self, query, k, filter=None):
        minimum = filter["experience_years"]["$gte"] if filter else 0
        return [row for row in self.data if row[0].metadata["experience_years"] >= minimum][:k]


@pytest.fixture
def agent(tmp_path):
    return MatchingAgent(Index(), tmp_path)


def test_compare_and_explain(agent):
    agent.ask("Find me candidates with React and 3+ years experience")
    assert "John Doe" in agent.ask("Compare the top 3 matches side by side")
    why = agent.ask("Why did Jane rank higher than John?")
    assert "#2 Jane Smith" in why and "#3 John Doe" in why
    assert len(agent.graph.get_state(agent.config).values["history"]) == 3
    assert agent.ask("exit") == "Goodbye."
    assert not agent.graph.get_state(agent.config).next


def test_refine_and_recover(agent):
    agent.ask("React")
    assert "removed" in agent.ask("Add SQL")
    assert "No matches" in agent.ask("Require Django")
    assert "Robin Lee" in agent.ask("Remove Django")
    assert "John Doe" not in agent.ask("Increase minimum to 5 years").split("1. ")[-1]


def test_preferences(agent):
    result = agent.ask("Must have: React; nice to have: SQL")
    assert "Jane Smith" in result and "Gaps: SQL" in result
    assert "Preferred: SQL" in agent.ask("report")
    assert "removed" in agent.ask("Make SQL mandatory")


def test_duration_and_questions(agent):
    result = agent.ask("Find candidates with 3+ years of React")
    assert "Jane Smith" not in result
    assert "React" in agent.ask("Generate interview questions for John")
    assert "Robin Lee" in agent.ask("interview #1")


def test_all_rounds():
    agent = MatchingAgent(Index(100))
    result = agent.ask("React developer")
    assert result.count("/100)") == 10 and "1. Person 99" in result
    assert agent.ask("deep analysis").count("Skills demonstrated") == 10
    assert agent.ask("final round").count(": Hire.") == 10


def test_borderline_and_reset(agent):
    agent.ask("React")
    assert "Improve evidence" in agent.ask("second round")
    assert "No hire" in agent.ask("final")
    assert "No matches" in agent.ask("New job: Must have: COBOL")
    assert not agent.graph.get_state(agent.config).values["review"]


def test_tools_preserve_context(agent):
    agent.ask("React")
    agent.ask('/write output/file.txt "React example"')
    assert "file.txt" in agent.ask("/list output")
    assert "React example" in agent.ask("/read output/file.txt")
    assert '"match_count": 1' in agent.ask("/search output/file.txt React")
    assert "workspace" in agent.ask("/read ../secret.txt")
    assert "John Doe" in agent.ask("report")


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.prompts = []

    def bind_tools(self, tools, **kwargs):
        assert not kwargs["parallel_tool_calls"]
        self.names = {tool.__name__ for tool in tools}
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.prompts.append(messages)
        reply = next(self.responses)
        if isinstance(reply, str):
            return AIMessage(content=reply)
        name, args = reply
        assert name in self.names
        return AIMessage(content="", tool_calls=[dict(name=name, args=args, id=str(len(self.prompts)))])


SEARCH = ("Screen", {"mode": "new", "role": "Frontend engineer", "required": [{"name": "React"}],
                     "preferred": ["SQL"], "overall_years": 4})


def test_model_calls_multiple_tools_and_patches_state():
    model = ScriptedModel(SEARCH, ("Compare", {"ranks": [1, 2]}), "Compared.",
                          ("Screen", {"mode": "refine", "clear_years": True}),
                          ("Interview", {"rank": 1}), "Questions ready.")
    chat = MatchingAgent(Index(), model=model)
    assert chat.ask("Frontend with React and four years. SQL is a plus. Compare two.") == "Compared."
    assert "Jane Smith" in model.prompts[2][-1].content
    assert chat.ask("Forget the minimum and interview the leader.") == "Questions ready."
    assert "Compared." in [m.content for m in model.prompts[3]]
    assert "Robin Lee" in model.prompts[-1][-1].content
    state = chat.graph.get_state(chat.config).values
    assert state["requirements"] == {"must": {"React": 0}, "preferred": ["SQL"], "years": None}
    assert len(state["shortlist"]) == 3


def test_invalid_patch_keeps_previous_search():
    model = ScriptedModel(SEARCH, "Ready", ("Screen", {"mode": "refine", "overall_years": -1}),
                          "Please clarify.")
    chat = MatchingAgent(Index(), model=model)
    chat.ask("Find candidates")
    chat.ask("Make it negative")
    assert "greater_than_equal" in model.prompts[-1][-1].content
    assert chat.graph.get_state(chat.config).values["requirements"]["years"] == 4


@pytest.mark.parametrize("approval", ["yes", "no"])
def test_save_confirmation(tmp_path, approval):
    model = ScriptedModel(SEARCH, ("SaveReport", {"filename": "report.md"}), "Done")
    chat = MatchingAgent(Index(), tmp_path, model=model)
    assert "Type yes" in chat.ask("Find and save")
    path = tmp_path / "output/report.md"
    assert not path.exists()
    assert chat.ask(approval) == "Done"
    assert path.exists() == (approval == "yes")


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_chat_provider_tool_roundtrip(provider, monkeypatch):
    import httpx
    from langchain_openai import ChatOpenAI
    from rag_answers import chat_model

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(provider.upper() + "_API_KEY", "mock-key")
    monkeypatch.setenv(provider.upper() + "_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert "Screen" in str(payload["tools"])
        first = len(requests) == 1
        if not first:
            assert "Robin Lee" in str(payload) and "call_1" in str(payload)
        function = {"name": "Screen", "arguments": json.dumps(SEARCH[1])}
        if provider == "openrouter":
            assert request.url.host == "openrouter.ai"
            message = {"role": "assistant", "content": "Matched"}
            if first:
                message.update(content=None, tool_calls=[dict(id="call_1", type="function", function=function)])
            body = {"id": "c1", "object": "chat.completion", "model": "test-model", "created": 1,
                    "choices": [{"index": 0, "finish_reason": "tool_calls" if first else "stop",
                                 "message": message}]}
        else:
            assert request.url.path == "/v1/responses" and not payload["store"]
            item = {"id": "m1", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "Matched", "annotations": []}]}
            if first:
                item = dict(function, id="fc_1", call_id="call_1", type="function_call", status="completed")
            body = {"id": "r1", "object": "response", "model": "test-model", "created_at": 1,
                    "status": "completed", "output": [item]}
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr("rag_answers.ChatOpenAI", lambda **kw: ChatOpenAI(http_client=http, **kw))
        agent = MatchingAgent(Index(), model=chat_model())
        assert agent.ask("Find React developers") == "Matched"
        assert len(requests) == 2

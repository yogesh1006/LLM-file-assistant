"""Milestone 2 tests. Deterministic section distances keep ranking assertions repeatable."""
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from rag_answers import ask_question, named_resume_paths

from job_matcher import generate_explanations, match_jobs
from resume_rag import chunks, prepare_resume


def rows(path, text, distances):
    resume = prepare_resume(path, text)
    profile = dict(resume["profile"], skills=json.dumps(resume["profile"]["skills"]))
    return [(distances.get(p["section"], 0.8), p["text"], dict(profile, section=p["section"]))
            for p in resume["chunks"]]


class ExampleIndex:
    def __init__(self):
        self.rows = rows("resumes/a.txt",
                         "Alex\nSkills: Python, Django\nExperience: 5 years developing web apps",
                         {"Experience": 0.1, "Skills": 0.3})
        self.rows += rows("resumes/b.txt",
                          "Blair\nSkills: Python, JavaScript\nExperience: 6 years using Python",
                          {"Experience": 0.2, "Skills": 0.4})

    def get(self, include):
        return {"ids": list(range(len(self.rows))), "metadatas": [r[2] for r in self.rows]}

    def similarity_search_with_score(self, query, k, filter=None):
        data = self.rows
        if filter and "experience_years" in filter:
            data = [r for r in data if r[2]["experience_years"] >= filter["experience_years"]["$gte"]]
        if filter and "resume_path" in filter:
            data = [r for r in data if r[2]["resume_path"] in filter["resume_path"]["$in"]]
        return [(Document(page_content=text, metadata=meta), distance)
                for distance, text, meta in sorted(data)[:k]]


def test_sections_and_metadata():
    resume = prepare_resume("resumes/ada.txt",
                            "Name: Ada\nTechnical Skills\nPython, C++\nWork Experience\n"
                            "3 years developing services\nEDUCATION\nBEng\nPortfolio: example.invalid")
    profile = resume["profile"]
    assert (profile["candidate_name"], profile["experience_years"], profile["education"]) == ("Ada", 3, "BEng")
    assert profile["skills"] == ["Python", "C++"]
    assert [p["section"] for p in resume["chunks"]] == ["Skills", "Experience", "Education"]
    pieces = list(chunks(" ".join(f"word{i}" for i in range(350))))
    assert len(pieces) > 1 and pieces[0].split()[-1] in pieces[1].split()
    assert all(len(piece) <= 600 for piece in pieces)


def test_hybrid_ranking_excerpts_and_json():
    result = match_jobs("Python and Django", collection=ExampleIndex())
    alex, blair = result["top_matches"]
    assert alex["candidate_name"] == "Alex" and alex["match_score"] == 93
    assert alex["matched_skills"] == ["Python", "Django"]
    assert "Skills: Python, Django" in alex["relevant_excerpts"]
    assert "Experience" in alex["reasoning"]
    assert blair["match_score"] == 71
    assert json.loads(json.dumps(result)) == result
    assert len(match_jobs("Java", collection=ExampleIndex(), top_k=1)["top_matches"]) == 1
    assert all(not m["matched_skills"] for m in match_jobs("Java", collection=ExampleIndex())["top_matches"])


@pytest.mark.parametrize("job,required", [
    ("Backend engineer", ["5+ years Python"]),
    ("Must have: 5+ years Python", []),
    ("Backend engineer with 5+ years of Python experience", []),
])
def test_skill_duration_needs_direct_evidence(job, required):
    matches = match_jobs(job, must_have=required, collection=ExampleIndex())["top_matches"]
    assert [m["candidate_name"] for m in matches] == ["Blair"]
    assert "Experience: 6 years using Python" in matches[0]["relevant_excerpts"]


def test_filters_and_empty_results():
    index = ExampleIndex()
    assert len(match_jobs("5+ years Python preferred", collection=index)["top_matches"]) == 2
    general = match_jobs("Python", min_years=5, collection=index)["top_matches"]
    assert all(any(line.startswith("Experience:") for line in m["relevant_excerpts"]) for m in general)
    assert len(match_jobs("Python", min_years=6, collection=index)["top_matches"]) == 1
    assert not match_jobs("Python", must_have=["Rust"], collection=index)["top_matches"]
    assert not match_jobs("Python", min_years=9, collection=index)["top_matches"]
    assert not match_jobs("Python", collection=SimpleNamespace(get=lambda include: {"ids": []}))["top_matches"]
    with pytest.raises(ValueError):
        match_jobs("", collection=index)


def test_generated_reason_uses_only_selected_evidence():
    def respond(prompt):
        payload = prompt.messages[1].content.split("Selected evidence\n")[1]
        assert json.loads(payload)["passages"] == result["top_matches"][0]["relevant_excerpts"]
        return AIMessage(content="The Skills section lists Python and Django.")

    result = match_jobs("Python and Django", collection=ExampleIndex(), top_k=1)
    generate_explanations(result, model=RunnableLambda(respond))
    match = result["top_matches"][0]
    assert match["reasoning"] == "The Skills section lists Python and Django."
    assert match["match_score"] == 93


def test_question_preview_scopes_and_labels_evidence():
    index = ExampleIndex()
    result = ask_question(index, "Does Alex have five years of Python?", preview=True)
    sources = result["sources"]
    assert {s["section"] for s in sources} == {"Skills", "Experience"}
    assert {s["resume_path"] for s in sources} == {"resumes/a.txt"}
    assert json.loads(result["prompt"][1]["content"].split("Resume excerpts\n")[1]) == sources
    assert "explicitly links" in result["prompt"][0]["content"]
    assert ask_question(index, "Python?", resume="resumes/missing.txt")["sources"] == []
    assert len(ask_question(index, "Python?", top_k=1, preview=True)["sources"]) == 1


def test_ambiguous_name_requires_scope():
    metadata = [{"candidate_name": name, "resume_path": name + ".txt"} for name in ("Alex Doe", "Alex Smith")]
    with pytest.raises(ValueError, match="Ambiguous"):
        named_resume_paths("What has Alex done?", metadata)
    assert named_resume_paths("What has Alex Doe done?", metadata) == ["Alex Doe.txt"]


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_question_through_provider_http_transport(provider, monkeypatch):
    answer = "Alex lists Python [2]. The duration given is for web apps [1]."
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(provider.upper() + "_API_KEY", "unit-test")
    monkeypatch.setenv(provider.upper() + "_MODEL", "unit-test-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def handle(request):
        payload = json.loads(request.content)
        assert payload["model"] == "unit-test-model"
        assert "5 years developing web apps" in str(payload)
        assert "6 years using Python" not in str(payload)
        if provider == "openrouter":
            assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
            body = {"id": "c1", "object": "chat.completion", "model": "unit-test-model", "created": 1,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": answer}}]}
        else:
            assert request.url.path == "/v1/responses" and payload["store"] is False
            body = {"id": "r1", "object": "response", "model": "unit-test-model", "created_at": 1,
                    "status": "completed", "output": [{"id": "m1", "type": "message", "role": "assistant",
                        "status": "completed", "content": [{"type": "output_text", "text": answer,
                                                            "annotations": []}]}]}
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr("rag_answers.ChatOpenAI", lambda **kw: ChatOpenAI(http_client=http, **kw))
        result = ask_question(ExampleIndex(), "Does Alex have five years of Python experience?")
    assert result["answer"] == answer
    assert [source["id"] for source in result["sources"]] == [1, 2]

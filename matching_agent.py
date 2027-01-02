"""Conversational resume screening with local rules or a tool-calling chat model."""
import argparse
import json
import re
import shlex
from typing import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from filesystem_mcp_client import FilesystemMCPClient
from job_matcher import SKILLS, mentions, rank_profile, required_skills, search_profiles, skill_pattern, unique
from rag_answers import chat_model, named_resume_paths
from matching_chat import ChatNodes
from resume_rag import YEARS, open_index


class State(TypedDict, total=False):
    history: list[tuple[str, str]]
    query: str
    action: str
    jd: str
    requirements: dict
    shortlist: list[dict]
    review: dict
    profiles: dict
    changes: list[str]
    answer: str
    messages: list[AnyMessage]


def extract_requirements(jd: str, vocabulary=SKILLS):
    required, preferred = [], []
    minimum = None
    jd = re.sub(r"\s+and\s+(?=nice[ -]to[ -]have|prefer|optional|bonus)", "; ", jd, flags=re.I)
    for clause in re.split(r"[;\n]|\.\s+|,?\s+(?=(?:nice[ -]to[ -]have|preferred|must[ -]have)\b)", jd, flags=re.I):
        optional = re.search(r"nice[ -]to[ -]have|prefer|optional|bonus", clause, re.I)
        skills = [s for s in vocabulary if mentions(clause, s)]
        label = re.match(r"\s*(?:must[ -]have|nice[ -]to[ -]have|preferred|required)\s*:\s*(.+)", clause, re.I)
        if label:
            for term in re.split(r",|\band\b", label[1], flags=re.I):
                if term.strip() and not any(mentions(term, skill) for skill in skills):
                    skills.append(term.strip())
        if label and re.match(r"required|must", label[0].strip(), re.I):
            optional = False
        if optional:
            preferred.extend(skills)
            continue
        durations = dict(required_skills(re.sub(r"must[ -]have:", "", clause, flags=re.I), [], skills))
        if not durations and (years := re.search(YEARS, clause, re.I)):
            minimum = float(years[1])
        for skill in skills:
            required.append((skill, durations.get(skill, 0)))
    rules = {}
    for skill, years in required:
        rules[skill] = max(years, rules.get(skill, 0))
    return {"must": rules, "preferred": [s for s in unique(preferred) if s not in rules],
            "years": minimum}


def refine(old, query, vocabulary):
    update = extract_requirements(query, vocabulary)
    must = old["must"].copy()
    preferred = list(old["preferred"])
    years = old["years"]
    remove = re.search(r"\b(remove|exclude|drop|without|no longer)\b", query, re.I)
    for skill in [*update["must"], *update["preferred"]]:
        must.pop(skill, None)
        if skill in preferred:
            preferred.remove(skill)
        if not remove:
            if skill in update["preferred"]:
                preferred.append(skill)
            else:
                must[skill] = update["must"][skill]
    if remove and re.search(r"years?|experience", query, re.I) and not update["must"]:
        years = None
    elif update["years"] is not None:
        years = update["years"]
    return {"must": must, "preferred": preferred, "years": years}


def criteria(req):
    must = [f"{n:g}+ years {s}" if n else s for s, n in req["must"].items()]
    if req["years"] is not None:
        must.append(f"{req['years']:g}+ years overall")
    return f"Required: {', '.join(must) or 'none'} | Preferred: {', '.join(req['preferred']) or 'none'}"


def compare_candidates(candidate_ids: list, candidates):
    selected = [candidates[key] for key in candidate_ids]
    rows = {"Candidate": "candidate_name", "Score": "match_score", "Skills": "matched_skills",
            "Gaps": "gaps", "Closest": "closest", "Source": "resume_path"}
    lines = []
    for label, key in rows.items():
        values = [c[key] for c in selected]
        cells = [(", ".join(v) or "—") if isinstance(v, list) else str(v) for v in values]
        lines.append(" | ".join([label.ljust(10), *(v.ljust(26) for v in cells)]))
    return "\n".join(lines)


def generate_interview_questions(candidate_id: str, candidates):
    candidate = candidates[candidate_id]
    prompts = [f"Describe your own contribution to this work: {candidate['relevant_excerpts'][0]}"]
    prompts.extend(f"How did you use {skill}, for how long, and what outcome did you measure?"
                   for skill in candidate["matched_skills"])
    prompts.extend(f"What experience or training can you demonstrate in {skill}?"
                   for skill in candidate["gaps"])
    return candidate["candidate_name"] + "\n" + "\n".join(prompts)


def analyze(candidate, rows):
    # Check the full shortlist evidence, independently of the best semantic hit.
    practical = [text for _, section, text, _ in rows if section in {"Experience", "Projects"}]
    proven = [s for s in candidate["matched_skills"] if any(mentions(t, s) for t in practical)]
    unverified = [s for s in candidate["matched_skills"] if s not in proven]
    gaps = candidate["gaps"] + unverified
    lines = ["Skills demonstrated in work: " + (", ".join(proven) or "none documented"),
             "Missing preferred skills: " + (", ".join(candidate["gaps"]) or "none"),
             "Listed without work examples: " + (", ".join(unverified) or "none")]
    lines.extend(dict.fromkeys(practical))
    if gaps or not proven:
        lines.append("Improve evidence: add a dated project with measurable outcomes for "
                     + (", ".join(gaps) or "the requested role") + ".")
    return {"detail": "\n".join(lines), "proven": proven, "unverified": unverified}


INTENTS = {
    "compare": r"compare|side by side",
    "why": r"why|explain",
    "questions": r"interview|screening questions|(?:generate|create|give me) (?:interview|screening) questions",
    "final": r"final|recommend|hire|generate (?:a )?(?:final|hire)",
    "deep": r"deep|second round|round 2|analy[sz]e",
    "report": r"report|shortlist",
    "refine": r"include|exclude|update|reduce|add|also|require|remove|drop|make|change|increase|lower|raise|only|prefer|now|without|at least|no longer",
}


class MatchingAgent:
    def __init__(self, store=None, workspace=None, *, model=None):
        self.store = store if store is not None else open_index()
        self.mcp = FilesystemMCPClient(workspace)
        metadata = self.store.get(include=["metadatas"])["metadatas"]
        self.resume_count = len({m["resume_path"] for m in metadata})
        self.vocabulary = unique(list(SKILLS) + [s for m in metadata for s in json.loads(m["skills"])])
        self.config = {"configurable": {"thread_id": "cli"}}
        self.chat = ChatNodes(self, model) if model is not None else None
        graph = StateGraph(State)
        if self.chat:
            graph.add_node("decide", self.chat.decide)
            graph.add_node("tools", self.chat.execute)
            graph.add_node("finish", self.finish)
            graph.add_conditional_edges("decide", lambda s: "finish" if s["answer"] else "tools")
            graph.add_edge("tools", "decide")
            graph.add_edge("finish", "feedback")
        for name in ("parse", "extract", "search", "rank", "report", "feedback"):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "parse")
        graph.add_conditional_edges("parse", self.route)
        graph.add_edge("extract", "search")
        graph.add_edge("search", "rank")
        graph.add_edge("rank", "report")
        graph.add_edge("report", "feedback")
        graph.add_edge("feedback", "parse")
        self.graph = graph.compile(checkpointer=InMemorySaver())

    def parse(self, state):
        query = state["query"].strip()
        action = "new"
        if query.lower() in {"exit", "quit"}:
            action = "exit"
        elif query.startswith("/"):
            action = "file"
        elif self.chat:
            return {"action": "chat", "query": query, "answer": "", "messages": []}
        else:
            for key, pattern in INTENTS.items():
                if re.match(rf"(?:{pattern})\b", query, re.I):
                    action = key
                    break
        if action == "new" and state.get("requirements") and re.match(r"^(?:must[ -]have|nice[ -]to[ -]have|preferred):", query, re.I):
            action = "refine"
        if action == "refine" and "requirements" not in state:
            action = "new"
        return {"action": action, "query": query}

    def route(self, state):
        if state["action"] == "exit":
            return END
        if state["action"] == "chat":
            return "decide"
        return "extract" if state["action"] in {"new", "refine"} else "report"

    def extract(self, state):
        query = state["query"]
        if state["action"] == "new":
            query = re.sub(r"^new (?:job|search|role):?\s*", "", query, flags=re.I)
            return {"requirements": extract_requirements(query, self.vocabulary), "jd": query,
                    "shortlist": [], "review": {}, "changes": []}
        vocabulary = unique(self.vocabulary + list(state["requirements"]["must"]) + state["requirements"]["preferred"])
        req = refine(state["requirements"], query, vocabulary)
        return {"requirements": req, "review": {}, "changes": [criteria(state["requirements"]) + " → " + criteria(req)]}

    def screen(self, state, request):
        role, req = request.apply(state)
        changes = []
        if request.mode == "refine":
            changes.append(criteria(state["requirements"]) + " → " + criteria(req))
        update = {"jd": role, "requirements": req, "changes": changes}
        working = dict(state, **update, action=request.mode)
        working.update(self.search(working, semantic_query=role + " " + criteria(req)))
        return {**update, **self.rank(working), "review": {}}

    def search(self, state, *, semantic_query=None):
        req = state["requirements"]
        query = semantic_query or state["jd"]
        if not semantic_query and state["action"] == "refine":
            # Preserve the role while removing stale skills and duration filters.
            for skill in sorted(self.vocabulary, key=len, reverse=True):
                query = re.sub(skill_pattern(skill), "", query, flags=re.I)
            query = re.sub(YEARS, "", query, flags=re.I) + " " + criteria(req)
        profiles, _ = search_profiles(self.store, query, req["years"])
        return {"profiles": dict(profiles), "review": {}}

    def rank(self, state):
        req = state["requirements"]
        desired = list(req["must"]) + req["preferred"]
        ranked = []
        for path, rows in state["profiles"].items():
            result = rank_profile(rows, desired, req["must"].items(), req["years"])
            if result:
                candidate, score = result
                candidate["gaps"] = [s for s in desired if s not in candidate["matched_skills"]]
                candidate["closest"] = min(rows, key=lambda row: row[0])[1]
                ranked.append((-score, path, candidate))
        shortlist = [c for _, _, c in sorted(ranked)[:10]]
        changes = list(state["changes"])
        if state["action"] == "refine":
            before = {c["resume_path"]: i for i, c in enumerate(state["shortlist"], 1)}
            for i, candidate in enumerate(shortlist, 1):
                old = before.pop(candidate["resume_path"], "new")
                if old != i:
                    changes.append(f"{candidate['candidate_name']}: {old} → #{i} ({candidate['reasoning']})")
            for path in before:
                reason = "below top 10" if any(p == path for _, p, _ in ranked) else "failed updated minimums"
                changes.append(f"{path}: removed ({reason})")
            if len(changes) == 1:
                changes.append("Shortlist order unchanged.")
        return {"shortlist": shortlist, "changes": changes,
                "profiles": {c["resume_path"]: state["profiles"][c["resume_path"]] for c in shortlist}}

    def file_tool(self, query):
        match shlex.split(query[1:]):
            case ["list", directory, *rest] if len(rest) <= 1:
                result = self.mcp.call_tool("list_files", directory=directory,
                                            extension=rest[0] if rest else None)
            case ["read", path]:
                result = self.mcp.call_tool("read_file", filepath=path)
            case ["search", path, keyword]:
                result = self.mcp.call_tool("search_in_file", filepath=path, keyword=keyword)
            case ["write", path, content]:
                result = self.mcp.call_tool("write_file", filepath=path, content=content)
            case ["watch", directory, *rest] if len(rest) <= 1:
                result = self.mcp.call_tool("watch_directory", directory=directory,
                                            timeout=float(rest[0]) if rest else 5)
            case ["batch", "read", *paths]:
                result = self.mcp.call_tool("batch_process", filepaths=paths)
            case ["batch", "search", keyword, *paths]:
                result = self.mcp.call_tool("batch_process", operation="search", keyword=keyword, filepaths=paths)
            case _:
                return "Check arguments for /list, /read, /search, /write, /watch or /batch."
        return json.dumps(result, ensure_ascii=False, indent=2)

    def compare(self, state, ids):
        return compare_candidates(ids, {c["resume_path"]: c for c in state["shortlist"]})

    def interview(self, state, path):
        return generate_interview_questions(path, {c["resume_path"]: c for c in state["shortlist"]})

    def respond(self, state):
        action, query = state["action"], state["query"]
        if action == "file":
            return self.file_tool(query)
        if "requirements" not in state:
            return "Start with a job description."
        people = {c["resume_path"]: c for c in state["shortlist"]}
        if action in {"new", "refine", "report"}:
            lines = [criteria(state["requirements"]), *state["changes"]]
            for i, c in enumerate(people.values(), 1):
                lines.append(f"{i}. {c['candidate_name']} ({c['match_score']}/100) {c['resume_path']}")
                lines.extend([c["reasoning"], "Strengths: " + (", ".join(c["matched_skills"]) or c["closest"]),
                              "Gaps: " + (", ".join(c["gaps"]) or "none among requested skills"),
                              *c["relevant_excerpts"]])
            if people:
                return "\n".join(lines)
            return "\n".join(lines + ["No matches. Try dropping a requirement."])
        if not people:
            return "No matches. Try dropping a requirement."
        if action in {"deep", "final"}:
            lines = []
            for path, c in people.items():
                assessment = state["review"][path]
                detail = assessment["detail"]
                lines.append(f"{c['candidate_name']} — {path}\n{detail}")
                if action == "final":
                    reasons = []
                    if c["match_score"] < 70:
                        reasons.append("score below 70")
                    if not assessment["proven"]:
                        reasons.append("no requested skill demonstrated in work")
                    if set(assessment["unverified"]) & state["requirements"]["must"].keys():
                        reasons.append("required skills need project evidence")
                    decision = "No hire: " + ", ".join(reasons) if reasons else "Hire"
                    lines.append(f"Recommendation for human review ({c['match_score']}/100): {decision}.")
            return "\n\n".join(lines)
        ids = named_resume_paths(query, list(people.values()))
        if not ids:
            top = re.search(r"top\s+(\d+)", query, re.I)
            if top:
                ids = list(people)[:int(top[1])]
            elif action == "questions" and re.search(r"#?\d+", query):
                number = int(re.search(r"\d+", query)[0])
                ids = list(people)[number-1:number]
            elif query.lower() in {"compare", "interview", "why"}:
                ids = list(people)[:1 if action == "questions" else 2]
        if action == "questions" and len(ids) == 1:
            return self.interview(state, ids[0])
        if len(ids) < 2 or action == "questions":
            return "Specify shortlisted names or use 'compare top 3' or 'interview #1'."
        ids.sort(key=list(people).index)
        if action == "compare":
            return self.compare(state, ids)
        lines = ["Ranking uses best passage similarity (70%) and skill coverage (30%), or similarity alone without skills."]
        for key in ids:
            c = people[key]
            lines.append(f"#{list(people).index(key)+1} {c['candidate_name']} ({c['match_score']}): {c['reasoning']} {c['relevant_excerpts'][0]}")
        return "\n".join(lines)

    def report(self, state):
        if state["action"] in {"deep", "final"} and state.get("shortlist"):
            review = {c["resume_path"]: analyze(c, state["profiles"][c["resume_path"]])
                      for c in state["shortlist"]}
            state = dict(state, review=review)
        try:
            answer = self.respond(state)
        except (ValueError, TypeError, RuntimeError) as exc:
            answer = str(exc)
        return {"answer": answer, "review": state.get("review", {}),
                "history": [*state.get("history", []), (state["query"], answer)]}

    def finish(self, state):
        history = [*state.get("history", []), (state["query"], state["answer"])]
        return {"history": history}

    def feedback(self, state):
        return {"query": interrupt(state["answer"])}

    def ask(self, query, *, on_step=None):
        if not query.strip():
            return "Enter a job description or follow-up."
        value = Command(resume=query) if self.graph.get_state(self.config).next else {"query": query}
        for updates in self.graph.stream(value, self.config, stream_mode="updates"):
            for node, update in updates.items():
                if node == "__interrupt__":
                    return update[0].value
                if on_step:
                    on_step(node, update)
        return "Goodbye."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="Use the configured OpenAI or OpenRouter model")
    options = parser.parse_args()
    try:
        agent = MatchingAgent(model=chat_model() if options.llm else None)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    if options.llm:
        print("LLM mode. Conversation and selected tool results go to the configured provider.")
    print("Enter a job description, then compare top 3, deep analysis, final, or exit.")
    while True:
        try:
            message = input("You> ")
        except (EOFError, KeyboardInterrupt):
            break
        print(agent.ask(message))
        if message.strip().lower() in {"exit", "quit"}:
            break
    agent.mcp.close()

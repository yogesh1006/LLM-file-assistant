"""Run with streamlit run streamlit_app.py from the repository root."""
import os
from html import escape
from statistics import mean
from time import perf_counter

import streamlit as st

from matching_agent import MatchingAgent, criteria
from rag_answers import chat_model
from resume_rag import INDEX, ROOT, index_resumes

st.set_page_config(page_title="Shortlist · Resume matching", page_icon=":material/person_search:",
                   layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1240px; padding-top:3.5rem}
[data-testid="stSidebar"] {background:#f2f6f6;color:#1b3442}
[data-testid="stMetric"] {border:1px solid #dce5e6;border-radius:14px;padding:15px 20px}
[data-testid="stMetricValue"] {font-weight:650;letter-spacing:-1px}
[data-testid="stBaseButton-primary"] {background:#086c61;border-color:#086c61}
.brand {font-size:24px;letter-spacing:-1px;font-weight:750;color:#143941;margin-bottom:12px}
.brand span {background:#086c61;color:white;border-radius:11px;padding:4px 10px;margin-right:9px}
.ranking {overflow:auto;border:1px solid #dce5e6;border-radius:14px}
.ranking table {width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
.ranking td,.ranking th {text-align:left;padding:13px 16px;border:0;border-bottom:1px solid #dce5e6}
.ranking tr:last-child td {border-bottom:0}
.ranking th {background:#f2f6f6;color:#425d67;font-size:12px;font-weight:600}
.initials {display:inline-block;text-align:center;width:33px;line-height:33px;border-radius:50%;
background:#daf2eb;color:#116553;font-weight:650;font-size:12px;margin-right:10px}
tr:nth-child(3n+2) .initials {background:#e8e5ff;color:#5447a1}
tr:nth-child(3n) .initials {background:#ffedd6;color:#8a5518}
.track {display:inline-block;background:#e3eded;border-radius:8px;width:84px;margin-right:10px}
.track i {display:block;background:#11937f;height:7px;border-radius:8px}
@media (prefers-color-scheme:dark) {
[data-testid="stSidebar"] {background:#142d31;color:#e8f3f2}
.brand {color:#e8f3f2}
}
</style>
""")
session = st.session_state
EXAMPLE = "Find React developers with 3+ years experience; nice to have: TypeScript"


def reset():
    if "agent" in session:
        session.agent.mcp.close()
    for key in list(session):
        if key not in {"mode", "provider", "model_openai", "model_openrouter", "visited"}:
            del session[key]


def show_candidates():
    session.view = "Candidates"


def request(query):
    session.pending = query
    session.view = "Chat"


def record(node, update):
    labels = {"parse": "Parsed request", "extract": "Updated requirements",
              "decide": "Model response", "report": "Prepared response", "finish": "Saved conversation"}
    if node == "search":
        session.steps.append(f"Retrieved passages for {len(update['profiles'])} eligible profiles")
    elif node == "rank":
        session.steps.append(f"Ranked and shortlisted {len(update['shortlist'])} profiles")
    elif node == "tools":
        session.steps.append(f"Tool response · {update['messages'][-1].name}")
    elif node in labels:
        session.steps.append(labels[node])


def ranking(candidates):
    rows = []
    for i, candidate in enumerate(candidates, 1):
        name = candidate["candidate_name"]
        initials = "".join(part[0] for part in name.split()[:2])
        score = candidate["match_score"]
        meta = state["profiles"][candidate["resume_path"]][0][3]
        years = meta.get("experience_years")
        duration = f"{years:g} yrs" if years is not None else "Unknown"
        skills = ", ".join(candidate["matched_skills"]) or "—"
        rows.append(f"""<tr><td>{i}</td><td><span class="initials">{escape(initials)}</span>
            <strong>{escape(name)}</strong></td><td>{escape(skills)}</td><td>{duration}</td>
            <td><span class="track"><i style="width:{score}%"></i></span><b>{score}</b></td></tr>""")
    st.html('<div class="ranking"><table><thead><tr><th>Rank</th><th>Candidate</th>'
            '<th>Matched skills</th><th>Experience</th><th>Score / 100</th></tr></thead>'
            '<tbody>' + "".join(rows) + '</tbody></table></div>')


with st.sidebar:
    st.html('<div class="brand"><span>✓</span>Shortlist</div>')
    st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=reset)
    mode = st.radio("Agent mode", ["Offline", "LLM"], horizontal=True, key="mode", on_change=reset)
    model = None
    if mode == "LLM":
        providers = ["openrouter", "openai"]
        default = 1 if os.getenv("LLM_PROVIDER") == "openai" else 0
        provider = st.selectbox("Provider", providers, index=default, key="provider", on_change=reset)
        fallback = "openai/gpt-4.1-mini" if provider == "openrouter" else "gpt-4.1-mini"
        model_id = st.text_input("Model", os.getenv(provider.upper() + "_MODEL") or fallback,
                                 key="model_" + provider, on_change=reset).strip()
        st.caption("The provider receives chat and tool results. Switching settings starts a new session.")
        if not model_id:
            st.error("Enter a tool-capable model ID.")
            st.stop()
        if "agent" not in session:
            try:
                model = chat_model(provider=provider, model=model_id)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
                st.stop()
    st.divider()

if not (INDEX / "active.txt").exists():
    st.title("Index your resumes")
    st.write("Build the local search index first. MiniLM may download on first use.")
    if st.button("Build index", type="primary"):
        with st.spinner("Indexing resumes…"):
            index_resumes()
        st.rerun()
    st.stop()

if "agent" not in session:
    session.agent = MatchingAgent(model=model)
    session.turns = []
    session.steps = []
    if "visited" not in session and mode == "Offline":
        session.pending = EXAMPLE
    session.visited = True

agent = session.agent
if query := session.pop("pending", None):
    session.steps = []
    start = perf_counter()
    with st.spinner("Working on your request…"):
        answer = agent.ask(query, on_step=record)
    session.elapsed = perf_counter() - start
    snapshot = agent.graph.get_state(agent.config)
    session.confirm = "tools" in snapshot.next
    if not snapshot.next:
        reset()
        st.rerun()
    current = snapshot.values
    if any(step.startswith("Ranked") or step == "Tool response · Screen" for step in session.steps):
        session.round = "Initial screen"
        for key in list(session):
            if key.startswith("review_") or key == "selection":
                del session[key]
        session.reviews = {}
    if current["action"] in {"new", "refine"} and current["shortlist"]:
        answer = f"Shortlisted {len(current['shortlist'])} candidates. " + criteria(current["requirements"])
        if current["changes"]:
            answer += "\n" + "\n".join(current["changes"])
    session.turns.append((query, answer))

state = agent.graph.get_state(agent.config).values
people = state.get("shortlist", [])
by_path = {c["resume_path"]: c for c in people}
req = state.get("requirements")
with st.sidebar:
    st.subheader("Requirements")
    if req:
        for label, values in [("Required", [f"{n:g}+ years {s}" if n else s for s, n in req["must"].items()]),
                              ("Preferred", req["preferred"])]:
            st.caption(label)
            st.text(", ".join(values) or "None")
        st.caption("Minimum experience")
        st.write(f"{req['years']:g} years" if req["years"] is not None else "Any")
    else:
        st.caption("Start a search to see the extracted criteria.")
    st.divider()
    st.caption("Try a search")
    for label, example in [("React developers", EXAMPLE), ("Data engineers", "Data engineer; Must have: Python, SQL"),
                           ("Cloud engineers", "Cloud engineer; Must have: AWS; Preferred: Terraform")]:
        st.button(label, on_click=request, args=(example,), disabled=session.get("confirm", False),
                  width="stretch")
    if session.steps:
        with st.expander("Agent activity", expanded=True):
            for step in session.steps:
                st.caption(step)
            st.caption(f"{session.elapsed:.2f} seconds")

st.title("Candidate matching")
metrics = st.columns(3)
metrics[0].metric("Indexed resumes", agent.resume_count)
metrics[1].metric("Shortlisted", len(people) if req else "—")
metrics[2].metric("Average match score", f"{mean(c['match_score'] for c in people):.1f} / 100" if people else "—")
if session.get("confirm"):
    st.warning(session.turns[-1][1])
    yes, no = st.columns(2)
    yes.button("Save report", on_click=request, args=("yes",), type="primary")
    no.button("Cancel", on_click=request, args=("no",))
    st.stop()

views = ["Chat", "Candidates", "Compare", "Reports"]
view = st.segmented_control("Workspace", views, default="Chat", key="view", selection_mode="single",
                            label_visibility="collapsed") or "Chat"


def name(path):
    return by_path[path]["candidate_name"]


if view == "Chat":
    if len(session.turns) > 1:
        with st.expander("Earlier conversation"):
            for question, response in session.turns[:-1]:
                st.chat_message("user").text(question)
                st.chat_message("assistant").text(response)
    if session.turns:
        question, response = session.turns[-1]
        st.chat_message("user").text(question)
        with st.chat_message("assistant"):
            st.text(response)
            if people:
                ranking(people[:3])
                st.button(f"View all {len(people)} candidates", on_click=show_candidates)
    else:
        st.subheader("Who are you looking for?")
        st.write("Describe a role and its requirements, or try a search from the sidebar.")
    if prompt := st.chat_input("Describe a role, refine criteria or ask about the shortlist"):
        session.pending = prompt
        st.rerun()
elif not people:
    st.info("Search for candidates in Chat or adjust your requirements to get matches.")
elif view == "Candidates":
    ranking(people)
    st.subheader("Candidate details")
    path = st.selectbox("Candidate", list(by_path), format_func=name)
    candidate = by_path[path]
    meta = state["profiles"][path][0][3]
    st.text("Education · " + (meta.get("education") or "Unknown"))
    st.text("Gaps · " + (", ".join(candidate["gaps"]) or "No missing requested skills"))
    st.text(candidate["reasoning"])
    for excerpt in candidate["relevant_excerpts"]:
        st.text(excerpt)
    source = (ROOT / path).resolve()
    if source.parent == ROOT / "resumes" and source.is_file():
        st.download_button("Download resume", source.read_bytes(), file_name=source.name)
    st.subheader("Interview questions")
    st.text(agent.interview(state, path))
elif view == "Compare":
    chosen = st.multiselect("Select up to four candidates", list(by_path), format_func=name,
                            max_selections=4, default=list(by_path)[:3], key="selection")
    if len(chosen) < 2:
        st.info("Choose at least two candidates.")
    else:
        for column, path in zip(st.columns(len(chosen)), chosen):
            candidate = by_path[path]
            with column.container(border=True):
                st.subheader(name(path))
                st.progress(candidate["match_score"], text=f"{candidate['match_score']} / 100")
                for skill in list(req["must"]) + req["preferred"]:
                    st.text(("✓ " if skill in candidate["matched_skills"] else "— ") + skill)
                st.caption("Closest section")
                st.text(candidate["relevant_excerpts"][0])
else:
    st.subheader("Screening rounds")
    stage = st.radio("Report", ["Initial screen", "Deep analysis", "Final recommendations"],
                     key="round", horizontal=True)
    action = {"Initial screen": "report", "Deep analysis": "deep", "Final recommendations": "final"}[stage]
    report = agent.report(dict(state, action=action))["answer"]
    st.caption("Recommendations use the local screening rules. Record your own review below.")
    path = st.selectbox("Review candidate", list(by_path), format_func=name)
    decisions = ["Pending", "Advance", "Hold", "Decline"]
    reviews = session.setdefault("reviews", {})
    decision = st.radio("Human review", decisions, index=decisions.index(reviews.get(path, "Pending")),
                        horizontal=True, key="review_" + path)
    reviews[path] = decision
    summary = "\n".join(f"- {name(p)} · {reviews.get(p, 'Pending')}" for p in by_path)
    output = f"# {stage}\n\n{criteria(req)}\n\n{report}\n\n## Human review\n\n{summary}\n"
    st.download_button("Download Markdown report", output, file_name=f"{action}.md", mime="text/markdown",
                       icon=":material/download:", type="primary")
    st.text(report)

# LLM Resume File Assistant

A Streamlit dashboard and Python CLI for asking questions about indexed resumes with LangChain, matching resumes to a job description, and working with individual files through OpenAI or OpenRouter.

## Features

- `fs_tools.py` provides `read_file`, `list_files`, `write_file`, and `search_in_file`.
- PDF (text-based), DOCX, and TXT resume extraction with metadata and contextual matches.
- Strict workspace-relative paths and safe new-file writes (.txt/.md).
- OpenAI Responses and OpenRouter Chat Completions with visible tool execution logs.
- 100 fictional sample resumes across engineering, design, finance, operations, and other roles.
- Offline tests for both providers and all four file tools.

## Quick start (Python 3.11+)

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

If you already have a .env, edit it in place. Keep .env out of version control.

### OpenRouter

Create a key and set these values in .env. [OpenRouter API keys](https://openrouter.ai/keys)

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-4.1-mini
```

The example model uses paid OpenRouter usage. To try a free model, look for an available :free variant with tool calling and copy its full model ID into OPENROUTER_MODEL. [GPT-4.1 Mini on OpenRouter](https://openrouter.ai/openai/gpt-4.1-mini) · [Models that support tools](https://openrouter.ai/models?supported_parameters=tools)

### Direct OpenAI

Create an OpenAI API key and set these values in .env. [OpenAI API keys](https://platform.openai.com/api-keys)

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_key
OPENAI_MODEL=gpt-4.1-mini
```

Existing setups without LLM_PROVIDER use OpenAI. Both providers use the openai Python package.

## Test without an API key

```bash
python -m pytest -q
```

## CLI usage

```bash
python llm_file_assistant.py
```

Sample queries:

- Read all resumes in the resumes folder.
- Find resumes mentioning Python experience.
- Read resumes/01_aarav_mehta.pdf and create a summary in output/aarav_summary.md.

## Architecture

ResumeAssistant sends tool definitions to the selected provider, executes requested tools locally through FileTools, and sends the tool results back to the model. Those results can contain extracted resume text or search snippets. OpenRouter can route that content to the provider serving the model. [OpenRouter client tools](https://openrouter.ai/docs/guides/features/tool-calling)

## Scope and limitations

Scanned PDFs (without a selectable text layer) need OCR, which this project does not implement. This is a learning demo, not a production document-processing service. It supports nonrecursive directory listings and literal keyword matching. Use only resumes you are authorized to process.

## LangChain walkthrough

Follow one question through the pipeline. *Does Rohan have five years of Python experience?* Use the commands below from the project root with the virtual environment active. Indexing and prompt preview run locally. Answer generation uses the provider and model configured in `.env`.

### 1. Read a resume

```powershell
python resume_rag.py preview resumes/03_rohan_shah.txt
```

`load_resume` in `resume_rag.py` calls `FileTools.read_file`. The reader decodes TXT and Markdown as UTF-8, extracts selectable PDF text with `pypdf`, and collects Word paragraphs and table rows with `python-docx`. Each format produces text and a workspace-relative source path. The preview shows the parsed profile and the chunks that will be indexed.

### 2. Split the text into sections

`split_sections` reads the text line by line. A recognized heading starts a section. It accepts both a separate heading line and an inline heading such as `Skills: Python, Django, React, PostgreSQL`. Rohan's skills belong to the Skills section, while the five-year statement belongs to Experience. This distinction travels with the passages all the way to the prompt.

### 3. Chunk each section and attach metadata

`chunks` applies LangChain's `RecursiveCharacterTextSplitter` inside one section at a time. It tries paragraph breaks, newlines, spaces and finally character boundaries. Each piece fits within **600 characters**. Long sections have a **target overlap of 100 characters**, which helps retain wording near a boundary. Short sections produce one chunk. These settings are measured in characters, and actual overlap depends on the available boundaries.

During indexing, each chunk becomes a LangChain `Document`. Its `page_content` is the excerpt. Its metadata includes the section, source path, candidate name, listed skills, education, and general experience when present. The parser uses the largest stated year count in Experience or Summary. The Skills and Experience passages provide separate evidence when evaluating skill-specific tenure.

### 4. Create embeddings and persist the index

```powershell
python resume_rag.py index
```

`LocalMiniLM` implements LangChain's `embed_documents` and `embed_query` with Chroma's local `all-MiniLM-L6-v2` model. During indexing, it converts each passage into a vector of 384 numbers. The first use downloads the model if the weights are missing. LangChain's `Chroma` integration saves the vector, original text and metadata in `output/resume_index/`. A file path and chunk number identify each passage. [Chroma embedding functions](https://docs.trychroma.com/docs/embeddings/embedding-functions)

The 100 sample resumes produce 492 chunks. Each of the 92 newer resumes includes a Projects section. Rerun `index` after changing documents. The indexer fingerprints the prepared resumes and pipeline version. A matching snapshot can be reused, and a new snapshot becomes active once its passage count is verified.

### 5. Embed the question and retrieve evidence

```powershell
python resume_rag.py ask "Does Rohan have five years of Python experience?" --top-k 2 --preview-prompt
```

`ask_question` in `rag_answers.py` recognizes an indexed full name or unique first name and limits retrieval to the corresponding resume. To select a particular file explicitly, pass `--resume resumes/03_rohan_shah.txt`. With no recognized name or file restriction, retrieval searches across resumes. `--top-k` controls the maximum number of passages, defaulting to four.

The same model embeds the question. Chroma returns the closest eligible passage vectors by cosine distance. A smaller distance indicates a closer match. For the example above, the two excerpts are shown below.

| Source | Section | Retrieved text |
|---|---|---|
| [1] | Skills | Python, Django, React, PostgreSQL |
| [2] | Experience | 5 years developing end-to-end web applications |

### 6. Combine the question, context and instructions

The `--preview-prompt` output shows the exact messages before generation. `QA_PROMPT`, a `ChatPromptTemplate`, builds a system message with the evidence and citation rules. Its human message contains the original question and the retrieved excerpts as numbered JSON records. Each record includes the file, candidate, section and text. The prompt tells the model to cite each factual claim and report when the evidence leaves a fact unknown.

### 7. Generate and check the answer

```powershell
python resume_rag.py ask "Does Rohan have five years of Python experience?" --top-k 2
```

LangChain evaluates `QA_PROMPT | ChatOpenAI | StrOutputParser()`. The prompt formats the messages, `ChatOpenAI` sends them to your configured provider, and the parser extracts the answer text. The command returns the answer and the same numbered sources so you can check the citations against the original file.

An example of an evidence-based answer is *"Rohan lists Python [1] and reports five years developing web applications [2]. His resume leaves the number of years spent using Python unspecified."* The passages are real sample output. The generated wording can vary by model.

## Match profiles to a job

The job matcher uses the same LangChain index. It retrieves all eligible sections before applying the existing skill rules, scoring each resume, and selecting the top candidates.

### 1. Retrieve evidence for a job

```powershell
python job_matcher.py "Build web applications using Python and Django" --top-k 3
```

The same model embeds the job description. Chroma compares that vector with the stored vectors using cosine distance. For instance, the semantic search can connect “web applications” in the job to similar work described with different words. The matcher groups passages by resume path so one person occupies one result. For this small dataset it retrieves all eligible passages before ranking. The default result limit is ten profiles. [Chroma queries](https://docs.trychroma.com/docs/querying-collections/query-and-get)

### 2. Combine meaning with exact skill coverage

Semantic similarity helps with different wording. Literal keyword matching gives explicit tools and technologies their own weight. The matcher recognizes terms from a starter vocabulary and indexed Skills sections. Use repeatable `--skill` options to score other critical terms, including a skill absent from every resume.

The score is `100 × (0.70 × best passage similarity + 0.30 × skill coverage)`, rounded to a whole number. Similarity is `1 − cosine distance`, clipped to 0–1. Coverage is the fraction of requested skills mentioned in the resume. For example, similarity 0.80 and one of two skills yields 71 points. With no named skills the whole score comes from semantic similarity. These weights are a choice for this assignment. The score measures text relevance.

### 3. Apply must-have requirements

```powershell
python job_matcher.py "Python web developer" --must-have Python --min-years 5
python job_matcher.py "Python web developer" --must-have "5+ years Python"
```

Predict both results from Rohan's preview. He passes the first query because he lists Python and reports five years of work. The second query needs a duration explicitly tied to Python, such as “5 years using Python”. Leena Menon documents six years using Python and Nila Krishnan documents five. Both meet this requirement. Rohan's five years refer to web development.

Use repeated `--must-have` flags for independent requirements. The matcher also recognizes `Must have: Python, Django` and simple duration phrases such as `5+ years of Python` in a job description. The parser is rule-based. Use explicit flags for requirements in complex prose.

### Try overlapping skill sets

Run the same search three ways to see how a must-have changes the eligible candidates.

| Command | Expected candidates | Evidence to check |
|---|---|---|
| `python job_matcher.py "Data engineer" --must-have Python --must-have BigQuery` | Leena Menon, Vivaan Sood, Yusuf Khan, Kavya Prasad | All four list both skills. Kavya uses them for route planning alongside SQL and OR-Tools. |
| `python job_matcher.py "Data engineer" --must-have Python --must-have BigQuery --must-have "Apache Airflow" --must-have dbt` | Leena, Vivaan, Yusuf | All three list the same four skills. Their projects cover shipments, subscription billing, and marketing. |
| `python job_matcher.py "Data engineer" --must-have BigQuery --must-have "Apache Airflow" --must-have "5+ years Python"` | Leena | Leena documents six years using Python. Vivaan documents three. Yusuf lists seven years in campaign measurement and describes a Python project without a duration. |

Expected candidates are listed without a ranking guarantee. For another pair with the same skills, compare Maya Kapoor and Farah Ali on React, TypeScript, Redux, and CSS. To exercise an empty result, require both Swift and Kubernetes.

### 4. Read the result and generate an explanation

The result is a JSON object with the original `job_description` and a `top_matches` list. Each match includes the name, resume path, score, matched skills, source excerpts with section labels, and a short explanation. Check a returned excerpt against the original resume to see where the score came from.

```powershell
python job_matcher.py "Build web applications using Python and Django" --top-k 1 --generate
```

This last flag enables **retrieval-augmented generation**. After ranking, the program sends the job description, matched skills and selected excerpts to the OpenAI or OpenRouter model configured in your existing `.env`. The model writes the explanation. Python retains control of the scores and candidate order. Without the flag, the same command produces a local explanation directly from the evidence and scoring formula.

### 5. Check your understanding with the tests

```powershell
python -m pytest -q
```

`tests/test_rag_matching.py` uses fixed distances so you can work out a score by hand. Follow the 93-point example, then read the test where two candidates both list Python and only one provides direct evidence of skill duration. The optional generation test uses a simulated provider.

## Streamlit dashboard

Activate the project environment, install the dependencies and launch the demo from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address localhost
```

Open the local URL printed by Streamlit. If the resume index is missing, select **Build index**. The first run may download MiniLM. Run `python resume_rag.py index` after editing resumes and reload the dashboard.

The dashboard opens with a local React search. Click **New chat** to clear the session. In **Chat**, try “Make TypeScript mandatory” and check the new shortlist and agent activity. **Candidates** shows evidence, gaps, original downloads and screening questions. **Compare** shows up to four profiles. **Reports** lets you switch screening rounds, record your own decisions and download a Markdown report. Export decisions before reranking or changing sessions.

Offline mode uses the local matching rules. For LLM chat, configure a key in `.env` as described in Quick start, then select **LLM** and a provider and model in the sidebar. Switching modes or models starts a fresh session. The selected provider receives chat and tool results. Chats and human reviews are session-local. Run this demo on localhost because it exposes the workspace file tools.

## Conversational matching with LangGraph

Run these commands from the project root in your virtual environment. Index again when resumes change. The first run downloads MiniLM. The matching conversation runs locally without an API key.

```bash
python -m pip install -r requirements.txt
python resume_rag.py index
python matching_agent.py
```

Enter one line per turn. Try this session with the bundled resumes.

```text
Find me candidates with React and 3+ years experience
Compare the top 3 matches side by side
Why did Dinesh rank higher than Elena?
Add TypeScript
Make TypeScript optional
Interview #1
Deep analysis
Final round
New job: Data engineer; Must have: Python, SQL; Nice to have: BigQuery
Remove SQL
Report
Exit
```

### State machine

```mermaid
flowchart TD
    S([START]) --> P[Parse JD or follow-up]
    P -->|New job or refinement| E[Extract requirements]
    E --> Q[Search resume passages in Chroma]
    Q --> R[Rank candidates and select up to 10]
    R --> G[Generate report]
    P -->|Compare, explain, interview, review or file command| G
    G --> H{Human feedback / interrupt}
    H -->|Resume with next message| P
    P -->|Exit or quit| F([END])
```

Each CLI session owns an in-memory LangGraph checkpoint. The graph pauses after each answer. The next message resumes it with the conversation, requirements, evidence, shortlist and review results. Closing the CLI ends the session.

- **Initial screen.** The parser uses patterns and the indexed skill vocabulary. Recognized skills default to required. Use semicolons between clauses and label preferences explicitly. Use `3+ years of React` for skill-specific tenure and `React and 3+ years experience` for general tenure. Check the printed criteria, especially for complex descriptions. Suggestions such as `Add SQL`, `Remove SQL`, and `Raise minimum to 5 years` update one criterion at a time. Use `New job:` to start over.
- **Ranking.** The existing hybrid matcher scores all eligible resumes before the top-ten cutoff. A refinement runs retrieval again, clears the previous review and reports movements, additions and removals. Comparisons and interview questions use the current shortlist. The resume path identifies each profile.
- **Second round.** Deep analysis checks all shortlisted Experience and Projects passages for explicit mentions of matched skills. It shows work examples, evidence gaps and suggestions for improving the resume.
- **Final round.** The demo repeats the evidence check and recommends hire when the score reaches 70, at least one requested skill appears in work examples and every required skill has work evidence. Otherwise it reports a no-hire recommendation with reasons. This illustrative threshold is uncalibrated. A skills-free query cannot meet the work-evidence rule. Review the source excerpts and interview responses before making decisions.

The same CLI exposes the original four workspace tools through MCP. Quote arguments containing spaces.

```text
/list resumes .txt
/read resumes/03_rohan_shah.txt
/search resumes/03_rohan_shah.txt "web applications"
/write output/notes.md "Follow up on project duration."
```

Run `python -m pytest -q tests/test_matching_agent.py` for the conversation scenarios. The scale test uses 100 synthetic profiles with deterministic distances. The bundled index contains 100 fictional resumes (34 PDF, 33 DOCX and 33 TXT).

## Filesystem MCP workflow

Install the dependencies with `python -m pip install -r requirements.txt`. Run
`python matching_agent.py` after indexing as described above. The first file
request launches `filesystem_mcp_server.py` over STDIO. The client initializes
one session per agent and reuses it across follow-ups. For an independent MCP
host, use the virtual environment's Python executable and the absolute server
script path as its argument. No network listener or provider key is needed for
the server.

```mermaid
flowchart TD
    User --> Parse[LangGraph parse]
    Parse -->|Job description| Match[Extract, search index, rank]
    Match --> Report
    Parse -->|Slash command| Report
    Report -->|File command| Client[Filesystem MCP client]
    Parse -->|LLM chat| Decide
    Decide -->|File request| Tools[Chat tool node]
    Tools -->|Read, search, list, watch or batch| Client
    Tools -->|Save report| Approval{User approves?}
    Approval -->|Yes| Client
    Approval -->|No| Decide
    Client <-->|JSON-RPC 2.0 over STDIO| Server[FastMCP tools and resources]
    Server <--> Files[Workspace FileTools]
    Client -->|Chat result or error| Decide
    Client -->|Command result or error| Feedback
    Report -->|Match summary| Feedback
    Decide -->|Final answer| Feedback
    Feedback -->|Next message| Parse
```

Use `tools/list`, `resources/list` and `resources/templates/list` for discovery.
The chat agent uses `resources/read` for resume browsing. Slash commands invoke
`tools/call`. Resource template arguments are percent-encoded URI segments.

| Tool | Readable resource |
|---|---|
| list_files | `filesystem://resumes`, `filesystem://outputs` |
| read_file | `filesystem://resume/{filename}` |
| search_in_file | `filesystem://search/{filename}/{keyword}` |
| write_file | `filesystem://report/{filename}` exposes the saved report. Only a tool call creates a file. |

Tool failures set `isError`. Missing resources return JSON-RPC error `-32002`.
The server rejects absolute paths, parent traversal, symlinks and overwrites.
Use a trusted local workspace. The command tools can access supported files
throughout that workspace. The chat interface limits resume requests to direct
children of `resumes/` and asks before saving under `output/`.

Configure the server in the environment or working directory's `.env` using
`MCP_WORKSPACE` (default project directory), `MCP_WATCH_INTERVAL` (0.25 seconds),
`MCP_MAX_WORKERS` (4) and `MCP_MAX_BATCH_SIZE` (20). An explicit agent workspace
overrides the environment. The vector index remains separate.

### MCP test scenarios

Run `python -m pytest -q tests/test_filesystem_mcp.py tests/test_matching_agent.py`
for actual STDIO discovery, resource reads, invalid requests, path checks, report
approval, watch events, partial batch errors and a scripted LangGraph conversation.

1. Run `/watch resumes 0` to establish a baseline. Add a new TXT, Markdown, PDF
   or DOCX resume, then run `/watch resumes 2`. Expect one new path. Repeat to
   verify it is not reported twice. Each call polls for up to 0–30 seconds
   (default 5). The baseline is per directory and session. Polling can miss
   short-lived files and does not check copy completion or rebuild the index.
2. Run `/batch read resumes/03_rohan_shah.txt resumes/missing.txt`. Expect one
   success and one file error in input order. Try `/batch search Python resumes/03_rohan_shah.txt`
   to inspect matches. Use explicit paths. Batch results are limited to 5 MB.
3. Use the write command above, then read `filesystem://report/notes.md` from
   an MCP host. Repeating the write should fail without changing the file.

## LLM-directed matching with OpenAI or OpenRouter

1. Activate the project environment and run `python -m pip install -r requirements.txt`.
2. Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`, or `LLM_PROVIDER=openrouter` and `OPENROUTER_API_KEY`, in `.env`. Use a tool-capable model supporting `parallel_tool_calls=false`. See Quick start for model settings.
3. Run `python resume_rag.py index` if the index is missing or resumes changed.
4. Start `python matching_agent.py --llm`. Omit the flag to use the local pattern-based interface.

Try these turns in a single session.

```text
Find frontend developers with React and four years overall. TypeScript would be a plus.
Actually, forget the years requirement. Keep the rest.
Compare the first and third matches.
Which projects show the first person's React experience?
Give me screening questions for that person.
Save the shortlist as frontend.md
yes
exit
```

The model sees the current request, recent conversation, criteria, shortlist names and scores, and tool results. A requested file read can send resume text to the configured provider. API usage may incur charges. Slash commands run directly on the local file layer and are excluded from model history.

```mermaid
flowchart TD
    A[User turn] --> P{Parse}
    P -->|Conversation| M[Model selects action]
    M -->|Tool call| T[Validate arguments]
    T -->|Screen| S[Merge requirements and retrieve]
    S --> R[Rank with Python]
    R --> M
    T -->|Compare, interview, evidence, review or read| M
    T -->|SaveReport| C{User confirms}
    C -->|Yes| W[Create report]
    W --> M
    C -->|Cancel| M
    T -->|Invalid arguments| M
    M -->|Answer| H[Human feedback]
    P -->|Slash command| H
    H --> A
    P -->|Exit| E([END])
```

### How the tools use state

- `Screen` accepts a new role or a refinement. Pydantic validates required skills and their durations, preferences, removals and overall years. Omitted fields persist during refinement. Use `clear_years` to drop the overall minimum. Changing a skill category replaces its previous entry. The existing retrieval and ranking functions compute the shortlist and changes.
- `Compare` and `Interview` use one-based ranks in the latest shortlist. `Evidence` retrieves numbered passages, optionally limited to one candidate. `Review` runs the existing report, deep analysis or final review.
- `ResumeFile` lists, reads or searches resumes. `SaveReport` creates a new Markdown or text file containing the current screening report under `output/`. Type `yes` at the confirmation prompt to approve. Other replies cancel.
- The graph allows six sequential tool calls per turn. Each result returns to the model with its call ID. Tool validation errors give the model a chance to correct its request. Python controls scores and eligibility. Check generated explanations against the underlying report and cited passages.

Run `python -m pytest -q` to exercise both provider protocols with mocked HTTP responses and the local conversation tests without API charges.

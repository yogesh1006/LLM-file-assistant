# Deploy the resume assistant on Streamlit Community Cloud

Use **Offline** mode for the first demo. It runs semantic search on the server and needs no chat API key. First-time indexing still needs internet access for MiniLM.

## 1. Choose who can access the app

Streamlit initially follows the GitHub repository's visibility. A public repository starts with a public app. For a restricted demo from the first launch, use a private repository and invite trusted reviewers.

The current web interface forwards slash commands to the CLI file tools. Visitors can read supported workspace files and create new text files. Before a public launch, disable those commands in the web entry point, restrict downloads to fictional resumes and keep server-side report writes disabled. Leave provider keys unset for a public offline demo. For a public repository with the current code, use a local screen-share or a private deployment copy until these changes are in place.

[Streamlit sharing and access settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## 2. Verify and publish the dashboard source

From the repository root on your Mac, run:

```bash
git status -sb
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run streamlit_app.py --server.address localhost
```

Open http://localhost:8501 and test a search. Press Control+C to stop the local server.

For the existing dev branch, publish the dashboard changes with the commands below. Skip this block if the files are already on GitHub. Review the staged file list before committing. Keep .env, .venv, .streamlit/secrets.toml and output/ out of Git.

```bash
git add README.md matching_agent.py rag_answers.py requirements.txt streamlit_app.py tests/test_streamlit_app.py
git diff --cached --stat
git commit -m "Add Streamlit dashboard for conversational resume matching"
git push origin dev
```

Check that streamlit_app.py, requirements.txt, the matching modules and resumes/ appear together on the chosen GitHub branch. For a private copy, select that repository in the next step.

## 3. Create the app

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize the selected repository.
2. Click **Create app** and select the GitHub deployment option.
3. Enter the following settings for this project.

| Field | Value |
| --- | --- |
| Repository | yogesh1006/LLM-file-assistant or your private copy |
| Branch | dev, or main after merging the dashboard |
| Main file path | streamlit_app.py |
| Python | 3.13 if offered, matching the local environment |
| App URL | Choose an available subdomain |

4. In **Advanced settings**, select Python and leave Secrets empty for offline mode. Save and click **Deploy**.
5. Watch the build logs. Once the app opens, verify access settings before sending the URL to reviewers.

[Official deployment walkthrough](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## 4. Build and verify the index

The generated Chroma database lives under output/resume_index/ and is excluded from Git. When prompted, click **Build index** once and wait for the model download and indexing to finish. Repeat if a fresh instance loses its index.

- Confirm the dashboard shows **100 indexed resumes**.
- Start a new chat and enter `Find React developers with 3+ years experience; nice to have: TypeScript`.
- Enter `Make TypeScript mandatory` and check the updated requirements and shortlist.
- Open Candidates, compare two profiles, then open Reports and download a Markdown report.
- Save review decisions before closing the session. They live in session memory.

## 5. Optional LLM mode for a trusted private demo

In the app's settings, open **Secrets** and enter one provider's settings in TOML. Replace placeholders with your values. The chosen model must support tool calling. Provider usage can incur charges. The sidebar permits model changes and selected resume data goes to the provider.

```toml
LLM_PROVIDER = "openrouter"
OPENROUTER_API_KEY = "replace-with-your-key"
OPENROUTER_MODEL = "replace-with-a-tool-capable-model-id"
```

For direct OpenAI, use this block instead.

```toml
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "replace-with-your-key"
OPENAI_MODEL = "gpt-4.1-mini"
```

Save, reload the app, select **LLM**, confirm the provider and model, then try a search followed by `Compare the first and third candidates`. Check Agent activity for the tool responses.

[Streamlit secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Entry point missing | Confirm streamlit_app.py is pushed to the selected branch at the repo root. |
| Dependency build fails | Check the first package error in the build log and confirm the Python version and root requirements.txt. |
| Indexing fails | Check logs for model download or storage errors, then retry Build index when resolved. |
| Provider 404 | Verify the exact model ID and endpoint availability. |
| Provider 429 | Wait for the rate limit to reset or use Offline mode. |

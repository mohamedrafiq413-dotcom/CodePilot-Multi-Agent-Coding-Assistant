# CodePilot

Original CodePilot source and accompanying documentation are available under the [MIT License](LICENSE). Copyright (c) 2026 Mohamedrafiq K.

CodePilot takes a coding task, retrieves guidance from local documents, generates Python and pytest files, and returns a review decision with a test trace. The default MockLLM is a deterministic palindrome demo. Live generation supports Gemini or local Ollama.

> Treat generated code as untrusted. Tests run only in a restricted Docker container. Review generated changes before using them.

## Architecture

```mermaid
flowchart TD
    A[CLI, Streamlit or local FastAPI] --> B[LangGraph run_task]
    B --> S[Start stdio MCP and preload the local index]
    S --> P[Planner]
    P --> R[MCP search_docs]
    R --> C[Coder and MCP write_file]
    C --> T[MCP run_tests in Docker]
    T --> V[Reviewer and test result check]
    V -->|Retry within budget| C
    V -->|Approved or attempts exhausted| O[Result and trace]
```

The graph defaults to three attempts. Approval requires a positive review and a successful pytest result. Task directories are temporary and removed on exit. Results include a task ID, filenames and logs. Optional GitHub, browser and database tools are outside the default graph.

## Windows quick start

Use Python 3.12, PowerShell and Docker Desktop running Linux containers. Run commands from the project root. For the offline tests alone, no Docker daemon, model cache or API key is needed after package installation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
if (!(Test-Path .env)) { Copy-Item .env.example .env }
$env:CODEPILOT_MOCK = "1"
python -m pytest -q -m "not docker and not real_model"
```

Build the image and run the pipeline with fixture retrieval, a real MCP subprocess and isolated Docker tests.

```powershell
docker build -t codepilot-sandbox:latest .\sandbox
python -m pytest -q -m "docker and not real_model"
```

Rebuild after changes to the Dockerfile or runner. Docker mounts input read-only, copies bounded files into a 64 MiB tmpfs and runs as UID 65534 with networking disabled, dropped capabilities and resource limits. Native Linux bind mounts may prevent this UID from reading private host task directories. The Linux integration fixture grants read access only to synthetic input inside a private temporary parent. Production Linux execution needs separate validation.

### Run with real retrieval

Provide an existing local Hugging Face cache containing `sentence-transformers/all-MiniLM-L6-v2`. If needed, point `HF_HOME` at your existing cache root before starting Python. Model loading is local-only. The following commands verify the cache and run the agent without a paid API.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:CODEPILOT_MOCK = "1"
python -m pytest -q -m real_model
python -m codepilot.agents "Write is_palindrome ignoring case and punctuation"
```

The CLI reads process environment variables. FastAPI and Streamlit also load the root `.env`. Keep credentials local. Live Gemini requires `CODEPILOT_MOCK=0` and `GEMINI_API_KEY` and may incur charges. Live generation sends prompts, retrieved material and review context to the provider.

MCP startup has a 90-second deadline. Tool calls default to 240 seconds. Set `CODEPILOT_MCP_TOOL_TIMEOUT_SECONDS` to a positive finite value up to 600. A tool timeout invalidates the session and initiates subprocess cleanup.

## Local API and UI

Set `CODEPILOT_API_TOKEN` in your private `.env` to a random token of at least 32 characters. Generate one locally with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs), authorize with the token and submit `{"task":"Write is_palindrome ignoring case and punctuation"}` to `POST /tasks`. Only loopback clients with bearer authentication may submit tasks. Overlapping API tasks are rejected.

Streamlit runs the workflow directly and has no API bearer guard. Keep it local. In another activated terminal run the following command.

```powershell
python -m streamlit run ui/app.py --server.address 127.0.0.1
```

## Vector RAG and document corpus

Supported source files: Markdown, text, and PDF. Add documents you own or are licensed to use under `docs/`. The server requires a cached `sentence-transformers/all-MiniLM-L6-v2` model. It stores normalized vectors in `.data/vectors/vectors.sqlite3` and ranks them with a NumPy cosine similarity scan over all chunks. Ingestion reuses unchanged vectors and refreshes changed documents. This design targets small local corpora. The agent preloads the index before MCP startup. For standalone semantic sessions use `tools(preload_rag=True)`. Historical ChromaDB files under `.data/chroma/` are left untouched. Reindexing uses source documents, so documents available only in the old database need to be supplied separately.

The bundled corpus includes engineering notes and a fictional sample policy. See [publication review](PUBLICATION.md) for provenance and exclusions. The optional browser tool also requires a local Playwright Chromium installation.

## MCP tools

- `write_file`, `read_file`, `list_files`: restricted to the configured workspace.
- `run_tests`: Docker-only test execution; no host subprocess fallback. Missing images, nonzero results, and output without a passing pytest summary fail closed.
- `search_docs`: SQLite-backed semantic vector retrieval.
- `github_list_files`, `github_create_issue`: optional GitHub API integration using `GITHUB_TOKEN`.
- `browser_open_page`: HTTPS requests for allowlisted domains are fetched through a pinned-IP TLS client and fulfilled to Chromium. Chromium also uses a loopback CONNECT proxy that independently validates and pins destinations, with browser-side DNS disabled. Redirects and all page requests are revalidated; JavaScript, service workers, and WebSockets are disabled, and page requests/response bytes are bounded.
- `database_read_query`: read-only SQLite access to the one database configured in `CODEPILOT_SQLITE_PATH`; only SELECT/WITH/PRAGMA table_info is accepted.

GitHub issue creation is a write action. Use it only when the user explicitly requests that action.

## Local verification and CI

```powershell
python -m pytest -q
```

Local Windows results on December 22, 2026, using Python 3.12 and pytest 9.0.3

| Check | Observed result |
| --- | --- |
| Full regression suite | 85 passed in 23.83 seconds |
| Offline tests without real Docker or embeddings | 83 tests |
| Pipeline with fixture retrieval and MockLLM | 1 test with real MCP and Docker |
| Cached Sentence Transformer | 1 direct semantic retrieval test |
| Separate real MCP smoke check | 6.88 seconds including startup, 3,030 characters retrieved from the replacement corpus |
| Replacement coding benchmark checks | Both reference solutions passed in Docker |
| Separate authenticated FastAPI TestClient check | HTTP 200 with real retrieval and MockLLM, two generated tests passed in Docker |
| Local dependency audit | 147 packages checked, one [temporary Pillow exception](SECURITY.md) |

[GitHub Actions](.github/workflows/ci.yml) defines Python 3.12 offline tests and Docker integration on Ubuntu plus a Windows dependency audit. Pushes, pull requests, manual dispatch and daily schedules trigger the workflow. Package installation and image builds require network access. CI excludes `real_model` tests. The full local run requires the cached model and Docker. Hosted CI and live Gemini remain unverified.

## Official technical references
- LangGraph: https://langchain-ai.github.io/langgraph/
- MCP: https://modelcontextprotocol.io/
- SQLite: https://docs.python.org/3/library/sqlite3.html
- Sentence Transformers: https://www.sbert.net/
- FastAPI: https://fastapi.tiangolo.com/
- Streamlit: https://docs.streamlit.io/
- GitHub REST API: https://docs.github.com/en/rest
- Playwright Python: https://playwright.dev/python/
- pytest: https://docs.pytest.org/

## Optional local Ollama

Use an existing Ollama service with `phi3.5:3.8b` installed. In Streamlit select **Ollama (local) - phi3.5:3.8b**. For the CLI or API, set `$env:CODEPILOT_LLM = "ollama"` before startup. Unset `CODEPILOT_MOCK=1` to change the environment default. Other modes are `mock`, `gemini` and `auto` (default, Gemini with a key and MockLLM otherwise). The UI selection applies to that session.

Local generation posts only to `http://127.0.0.1:11434/api/generate` with proxies and redirects disabled. No pulls or cloud fallback. Each call requests immediate unloading, so multi-agent runs can incur repeated loading time. The existing MCP, cached embedding and Docker prerequisites still apply.

- Python 3.11+, Windows or Linux with /proc/meminfo. Start with at least 4096 MiB available. Every 0.5 seconds the client checks for less than 1536 MiB available and cancels the request if needed. Cancellation requests unloading with a five-second cleanup deadline. This is a host RAM check, not a hard allocation limit.
- Each request allows 6000 input characters, a 2048-token context, 512 generated tokens and 120 seconds. Long prompts may exceed the token window even within the character limit. Complex tasks may fail due to short context, malformed JSON or invalid Python.
- Run `python -m scripts.verify_ollama` from the project root for a single Coder call with six independent palindrome cases in the existing Docker sandbox. Check `ollama ps` afterward. This isolates coding quality from planning, retrieval and model-generated tests.

On 2026-12-24 the direct Coder check failed. Inference took 38.46 s. Docker took 5.60 s and reported a syntax error at `return cleaned extr` during collection. Zero cases ran. The model also included example comments despite instructions. The model was unloaded afterward.

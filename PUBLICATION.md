# Publication review

Reviewed December 22, 2026. The [MIT License](LICENSE) covers Mohamedrafiq K's
original CodePilot source code and accompanying project documentation.
Retain the copyright and permission notice with copies or substantial portions.
External packages, models and any independently supplied materials retain
their own terms.

## Reviewed public files

The current review covers 43 files. The entries below describe the files
present at review time. Review new files and edits separately.

| Area | Included |
| --- | --- |
| Root | `LICENSE`, `README.md`, `PUBLICATION.md`, `SECURITY.md`, `.gitignore`, `.env.example` with empty credentials, `requirements.txt`, `pytest.ini` |
| Application | `api/main.py`, `ui/app.py`, the six Python files directly in `codepilot/` |
| Automation and tests | `.github/workflows/ci.yml`, `scripts/check_audit.py`, ten `tests/test_*.py` modules, `sandbox/Dockerfile`, `sandbox/runner.py`, empty `workspace/.gitkeep` |
| Evaluation and training | `evalkit/__init__.py`, `evalkit/core.py`, `evalkit/benchmark.jsonl`, `finetune/__init__.py`, `finetune/prepare_data.py`, `finetune/train_lora.py` |
| Replacement corpus | `docs/algorithms.md`, `docs/engineering_guidelines.md`, `docs/mcp_and_agent_architecture.md`, `docs/python_testing.md`, `docs/sample_security_policy.md`, `docs/vector_rag.md` |

## Content provenance

All six public notes were newly written for CodePilot using a fictional
parcel depot and the implementation in this project. The five new benchmark
cases cover crate counts, printer selection, shelf capacity, scanner changes
and duplicate print prevention. They include new prompts, expected results,
pytest examples and a grading rubric. No customer data or external dataset
is needed. The evaluation test uses new reference answers keyed by case ID.

The previous materials lacked confirmed redistribution rights. Byte-for-byte
copies of the six notes, benchmark and associated test are preserved under
`.local-originals/` with a SHA-256 manifest. That directory is private and
excluded from the release. Never distribute a zip of the entire working folder.

## Keep local

Exclude environment secrets, backup files, private document additions,
generated training splits and extra examples, checkpoints, weights, caches,
virtual environments, raw test logs, task outputs and all databases. This
includes both historical ChromaDB data and the active SQLite index. Rebuild
the index from the public notes with a locally supplied model.

Review the final file list and run a dedicated secret scanner before release.
The current review used filename rules and credential patterns.

The workflow has been checked locally. Confirm hosted results before adding
a passing badge. The Linux Docker integration uses a synthetic fixture with
test-specific read permissions. Validate ordinary native Linux workspaces
before advertising Linux runtime support. Recheck the [Pillow exception](SECURITY.md)
by its expiry date.

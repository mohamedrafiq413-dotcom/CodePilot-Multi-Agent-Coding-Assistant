"""FastAPI interface for CodePilot."""
from __future__ import annotations
import asyncio, ipaddress, logging, os, secrets, sqlite3
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
from codepilot.agents import run_task
from codepilot.llm import get_llm

logger = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)
_TASK_LOCK_DB = Path(os.environ.get("CODEPILOT_TASK_LOCK_DB", ROOT / ".data" / "api_task_lock.sqlite3"))
app = FastAPI(title="CodePilot API", version="1.0.0", description="Multi-agent coding assistant with MCP, vector RAG and sandboxed pytest.")

class TaskRequest(BaseModel):
    task: str = Field(min_length=5, max_length=2000)

@app.get("/health")
def health():
    return {"status": "ok", "llm_mode": "gemini" if os.getenv("GEMINI_API_KEY") and os.getenv("CODEPILOT_MOCK") != "1" else "mock"}


def _authorize_local_request(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    client_host = request.client.host if request.client else ""
    try:
        local_client = ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        local_client = False
    if not local_client:
        raise HTTPException(status_code=403, detail="This API is available only to local clients.")

    token = os.environ.get("CODEPILOT_API_TOKEN", "")
    if len(token) < 32:
        raise HTTPException(status_code=503, detail="Configure a random CODEPILOT_API_TOKEN of at least 32 characters.")
    if credentials is None or not secrets.compare_digest(credentials.credentials, token):
        raise HTTPException(
            status_code=401,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _run_task_sync(task: str) -> dict:
    return asyncio.run(run_task(task, get_llm(), workspace=str(ROOT / "workspace")))


def _acquire_task_slot() -> sqlite3.Connection | None:
    lock_db = Path(os.environ.get("CODEPILOT_TASK_LOCK_DB", _TASK_LOCK_DB)).expanduser().resolve()
    lock_db.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(lock_db),
        timeout=0,
        isolation_level=None,
        check_same_thread=False,
    )
    try:
        connection.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        connection.close()
        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
            return None
        raise
    return connection


def _run_task_with_slot(task: str, slot: sqlite3.Connection) -> dict:
    try:
        return _run_task_sync(task)
    finally:
        try:
            slot.rollback()
        finally:
            slot.close()


def _observe_background_task(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error(
            "Detached CodePilot task failed",
            exc_info=(type(error), error, error.__traceback__),
        )


@app.post("/tasks", dependencies=[Depends(_authorize_local_request)])
async def create_task(task_request: TaskRequest):
    slot = _acquire_task_slot()
    if slot is None:
        raise HTTPException(
            status_code=503,
            detail="Another task is already running. Retry after it completes.",
            headers={"Retry-After": "1"},
        )
    try:
        worker = asyncio.create_task(
            asyncio.to_thread(_run_task_with_slot, task_request.task, slot)
        )
    except BaseException:
        slot.rollback()
        slot.close()
        raise
    worker.add_done_callback(_observe_background_task)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        logger.info("Task request cancelled; background task continues under its concurrency slot")
        raise
    except Exception as exc:
        logger.exception("CodePilot task failed")
        raise HTTPException(status_code=500, detail="Task execution failed. Check the server logs.") from exc

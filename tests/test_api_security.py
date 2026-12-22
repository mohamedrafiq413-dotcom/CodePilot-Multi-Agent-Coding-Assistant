import asyncio
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

import api.main as api


TOKEN = "t" * 40


@pytest.fixture(autouse=True)
def isolate_task_lock(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEPILOT_TASK_LOCK_DB", str(tmp_path / "api-task-lock.sqlite3"))


def _client():
    return TestClient(api.app, client=("127.0.0.1", 54321))


def _hold_api_slot_in_process(db_path, acquired, release):
    os.environ["CODEPILOT_TASK_LOCK_DB"] = db_path
    slot = api._acquire_task_slot()
    acquired.set()
    if slot is not None:
        release.wait(10)
        slot.rollback()
        slot.close()


def test_task_endpoint_requires_local_bearer_token(monkeypatch):
    monkeypatch.delenv("CODEPILOT_API_TOKEN", raising=False)
    with _client() as client:
        assert client.post("/tasks", json={"task": "Write a safe function"}).status_code == 503

        monkeypatch.setenv("CODEPILOT_API_TOKEN", TOKEN)
        assert client.post("/tasks", json={"task": "Write a safe function"}).status_code == 401
        assert client.post(
            "/tasks",
            json={"task": "Write a safe function"},
            headers={"Authorization": "Bearer " + "x" * 40},
        ).status_code == 401


def test_task_endpoint_rejects_non_loopback_clients(monkeypatch):
    monkeypatch.setenv("CODEPILOT_API_TOKEN", TOKEN)
    with TestClient(api.app, client=("192.0.2.10", 54321)) as client:
        response = client.post(
            "/tasks",
            json={"task": "Write a safe function"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    assert response.status_code == 403


def test_task_endpoint_runs_with_token_and_releases_concurrency_guard(monkeypatch):
    monkeypatch.setenv("CODEPILOT_API_TOKEN", TOKEN)
    monkeypatch.setattr(
        api,
        "run_task",
        lambda *args, **kwargs: asyncio.sleep(0, result={"approved": False, "files": []}),
    )
    with _client() as client:
        response = client.post(
            "/tasks",
            json={"task": "Write a safe function"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert response.status_code == 200
        assert response.json()["files"] == []


def test_task_endpoint_rejects_overlapping_tasks(monkeypatch):
    monkeypatch.setenv("CODEPILOT_API_TOKEN", TOKEN)
    started = threading.Event()
    release = threading.Event()

    async def slow_task(*args, **kwargs):
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return {"approved": False, "files": []}

    monkeypatch.setattr(api, "run_task", slow_task)
    with _client() as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(
                client.post,
                "/tasks",
                json={"task": "Write a safe function"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            assert started.wait(5)
            second = client.post(
                "/tasks",
                json={"task": "Write a different safe function"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            release.set()
            assert first.result(timeout=10).status_code == 200
    assert second.status_code == 503
    assert second.headers["Retry-After"] == "1"


def test_task_lock_is_shared_across_worker_processes(tmp_path, monkeypatch):
    lock_db = str(tmp_path / "api-lock.sqlite3")
    monkeypatch.setenv("CODEPILOT_TASK_LOCK_DB", lock_db)
    context = multiprocessing.get_context("spawn")
    acquired = context.Event()
    release = context.Event()
    worker = context.Process(
        target=_hold_api_slot_in_process,
        args=(lock_db, acquired, release),
    )
    worker.start()
    try:
        assert acquired.wait(10)
        assert api._acquire_task_slot() is None
    finally:
        release.set()
        worker.join(timeout=10)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)

    assert worker.exitcode == 0
    slot = api._acquire_task_slot()
    assert slot is not None
    slot.rollback()
    slot.close()


def test_cancelled_request_keeps_slot_until_background_work_finishes(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEPILOT_TASK_LOCK_DB", str(tmp_path / "api-lock.sqlite3"))
    started = threading.Event()
    release = threading.Event()

    def blocked_task(task):
        started.set()
        release.wait(5)
        return {"approved": False, "files": []}

    monkeypatch.setattr(api, "_run_task_sync", blocked_task)

    async def verify():
        request = asyncio.create_task(
            api.create_task(api.TaskRequest(task="Write a safe function"))
        )
        assert await asyncio.to_thread(started.wait, 5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

        with pytest.raises(HTTPException) as busy:
            await api.create_task(api.TaskRequest(task="Write another safe function"))
        assert busy.value.status_code == 503

        release.set()
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            slot = await asyncio.to_thread(api._acquire_task_slot)
            if slot is not None:
                slot.rollback()
                slot.close()
                return
            await asyncio.sleep(0.05)
        raise AssertionError("task lock remained held after background work completed")

    asyncio.run(verify())

import asyncio
import threading

import mcp.client.stdio as stdio
import pytest

from codepilot import agents, mcp_server


@pytest.mark.parametrize("enabled", [False, True])
def test_server_preloads_only_on_request(monkeypatch, tmp_path, enabled):
    events = []

    def load():
        assert threading.current_thread() is threading.main_thread()
        events.append("load")

    # Avoid scheduling a process-wide diagnostic dump inside pytest.
    monkeypatch.delenv("CODEPILOT_DEBUG_RAG", raising=False)
    monkeypatch.setenv("CODEPILOT_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("CODEPILOT_PRELOAD_RAG", "1" if enabled else "0")
    monkeypatch.setattr(mcp_server, "_get_index", load)
    monkeypatch.setattr(mcp_server.mcp, "run", lambda: events.append("run"))
    monkeypatch.setattr(mcp_server.logging, "basicConfig", lambda **kw: None)
    mcp_server.main()
    assert events == (["load", "run"] if enabled else ["run"])


@pytest.mark.parametrize("cancel", [False, True])
def test_stalled_startup_reaps_child(monkeypatch, tmp_path, cancel):
    params = agents.StdioServerParameters
    spawn = stdio._create_platform_compatible_process
    children = []
    started = asyncio.Event()

    def stalled_server(**kwargs):
        assert kwargs["env"]["CODEPILOT_PRELOAD_RAG"] == ("0" if cancel else "1")
        kwargs["args"] = ["-c", "import time; time.sleep(60)"]
        return params(**kwargs)

    async def capture(*args, **kwargs):
        children.append(await spawn(*args, **kwargs))
        started.set()
        return children[-1]

    monkeypatch.setenv("CODEPILOT_PRELOAD_RAG", "1")
    monkeypatch.setattr(agents, "StdioServerParameters", stalled_server)
    monkeypatch.setattr(stdio, "_create_platform_compatible_process", capture)
    monkeypatch.setattr(agents, "MCP_STARTUP_TIMEOUT_SECONDS", 10 if cancel else 1)

    async def open_session():
        async with agents.tools(str(tmp_path)) as session:
            pytest.fail("Unexpected handshake")

    async def exercise():
        if cancel:
            task = asyncio.create_task(open_session())
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(TimeoutError, match="MCP startup timed out"):
                await agents.run_task("startup test", None, workspace=str(tmp_path))
        assert len(children) == 1
        assert children[0].returncode is not None
        assert not list(tmp_path.iterdir())

    asyncio.run(asyncio.wait_for(exercise(), 20))

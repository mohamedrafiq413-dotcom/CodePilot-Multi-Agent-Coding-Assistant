import asyncio
import ipaddress
import socket
import tempfile
import threading
import textwrap

import pytest

import mcp.client.stdio as mcp_stdio
import codepilot.agents as agents
from codepilot.agents import call, tools
from codepilot import mcp_server
from codepilot.mcp_server import _safe


ALLOWED = {"docs.example.com"}
PUBLIC_DNS = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
]


class FakeResponse:
    def __init__(self, status=200, location=None, body=b"page"):
        self.status = status
        self.location = location
        self.body = body

    def getheader(self, name):
        return self.location if name.lower() == "location" else None

    def read(self, size=-1):
        return self.body[:size]

    def getheaders(self):
        return [("Content-Type", "text/html; charset=utf-8")]


class FakeConnection:
    connections = []
    response = FakeResponse()

    def __init__(self, host, address):
        self.host = host
        self.address = address
        self.connections.append(self)

    def request(self, method, target, headers):
        self.requested = (method, target, headers)

    def getresponse(self):
        return self.response

    def close(self):
        pass


class FakeRoute:
    def __init__(self, url, method="GET"):
        self.request = type("Request", (), {
            "url": url,
            "method": method,
            "headers": {},
        })()
        self.aborted = False
        self.fulfilled = None

    def abort(self, reason):
        self.aborted = reason

    def fulfill(self, **kwargs):
        self.fulfilled = kwargs


def _dns_answers(address):
    family = socket.AF_INET6 if ipaddress.ip_address(address).version == 6 else socket.AF_INET
    return [(family, socket.SOCK_STREAM, 6, "", (address, 443))]


def test_browser_pins_the_validated_ip_for_the_connection(monkeypatch):
    FakeConnection.connections = []
    FakeConnection.response = FakeResponse()
    monkeypatch.setattr(mcp_server.socket, "getaddrinfo", lambda *args, **kwargs: PUBLIC_DNS)
    monkeypatch.setattr(mcp_server, "_PinnedHTTPSConnection", FakeConnection)

    route = FakeRoute("https://docs.example.com/page?topic=security")
    mcp_server._guard_browser_request(route, ALLOWED)

    assert route.aborted is False
    assert route.fulfilled["status"] == 200
    assert route.fulfilled["body"] == b"page"
    assert len(FakeConnection.connections) == 1
    connection = FakeConnection.connections[0]
    assert connection.address == "8.8.8.8"
    assert connection.requested[1] == "/page?topic=security"


def test_browser_rechecks_dns_and_blocks_rebinding_to_loopback(monkeypatch):
    answers = iter([PUBLIC_DNS, _dns_answers("127.0.0.1")])
    monkeypatch.setattr(mcp_server.socket, "getaddrinfo", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(mcp_server, "_PinnedHTTPSConnection", FakeConnection)
    FakeConnection.connections = []

    first_request = FakeRoute("https://docs.example.com/")
    mcp_server._guard_browser_request(first_request, ALLOWED)
    rebound_request = FakeRoute("https://docs.example.com/secret")
    mcp_server._guard_browser_request(rebound_request, ALLOWED)

    assert first_request.fulfilled is not None
    assert rebound_request.aborted == "blockedbyclient"
    assert len(FakeConnection.connections) == 1


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.1", "::1", "169.254.1.1",
        "0.0.0.0", "192.0.2.1", "224.0.0.1", "::ffff:127.0.0.1",
    ],
)
def test_browser_rejects_non_public_destinations(monkeypatch, address):
    monkeypatch.setattr(
        mcp_server.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_answers(address),
    )
    with pytest.raises(ValueError, match="non-public"):
        mcp_server._validate_browser_destination("https://docs.example.com/", ALLOWED)


def test_browser_rejects_credentials_and_nonstandard_ports(monkeypatch):
    monkeypatch.setattr(mcp_server.socket, "getaddrinfo", lambda *args, **kwargs: PUBLIC_DNS)
    with pytest.raises(ValueError, match="HTTPS"):
        mcp_server._validate_browser_destination(
            "https://user:pass@docs.example.com/", ALLOWED
        )
    with pytest.raises(ValueError, match="port 443"):
        mcp_server._validate_browser_destination(
            "https://docs.example.com:8443/", ALLOWED
        )


def test_browser_blocks_redirect_to_non_allowlisted_host(monkeypatch):
    monkeypatch.setattr(mcp_server.socket, "getaddrinfo", lambda *args, **kwargs: PUBLIC_DNS)
    monkeypatch.setattr(mcp_server, "_PinnedHTTPSConnection", FakeConnection)
    FakeConnection.response = FakeResponse(
        status=302,
        location="https://attacker.example/collect",
        body=b"",
    )

    route = FakeRoute("https://docs.example.com/redirect")
    mcp_server._guard_browser_request(route, ALLOWED)

    assert route.aborted == "blockedbyclient"
    assert route.fulfilled is None


def test_browser_limits_each_response_body(monkeypatch):
    monkeypatch.setattr(mcp_server.socket, "getaddrinfo", lambda *args, **kwargs: PUBLIC_DNS)
    monkeypatch.setattr(mcp_server, "_PinnedHTTPSConnection", FakeConnection)
    FakeConnection.response = FakeResponse(body=b"x" * (mcp_server.MAX_BROWSER_RESPONSE_BYTES + 1))

    route = FakeRoute("https://docs.example.com/large")
    mcp_server._guard_browser_request(route, ALLOWED)

    assert route.aborted == "blockedbyclient"


def test_browser_request_and_page_byte_budgets_are_enforced():
    budget = mcp_server._BrowserBudget()
    for _ in range(mcp_server.MAX_BROWSER_REQUESTS):
        budget.begin_request()
    with pytest.raises(ValueError, match="request limit"):
        budget.begin_request()

    budget = mcp_server._BrowserBudget()
    budget.account_response(mcp_server.MAX_BROWSER_PAGE_BYTES)
    with pytest.raises(ValueError, match="16 MiB"):
        budget.account_response(1)


@pytest.mark.parametrize(
    "authority",
    ["docs.example.com", "docs.example.com:80", "[::1]:443", "user@docs.example.com:443"],
)
def test_controlled_proxy_rejects_malformed_or_unsafe_authorities(authority):
    with pytest.raises(ValueError):
        host, port = mcp_server._parse_connect_authority(authority)
        destination = f"https://[{host}]:{port}/" if ":" in host else f"https://{host}:{port}/"
        mcp_server._validate_browser_destination(destination, ALLOWED)


def test_browser_websockets_are_blocked():
    class WebSocket:
        def close(self, *, code=None, reason=None):
            self.closed = (code, reason)

    websocket = WebSocket()
    mcp_server._block_browser_websocket(websocket)
    assert websocket.closed == (1008, "WebSocket access is disabled")


def test_mcp_file_scope_rejects_sibling_task_workspace(tmp_path, monkeypatch):
    task_workspace = tmp_path / "task-one"
    sibling_workspace = tmp_path / "task-two"
    task_workspace.mkdir()
    sibling_workspace.mkdir()
    (sibling_workspace / "secret.txt").write_text("private", encoding="utf-8")
    monkeypatch.setenv("CODEPILOT_WORKSPACE", str(task_workspace))

    with pytest.raises(ValueError, match="relative|escapes workspace"):
        _safe("../task-two/secret.txt")


def test_mcp_tool_sessions_get_separate_task_directories():
    async def verify():
        with tempfile.TemporaryDirectory() as base:
            async with tools(base) as first:
                await call(first, "write_file", path="private.txt", content="one")
                async with tools(base) as second:
                    assert await call(second, "list_files") == ""
                    await call(second, "write_file", path="private.txt", content="two")
                assert await call(first, "read_file", path="private.txt") == "one"

    asyncio.run(verify())


def test_mcp_write_file_enforces_per_file_and_workspace_limits(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEPILOT_WORKSPACE", str(tmp_path))
    with pytest.raises(ValueError, match="file exceeds"):
        mcp_server.write_file("large.py", "x" * (mcp_server.MAX_WORKSPACE_FILE_BYTES + 1))

    monkeypatch.setattr(mcp_server, "MAX_WORKSPACE_BYTES", 3)
    mcp_server.write_file("small.py", "abc")
    with pytest.raises(ValueError, match="workspace exceeds"):
        mcp_server.write_file("other.py", "d")


def test_mcp_write_file_enforces_workspace_file_count(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEPILOT_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(mcp_server, "MAX_WORKSPACE_FILES", 1)
    mcp_server.write_file("one.py", "x")
    with pytest.raises(ValueError, match="workspace exceeds"):
        mcp_server.write_file("two.py", "x")


def test_search_docs_returns_successful_mocked_results(monkeypatch):
    class Index:
        def search(self, query, k):
            assert query == "pytest"
            assert k == 4
            return [{"source": "guide.md", "score": 0.9, "text": "Run pytest."}]

    monkeypatch.setattr(mcp_server, "_get_index", lambda: Index())
    result = asyncio.run(mcp_server.search_docs("pytest"))
    assert result == "[guide.md | cosine_similarity=0.900]\nRun pytest."


def test_search_docs_returns_mocked_results_over_mcp_client(monkeypatch, tmp_path):
    server_script = textwrap.dedent(
        """
        import codepilot.mcp_server as server

        class Index:
            def search(self, query, k):
                assert query == "pytest"
                assert k == 4
                return [{"source": "guide.md", "score": 0.9, "text": "Run pytest."}]

        server._get_index = lambda: Index()
        server.mcp.run()
        """
    )
    server_parameters = agents.StdioServerParameters

    def fake_server_parameters(**kwargs):
        return server_parameters(
            command=kwargs["command"],
            args=["-c", server_script],
            env=kwargs["env"],
        )

    monkeypatch.setattr(agents, "StdioServerParameters", fake_server_parameters)

    async def exercise():
        async with agents._session_for_workspace(tmp_path) as session:
            result = await call(session, "search_docs", query="pytest")
            assert result == "[guide.md | cosine_similarity=0.900]\nRun pytest."

    asyncio.run(exercise())


def test_search_docs_keeps_event_loop_responsive_during_blocked_search(monkeypatch):
    search_started = threading.Event()
    release_search = threading.Event()
    loop_responsive = threading.Event()

    class Index:
        def search(self, query, k):
            assert k == 4
            search_started.set()
            release_search.wait(timeout=3)
            return [{"source": "guide.md", "score": 1.0, "text": query}]

    monkeypatch.setattr(mcp_server, "_get_index", lambda: Index())

    async def exercise():
        search_task = asyncio.create_task(mcp_server.search_docs("pytest"))
        await asyncio.sleep(0.01)
        loop_responsive.set()
        return await search_task

    def run_search():
        asyncio.run(exercise())

    thread = threading.Thread(target=run_search)
    thread.start()
    try:
        assert search_started.wait(timeout=1)
        assert loop_responsive.wait(timeout=0.5)
    finally:
        release_search.set()
        thread.join(timeout=2)
    assert not thread.is_alive()


def test_search_docs_serializes_lazy_index_initialization(monkeypatch):
    creations = []
    creation_lock = threading.Lock()
    initialization_started = threading.Event()
    release_initialization = threading.Event()
    lock_contended = threading.Event()

    class ObservedLock:
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                lock_contended.set()
                self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self._lock.release()

    class Index:
        def ingest(self):
            pass

        def search(self, query, k):
            assert k == 4
            return [{"source": "guide.md", "score": 1.0, "text": query}]

    def create_index(*_args, **_kwargs):
        assert _args == (mcp_server.DOCS,)
        assert _kwargs == {"persist_dir": mcp_server.ROOT / ".data" / "vectors"}
        with creation_lock:
            creations.append(True)
        initialization_started.set()
        if not release_initialization.wait(timeout=2):
            raise TimeoutError("test did not release index initialization")
        return Index()

    monkeypatch.setattr(mcp_server, "_index", None)
    monkeypatch.setattr(mcp_server, "_index_lock", ObservedLock())
    monkeypatch.setattr(mcp_server, "DocIndex", create_index)

    async def exercise():
        limiter = mcp_server.anyio.to_thread.current_default_thread_limiter()
        original_thread_limit = limiter.total_tokens
        limiter.total_tokens = max(2, original_thread_limit)
        first = asyncio.create_task(mcp_server.search_docs("first"))
        second = None
        try:
            assert await asyncio.to_thread(initialization_started.wait, 1)
            second = asyncio.create_task(mcp_server.search_docs("second"))
            assert await asyncio.to_thread(lock_contended.wait, 1)
        finally:
            release_initialization.set()
            await asyncio.gather(
                first,
                *(task for task in (second,) if task is not None),
                return_exceptions=True,
            )
            limiter.total_tokens = original_thread_limit

    asyncio.run(exercise())
    assert len(creations) == 1


def test_call_times_out_and_cancels_pending_tool(monkeypatch):
    monkeypatch.setenv(agents.MCP_TOOL_TIMEOUT_ENV, "0.02")
    cancelled = asyncio.Event()

    class SlowSession:
        async def call_tool(self, name, arguments):
            assert name == "slow"
            assert arguments == {}
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    async def exercise():
        with pytest.raises(TimeoutError, match="slow timed out"):
            await call(SlowSession(), "slow")
        assert cancelled.is_set()

    asyncio.run(exercise())


def test_call_rejects_invalid_timeout_configuration(monkeypatch):
    for value in ("inf", "nan", "0", "-1", "601", "invalid"):
        monkeypatch.setenv(agents.MCP_TOOL_TIMEOUT_ENV, value)
        with pytest.raises(ValueError, match="no greater than 600"):
            asyncio.run(call(object(), "tool"))


def test_call_accepts_maximum_timeout(monkeypatch):
    monkeypatch.setenv(agents.MCP_TOOL_TIMEOUT_ENV, "600")

    class Result:
        isError = False
        content = []

    class Session:
        async def call_tool(self, name, arguments):
            return Result()

    assert asyncio.run(call(Session(), "tool")) == ""


def test_call_preserves_unrelated_timeout_errors(monkeypatch):
    monkeypatch.setenv(agents.MCP_TOOL_TIMEOUT_ENV, "1")

    class TimeoutSession:
        async def call_tool(self, name, arguments):
            raise TimeoutError("underlying operation timeout")

    with pytest.raises(TimeoutError, match="underlying operation timeout") as exc:
        asyncio.run(call(TimeoutSession(), "tool"))
    assert "MCP tool tool timed out" not in str(exc.value)


@pytest.mark.parametrize("cancel_request", [False, True], ids=["timeout", "cancellation"])
def test_timeout_or_cancellation_invalidates_and_reaps_mcp_subprocess(
    monkeypatch, tmp_path, cancel_request
):
    server_script = textwrap.dedent(
        """
        import anyio
        import os
        import threading
        from pathlib import Path
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("blocked-test-tool")

        @server.tool()
        async def block() -> str:
            Path(os.environ["CODEPILOT_TEST_TOOL_STARTED"]).write_text("started")
            await anyio.to_thread.run_sync(
                threading.Event().wait,
                abandon_on_cancel=True,
            )
            return "unreachable"

        server.run()
        """
    )
    server_parameters = agents.StdioServerParameters

    def fake_server_parameters(**kwargs):
        return server_parameters(
            command=kwargs["command"],
            args=["-c", server_script],
            env=kwargs["env"],
        )

    monkeypatch.setattr(
        agents,
        "StdioServerParameters",
        fake_server_parameters,
    )
    monkeypatch.setenv(agents.MCP_TOOL_TIMEOUT_ENV, "1")
    started_path = tmp_path / "tool_started"
    monkeypatch.setenv("CODEPILOT_TEST_TOOL_STARTED", str(started_path))

    processes = []
    create_process = mcp_stdio._create_platform_compatible_process

    async def capture_process(*process_args, **process_kwargs):
        process = await create_process(*process_args, **process_kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(mcp_stdio, "_create_platform_compatible_process", capture_process)

    async def exercise():
        async with agents._session_for_workspace(tmp_path) as session:
            request = asyncio.create_task(call(session, "block"))
            deadline = asyncio.get_running_loop().time() + 2
            while not started_path.exists() and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            assert started_path.exists(), "MCP tool did not start"
            if cancel_request:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                with pytest.raises(TimeoutError, match="block timed out"):
                    await request
                with pytest.raises(RuntimeError, match="invalidated"):
                    await call(session, "block")
                assert len(processes) == 1
                await asyncio.wait_for(processes[0].wait(), timeout=1)

        assert len(processes) == 1
        await asyncio.wait_for(processes[0].wait(), timeout=1)

    asyncio.run(exercise())

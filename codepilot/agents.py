"""LangGraph Planner -> RAG -> Coder -> sandboxed tests -> Reviewer workflow."""
from __future__ import annotations
import asyncio, json, math, os, re, sys, tempfile
import shutil
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TypedDict, Any
import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from codepilot.sandbox import pytest_succeeded

PLANNER = ('You are the PLANNER agent. Return JSON only: {"steps":[...],"module":"solution.py","test_module":"test_solution.py"}. '
           'Choose simple relative Python filenames. Never request shell commands or secrets.')
CODER = ('You are the CODER agent. Return only one fenced Python code block for the requested file. '
         'Write maintainable code and tests. Never include network calls, credential access, destructive actions, or subprocess execution.')
REVIEWER = 'You are the REVIEWER agent. Return JSON only: {"approved":true|false,"feedback":"..."}. Approve only when test output explicitly reports success.'
DEFAULT_MCP_TOOL_TIMEOUT_SECONDS = 240.0
MAX_MCP_TOOL_TIMEOUT_SECONDS = 600.0
MCP_TOOL_TIMEOUT_ENV = "CODEPILOT_MCP_TOOL_TIMEOUT_SECONDS"
MCP_STARTUP_TIMEOUT_SECONDS = 90.0


def _extract_json(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"LLM did not return valid JSON: {raw[:300]}")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("LLM JSON response must be an object")
    return value


def _code(raw: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", raw, re.S | re.I)
    if not match:
        raise ValueError("Coder response did not contain a fenced Python code block")
    return match.group(1).strip() + "\n"


class AgentState(TypedDict, total=False):
    task: str; plan: dict; context: str; feedback: str; iteration: int; max_iters: int
    approved: bool; test_output: str; files: list[str]; log: list[dict[str, Any]]


def _new_task_workspace(base: str | Path | None = None) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    workspace_base = Path(base) if base is not None else project_root / "workspace"
    workspace_base = workspace_base.expanduser().resolve()
    workspace_base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="task-", dir=workspace_base)).resolve()


def _remove_task_workspace(workspace: Path, base: str | Path | None = None) -> None:
    """Remove only a real task directory created directly under its workspace base."""
    project_root = Path(__file__).resolve().parents[1]
    workspace_base = Path(base) if base is not None else project_root / "workspace"
    workspace_base = workspace_base.expanduser().resolve()
    candidate = Path(workspace).absolute()
    if candidate.is_symlink():
        raise ValueError("Refusing to remove a symlink task workspace")
    resolved = candidate.resolve(strict=True)
    if (resolved.parent != workspace_base or not resolved.name.startswith("task-")
            or not resolved.is_dir()):
        raise ValueError("Refusing to remove an invalid task workspace")
    shutil.rmtree(resolved)


def _log_workspace_cleanup_error(workspace: Path, error: BaseException) -> None:
    import logging
    logging.getLogger(__name__).error("Could not remove task workspace %s: %s", workspace, error)


@asynccontextmanager
async def _owned_task_workspace(base: str | Path | None = None):
    workspace = _new_task_workspace(base)
    try:
        yield workspace
    except BaseException:
        try:
            _remove_task_workspace(workspace, base)
        except Exception as cleanup_error:
            _log_workspace_cleanup_error(workspace, cleanup_error)
        raise
    else:
        _remove_task_workspace(workspace, base)


def _review_approved(verdict: dict, test_output: str) -> bool:
    if verdict.get("approved") is not True:
        return False
    header, separator, output = test_output.partition("\n")
    if not separator or not header.startswith("exit_code="):
        return False
    try:
        exit_code = int(header.removeprefix("exit_code="))
    except ValueError:
        return False
    return pytest_succeeded(exit_code, output)


class _ManagedClientSession:
    def __init__(self, session, close_requested: asyncio.Event, owner: asyncio.Task):
        self._session = session
        self._close_requested = close_requested
        self._owner = owner
        self._state_lock = asyncio.Lock()
        self._active_calls: set[asyncio.Task] = set()
        self._invalidated = False

    def __getattr__(self, name):
        return getattr(self._session, name)

    async def call_tool(self, name, arguments=None, *args, **kwargs):
        current = asyncio.current_task()
        if current is None:
            raise RuntimeError("MCP tool calls require an active asyncio task")
        async with self._state_lock:
            if self._invalidated:
                raise RuntimeError("MCP session is invalidated and cannot be reused")
            self._active_calls.add(current)
        try:
            return await self._session.call_tool(name, arguments, *args, **kwargs)
        finally:
            async with self._state_lock:
                self._active_calls.discard(current)

    async def invalidate(self):
        current = asyncio.current_task()
        async with self._state_lock:
            self._invalidated = True
            active_calls = tuple(
                task for task in self._active_calls if task is not current
            )
            for task in active_calls:
                task.cancel()
            self._close_requested.set()

        if active_calls:
            await asyncio.gather(*active_calls, return_exceptions=True)
        if current is not self._owner:
            await self._owner


async def _run_mcp_session(params, ready, close_requested):
    stack = AsyncExitStack()
    await stack.__aenter__()
    with anyio.CancelScope() as cleanup_scope:
        try:
            deadline = asyncio.timeout(MCP_STARTUP_TIMEOUT_SECONDS)
            try:
                async with deadline:
                    r, w = await stack.enter_async_context(stdio_client(params))
                    session = ClientSession(r, w)
                    await stack.enter_async_context(session)
                    await session.initialize()
            except TimeoutError as exc:
                if not deadline.expired():
                    raise
                raise TimeoutError(
                    f"MCP startup timed out after {MCP_STARTUP_TIMEOUT_SECONDS:g} seconds"
                ) from exc
            owner = asyncio.current_task()
            if owner is None:
                raise RuntimeError("MCP session owner task is unavailable")
            ready.set_result(_ManagedClientSession(session, close_requested, owner))
            await close_requested.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise
        finally:
            cleanup_scope.shield = True
            await stack.aclose()


@asynccontextmanager
async def _session_for_workspace(workspace: Path, *, preload_rag: bool = False):
    env = dict(os.environ)
    env["CODEPILOT_WORKSPACE"] = str(workspace.resolve())
    env["CODEPILOT_PRELOAD_RAG"] = "1" if preload_rag else "0"
    params = StdioServerParameters(command=sys.executable, args=["-m", "codepilot.mcp_server"], env=env)
    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    close_requested = asyncio.Event()
    owner = asyncio.create_task(_run_mcp_session(params, ready, close_requested))
    session = None
    try:
        session = await ready
        yield session
    finally:
        close_requested.set()
        with anyio.CancelScope(shield=True):
            if session is not None:
                await session.invalidate()
            else:
                # Interrupt a pending handshake, but let failed startup finish
                # unwinding the SDK contexts in their owning task.
                if ready.cancelled():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)


@asynccontextmanager
async def tools(workspace: str | None = None, *, preload_rag: bool = False):
    async with _owned_task_workspace(workspace) as task_workspace:
        async with _session_for_workspace(task_workspace, preload_rag=preload_rag) as session:
            yield session


async def _invalidate_session(session) -> None:
    invalidate = getattr(session, "invalidate", None)
    if invalidate is not None:
        await invalidate()


async def call(session, name: str, **kwargs) -> str:
    timeout_value = os.environ.get(
        MCP_TOOL_TIMEOUT_ENV, str(DEFAULT_MCP_TOOL_TIMEOUT_SECONDS)
    )
    try:
        timeout = float(timeout_value)
    except ValueError as exc:
        raise ValueError(
            f"{MCP_TOOL_TIMEOUT_ENV} must be a positive finite number no greater "
            f"than {MAX_MCP_TOOL_TIMEOUT_SECONDS:g} seconds"
        ) from exc
    if (
        not math.isfinite(timeout)
        or timeout <= 0
        or timeout > MAX_MCP_TOOL_TIMEOUT_SECONDS
    ):
        raise ValueError(
            f"{MCP_TOOL_TIMEOUT_ENV} must be a positive finite number no greater "
            f"than {MAX_MCP_TOOL_TIMEOUT_SECONDS:g} seconds"
        )

    deadline = asyncio.timeout(timeout)
    try:
        async with deadline:
            result = await session.call_tool(name, kwargs)
    except TimeoutError as exc:
        if not deadline.expired():
            raise
        await _invalidate_session(session)
        raise TimeoutError(
            f"MCP tool {name} timed out after {timeout:g} seconds"
        ) from exc
    except asyncio.CancelledError:
        await _invalidate_session(session)
        raise
    if result.isError:
        raise RuntimeError(f"MCP tool {name} failed: " + "".join(c.text for c in result.content if hasattr(c, "text")))
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


def build_graph(llm, session):
    from langgraph.graph import END, StateGraph

    async def plan_node(state: AgentState):
        plan = _extract_json(llm.generate(PLANNER, state["task"], json_mode=True))
        for key in ("module", "test_module"):
            name = plan.get(key, "")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.py", name) or ".." in name:
                raise ValueError(f"Unsafe or invalid planned filename: {name!r}")
        if not plan["test_module"].startswith("test_"):
            raise ValueError("The planned test filename must start with 'test_'")
        if plan["module"] == plan["test_module"]:
            raise ValueError("Implementation and test filenames must differ")
        return {"plan": plan, "iteration": 0, "feedback": "", "log": [{"stage": "planner", "plan": plan}]}

    async def retrieve_node(state: AgentState):
        context = await call(session, "search_docs", query=state["task"])
        return {"context": context, "log": state.get("log", []) + [{"stage": "rag", "chars": len(context)}]}

    async def code_node(state: AgentState):
        plan, feedback = state["plan"], state.get("feedback", "")
        implementation_prompt = f"TASK: {state['task']}\nFILE: {plan['module']}\nRETRIEVED GUIDELINES:\n{state['context']}\nREVIEW FEEDBACK:\n{feedback}"
        implementation = _code(llm.generate(CODER, implementation_prompt))
        await call(session, "write_file", path=plan["module"], content=implementation)
        test_prompt = f"TASK: Write pytest tests for this implementation.\nFILE: {plan['test_module']}\nIMPLEMENTATION:\n{implementation}\nGUIDELINES:\n{state['context']}\nFEEDBACK:\n{feedback}"
        tests = _code(llm.generate(CODER, test_prompt))
        await call(session, "write_file", path=plan["test_module"], content=tests)
        return {"log": state.get("log", []) + [{"stage": "coder", "iteration": state.get("iteration", 0) + 1}]}

    async def test_node(state: AgentState):
        output = await call(session, "run_tests")
        return {"test_output": output, "log": state.get("log", []) + [{"stage": "tests", "output": output[-1200:]}]}

    async def review_node(state: AgentState):
        verdict = _extract_json(llm.generate(REVIEWER, state.get("test_output", ""), json_mode=True))
        approved = _review_approved(verdict, state.get("test_output", ""))
        return {"approved": approved, "feedback": str(verdict.get("feedback", "")), "iteration": state.get("iteration", 0) + 1,
                "log": state.get("log", []) + [{"stage": "reviewer", "approved": approved, "feedback": str(verdict.get("feedback", ""))}]}

    def route(state: AgentState):
        if state.get("approved") or state.get("iteration", 0) >= state.get("max_iters", 3):
            return END
        return "coder"

    graph = StateGraph(AgentState)
    graph.add_node("planner", plan_node); graph.add_node("retrieve", retrieve_node)
    graph.add_node("coder", code_node); graph.add_node("tester", test_node); graph.add_node("reviewer", review_node)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "retrieve"); graph.add_edge("retrieve", "coder")
    graph.add_edge("coder", "tester"); graph.add_edge("tester", "reviewer")
    graph.add_conditional_edges("reviewer", route, {END: END, "coder": "coder"})
    return graph.compile()


async def run_task(task: str, llm, workspace: str | None = None, max_iters: int = 3) -> dict:
    if not task.strip(): raise ValueError("Task cannot be empty")
    async with _owned_task_workspace(workspace) as task_workspace:
        async with _session_for_workspace(task_workspace, preload_rag=True) as session:
            app = build_graph(llm, session)
            result = await app.ainvoke({"task": task, "iteration": 0, "max_iters": max(1, min(max_iters, 5)), "log": []}, config={"recursion_limit": max(12, max_iters * 5)})
            files = await call(session, "list_files")
            return {"approved": result.get("approved", False), "files": files.splitlines(),
                    "test_output": result.get("test_output", ""), "log": result.get("log", []),
                    "workspace_id": task_workspace.name}


if __name__ == "__main__":
    from codepilot.llm import get_llm
    task = " ".join(sys.argv[1:]) or "Write a function is_palindrome(s) that ignores case and punctuation"
    result = asyncio.run(run_task(task, get_llm()))
    for item in result["log"]: print(json.dumps(item, ensure_ascii=False))
    print(result["test_output"])
    print(f"TASK ID: {result['workspace_id']} (temporary files removed)")
    print("APPROVED" if result["approved"] else "NOT APPROVED")

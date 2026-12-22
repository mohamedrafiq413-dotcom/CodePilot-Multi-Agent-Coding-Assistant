import asyncio, tempfile, textwrap, pytest
import codepilot.agents as agents
from codepilot.rag import DocIndex
from codepilot.llm import MockLLM
from codepilot.agents import run_task, tools, call

@pytest.mark.real_model
def test_rag_retrieves_relevant_chunk(tmp_path):
    # Build from the public corpus so a pre-existing local index cannot mask stale files.
    hits = DocIndex("docs", persist_dir=tmp_path).search("how to check palindrome")
    assert hits and hits[0]["source"] == "algorithms.md"
    assert "K7:4-7k" in hits[0]["text"]

def test_mcp_tools_and_sandbox():
    async def go():
        with tempfile.TemporaryDirectory() as d:
            async with tools(d) as s:
                assert "wrote" in await call(s, "write_file", path="a.py", content="x=1")
                assert "wrote" in await call(s, "write_file", path="b.py", content="x=2")
                assert (await call(s, "list_files")).splitlines() == ["a.py", "b.py"]
                r = await s.call_tool("write_file", {"path": "../evil.py", "content": "x"})
                assert r.isError
    asyncio.run(go())

@pytest.mark.docker
def test_end_to_end_pipeline_with_mock_llm(monkeypatch):
    server_script = textwrap.dedent(
        """
        import codepilot.mcp_server as server
        import os

        # Native Linux bind mounts preserve mkdtemp's 0700 permissions.
        # Only this synthetic fixture is readable by the container UID.
        # Its enclosing TemporaryDirectory remains private on the host.
        if os.name == "posix":
            os.chmod(os.environ["CODEPILOT_WORKSPACE"], 0o705)
            os.umask(0o022)

        class OfflineIndex:
            def search(self, query, k):
                assert query == "Write is_palindrome ignoring case and punctuation"
                assert k == 4
                return [{
                    "source": "offline-fixture.md",
                    "score": 0.9,
                    "text": "Controlled retrieval context for the offline pipeline test.",
                }]

        server._get_index = lambda: OfflineIndex()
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

    with tempfile.TemporaryDirectory() as d:
        res = asyncio.run(run_task("Write is_palindrome ignoring case and punctuation", MockLLM(), workspace=d))
        stages = {entry["stage"]: entry for entry in res["log"]}
        assert {"planner", "rag", "coder", "tests", "reviewer"} <= stages.keys()
        assert stages["rag"]["chars"] == len(
            "[offline-fixture.md | cosine_similarity=0.900]\n"
            "Controlled retrieval context for the offline pipeline test."
        )
        assert (
            res["approved"]
            and "solution.py" in res["files"]
            and "test_solution.py" in res["files"]
            and "passed" in res["test_output"]
        )

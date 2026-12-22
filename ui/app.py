"""Streamlit user interface for CodePilot."""
import os, sys, asyncio
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from codepilot.agents import run_task
from codepilot.llm import get_llm

st.set_page_config(page_title="CodePilot", page_icon="🧭", layout="wide")
st.title("🧭 CodePilot – Multi-Agent Coding Assistant")
st.caption("Planner → Semantic RAG → Coder → MCP tools → Docker-isolated tests → Reviewer")
if not os.getenv("GEMINI_API_KEY") or os.getenv("CODEPILOT_MOCK") == "1":
    st.info("Running in offline mock mode. Add GEMINI_API_KEY to .env for live Gemini calls.")
task = st.text_area("Describe your coding task", "Write a function is_palindrome(s) that ignores case and punctuation, with pytest tests.", height=120)
if st.button("Run coding task", type="primary", disabled=len(task.strip()) < 5):
    with st.spinner("Agents are working with the locally cached embedding model..."):
        try:
            result = asyncio.run(run_task(task, get_llm(), workspace=str(ROOT / "workspace")))
            st.success("Approved by reviewer" if result["approved"] else "Not approved – review required")
            st.caption(f"Completed task ID: {result['workspace_id']} (temporary files removed)")
            st.subheader("Test output"); st.code(result["test_output"])
            st.subheader("Generated files"); st.write(result["files"])
            with st.expander("Agent execution trace"):
                st.json(result["log"])
        except Exception as exc:
            st.error(str(exc))
st.caption("Safety: generated code tests run inside a Docker container with no network, limited memory/CPU and dropped Linux capabilities.")

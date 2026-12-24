"""Streamlit user interface for CodePilot."""
import os, sys, asyncio
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from codepilot.agents import run_task
from codepilot.llm import get_llm, selected_mode

st.set_page_config(page_title="CodePilot", page_icon="🧭", layout="wide")
st.title("🧭 CodePilot – Multi-Agent Coding Assistant")
st.caption("Planner → Semantic RAG → Coder → MCP tools → Docker-isolated tests → Reviewer")
from codepilot.ollama import MODEL

labels = {"mock": "MockLLM (offline)", "ollama": f"Ollama (local) - {MODEL}"}
if os.getenv("GEMINI_API_KEY") and os.getenv("CODEPILOT_MOCK") != "1":
    labels["gemini"] = "Gemini - " + os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
default = selected_mode()
if default not in labels:
    st.error("Selected Gemini mode requires GEMINI_API_KEY")
    st.stop()
mode = st.selectbox("Model", list(labels), index=list(labels).index(default), format_func=labels.get)
if mode == "ollama":
    st.caption("Local inference on 127.0.0.1 only. Each call requires 4 GiB available RAM.")
task = st.text_area("Describe your coding task", "Write a function is_palindrome(s) that ignores case and punctuation, with pytest tests.", height=120)
if st.button("Run coding task", type="primary", disabled=len(task.strip()) < 5):
    with st.spinner(f"{labels[mode]} is working..."):
        try:
            result = asyncio.run(run_task(task, get_llm(mode), workspace=str(ROOT / "workspace")))
            st.success("Approved by reviewer" if result["approved"] else "Not approved – review required")
            st.caption(f"Completed task ID: {result['workspace_id']} (temporary files removed)")
            st.subheader("Test output"); st.code(result["test_output"])
            st.subheader("Generated files"); st.write(result["files"])
            with st.expander("Agent execution trace"):
                st.json(result["log"])
        except Exception as exc:
            st.error(str(exc))
st.caption("Safety: generated code tests run inside a Docker container with no network, limited memory/CPU and dropped Linux capabilities.")

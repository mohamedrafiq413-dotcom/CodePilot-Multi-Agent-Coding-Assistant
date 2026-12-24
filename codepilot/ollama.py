"""Fixed local Ollama transport. No proxy, redirects, pulls or fallback."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path

import httpx

from codepilot.planner import PLANNER, PLAN_SCHEMA

MODEL = "phi3.5:3.8b"
URL = "http://127.0.0.1:11434/api/generate"


def available_mb():
    if os.name == "nt":
        # MEMORYSTATUSEX: two DWORDs followed by seven DWORDLONGs.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status[2] // (1024 ** 2)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("Available RAM cannot be measured")


def check_ram(minimum):
    if available_mb() < minimum:
        raise RuntimeError(f"Ollama stopped: less than {minimum} MiB RAM available")


async def post(client, payload):
    async with client.stream("POST", URL, json=payload) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > 65536:
                raise RuntimeError("Oversized Ollama response")
        return json.loads(data)


async def infer(payload):
    check_ram(4096)
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=120) as client:
        request = asyncio.create_task(post(client, payload))
        try:
            async with asyncio.timeout(120):
                while not request.done():
                    await asyncio.wait([request], timeout=0.5)
                    check_ram(1536)
                result = request.result()
        except BaseException:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            try:
                await asyncio.wait_for(post(client, {"model": MODEL, "keep_alive": 0}), 5)
            except Exception as exc:
                raise RuntimeError("Ollama request failed and unload was unconfirmed") from exc
            raise
    if not result.get("done") or result.get("done_reason") == "length" or not result.get("response"):
        raise RuntimeError("Incomplete Ollama response")
    return result["response"]


class OllamaLLM:
    model = MODEL

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        if len(system) + len(prompt) > 6000:
            raise ValueError("Local prompt exceeds 6000 characters. Shorten the task or context.")
        payload = {
            "model": MODEL, "system": system, "prompt": prompt,
            "stream": False, "keep_alive": 0,
            "options": {"num_ctx": 2048, "num_predict": 512, "temperature": 0},
        }
        if json_mode:
            payload["format"] = PLAN_SCHEMA if system == PLANNER else "json"
        # LangGraph calls this synchronous interface inside an active event loop.
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                return worker.submit(asyncio.run, infer(payload)).result()
            except TimeoutError as exc:
                raise RuntimeError("Ollama exceeded 120 seconds") from exc

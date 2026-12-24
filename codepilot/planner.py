"""Planner output contract shared by generation and validation."""
import json
import re

PLANNER = (
    'You are the PLANNER agent. Return only a JSON object like '
    '{"steps":["Implement function","Write pytest tests","Run tests"],'
    '"module":"solution.py","test_module":"test_solution.py"}. '
    'Use short nonempty strings for steps. No code, shell commands or secrets. '
    'Choose distinct simple Python filenames.'
)

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["steps", "module", "test_module"],
    "properties": {
        "steps": {"type": "array", "minItems": 1,
                  "items": {"type": "string", "minLength": 1}},
        "module": {"type": "string", "pattern": r"^[A-Za-z0-9_.-]+\.py$"},
        "test_module": {"type": "string", "pattern": r"^test_[A-Za-z0-9_.-]*\.py$"},
    },
}


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate planner field")
    return obj


def parse_plan(raw: str) -> dict:
    # Never extract embedded JSON or repair untrusted filenames.
    plan = json.loads(raw, object_pairs_hook=_unique_fields)
    if not isinstance(plan, dict) or set(plan) != set(PLAN_SCHEMA["required"]):
        raise ValueError("Expected exactly steps, module and test_module")
    steps = plan["steps"]
    if not isinstance(steps, list) or not steps or not all(
        isinstance(step, str) and step.strip() for step in steps
    ):
        raise ValueError("Plan steps must be a nonempty list of nonblank strings")
    for key in ("module", "test_module"):
        name = plan.get(key, "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.py", name) or ".." in name:
            raise ValueError(f"Unsafe or invalid planned filename: {name!r}")
    if not plan["test_module"].startswith("test_"):
        raise ValueError("The planned test filename must start with 'test_'")
    if plan["module"] == plan["test_module"]:
        raise ValueError("Implementation and test filenames must differ")
    return plan

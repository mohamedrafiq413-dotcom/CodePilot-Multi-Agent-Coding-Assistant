"""Project 2 step 1: build + validate an instruction-tuning dataset (JSONL, chat format) for a coding assistant."""
import json, random, re, sys
from pathlib import Path

def build_examples(docs_dir="docs") -> list[dict]:
    ex = []
    for p in Path(docs_dir).glob("*.md"):
        for sec in re.split(r"\n(?=# )", p.read_text()):
            lines = sec.strip().splitlines()
            if len(lines) < 2: continue
            topic = lines[0].lstrip("# ").strip(); body = " ".join(lines[1:]).strip()
            ex.append({"messages": [{"role": "system", "content": "You are CodePilot, a concise coding assistant."},
                                    {"role": "user", "content": f"Give me guidance on: {topic}"},
                                    {"role": "assistant", "content": body}]})
    return ex

def validate(ex: dict) -> list[str]:
    errs = []; m = ex.get("messages", [])
    if [x.get("role") for x in m] != ["system", "user", "assistant"]: errs.append("bad roles")
    if any(not str(x.get("content", "")).strip() for x in m): errs.append("empty content")
    return errs

def split(ex: list[dict], val_frac=0.1, seed=42):
    ex = ex[:]; random.Random(seed).shuffle(ex)
    k = max(1, int(len(ex) * val_frac)) if len(ex) > 1 else 0
    return ex[k:], ex[:k]

def main(out="finetune/data"):
    ex = [e for e in build_examples() if not validate(e)]
    extra = Path(out, "extra.jsonl")                      # add your own examples here
    if extra.exists(): ex += [e for e in map(json.loads, extra.read_text().splitlines()) if not validate(e)]
    tr, va = split(ex)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, d in (("train", tr), ("val", va)):
        Path(out, f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in d) + "\n")
    print(f"train={len(tr)} val={len(va)}")

if __name__ == "__main__": main()

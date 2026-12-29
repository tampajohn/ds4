"""Deterministic source-grouped sample. Parse supplied literals, never run dataset code."""

import ast
import json
import re

from tasks import ROOT, digest, question, sample

REPO = "Emulated-Inc/python-execution-prediction-training-pool"
REVISION = "59d21a590e9bc49dec19e6d106cf61290737bfb9"
TRAIN, VAL, TEST = 4096, 256, 256
STORE = ROOT / "pool1"


def fingerprint(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.name = "f"
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
    return digest(ast.dump(tree, include_attributes=False))


def select(*, candidates=False, max_chars=750):
    from huggingface_hub import hf_hub_download

    file = hf_hub_download(
        REPO,
        "pool.jsonl",
        repo_type="dataset",
        revision=REVISION,
        local_files_only=True,
    )
    used = set()
    for group in sample(800, by_source=True):
        for task in group:
            code = task["prompt"].split("\n\n", 1)[1].rsplit("\n\nCall:", 1)[0]
            used.add(fingerprint(code))
    seen = set()
    chosen = {"pyx": [], "mbpp": []}
    with open(file) as f:
        records = [r for r in map(json.loads, f) if r["source"] in chosen]
    for r in sorted(records, key=lambda r: digest("p1" + r["id"])):
        code = r["code"].strip()
        key = r["source"] + ":" + re.sub(r"_ipt\d+$", "", str(r["source_id"]))
        call = f"{r['entry_point']}({r['input']})"
        if (
            key in seen
            or len(code) + len(call) > max_chars
            or len(r["output"]) > 60
            or "<|" in code + call
        ):
            continue
        try:
            mark = fingerprint(code)
            ast.literal_eval(r["output"])
        except (SyntaxError, ValueError, TypeError):
            continue
        if mark in used:
            continue
        used.add(mark)
        seen.add(key)
        chosen[r["source"]].append(
            {
                "prompt": question(code, call),
                "answer": r["output"],
                "key": key,
                "code_hash": mark,
                "source": r["source"],
                "id": r["id"],
            }
        )
    if candidates:
        return chosen
    print("eligible", {s: len(v) for s, v in chosen.items()})
    rows = chosen["pyx"][: TRAIN + VAL + TEST // 2] + chosen["mbpp"][: TEST // 2]
    assert len(rows) == TRAIN + VAL + TEST and len({r["prompt"] for r in rows}) == len(
        rows
    )
    return rows


def read():
    return json.loads((STORE / "tasks.json").read_text())


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    rows = select()
    path = STORE / "tasks.json"
    if path.exists():
        assert read() == rows
    else:
        path.write_text(json.dumps(rows))

"""Pinned, deterministic samples for direct Python output prediction."""

import ast
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ["V"])
MODEL = "thinkingmachines/TML-d24-varloop-research"
REV = "bb6c158ff24e109820aeff6af9d5164f0f434398"
DATA = {
    "crux": (
        "cruxeval-org/cruxeval",
        "test.jsonl",
        "b96af0450242eb4da433032b90998f25588a5d0f",
    ),
    "lcb": (
        "livecodebench/execution-v2",
        "data/test-00000-of-00001.parquet",
        "ff6ea0e2a638001006ddcc41259eff23a4283fb2",
    ),
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def question(code, call):
    return f"Predict the exact result of the Python call below. Return only the Python literal, no Markdown or explanation.\n\n{code}\n\nCall: {call}"


def sample(limit=128, *, by_source=False):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    groups = []
    for source, (repo, file, rev) in DATA.items():
        path = hf_hub_download(
            repo, file, repo_type="dataset", revision=rev, local_files_only=True
        )
        rows = (
            pq.read_table(path).to_pylist()
            if source == "lcb"
            else [json.loads(s) for s in Path(path).read_text().splitlines()]
        )
        selected = {}
        for row in rows:
            code = row["code"].strip()
            call = row["input"] if source == "lcb" else f"f({row['input']})"
            key = source + ":" + str(row.get("question_id", digest(code)))
            try:
                ast.literal_eval(row["output"])
            except (SyntaxError, ValueError):
                continue
            if len(code) + len(call) > 1400 or len(row["output"]) > 60:
                continue
            prompt = question(code, call)
            selected.setdefault(
                key,
                {
                    "key": key,
                    "source": source,
                    "prompt": prompt,
                    "answer": row["output"],
                },
            )
        groups.append(
            sorted(selected.values(), key=lambda r: digest("varloop-1" + r["key"]))[
                :limit
            ]
        )
    if by_source:
        return groups
    return [x for pair in zip(*groups) for x in pair]


def grade(text, gold):
    try:
        x = ast.literal_eval(text.strip())
        y = ast.literal_eval(gold)
        return type(x) is type(y) and x == y
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return False


def model(dense_bits=6):
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from inkling2_mini.generate import Inkling2Mini

    mx.set_cache_limit(1 << 30)

    return Inkling2Mini(
        snapshot_download(MODEL, revision=REV, local_files_only=True),
        speculative=False,
        dense_bits=dense_bits,
        passes=3,
    )


def prompts(tasks):
    return [[{"role": "user", "content": r["prompt"]}] for r in tasks]


if __name__ == "__main__":
    print(len(sample(800)))

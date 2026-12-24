"""Only the current Qwen4 Q4_K-Routed-BF16 bundle layout is supported."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

import gguf

src = Path(sys.argv[1])
d = Path(sys.argv[2])
if src.stat().st_size != 66253568128:
    raise ValueError("wrong Q4 bundle")
with src.open("rb") as f:
    f.seek(65350746112)
    with (d / "vision.gguf").open("wb") as g:
        shutil.copyfileobj(f, g)
v = gguf.GGUFReader(str(d / "vision.gguf"))
meta = {
    t.name: [list(map(int, t.shape)), t.tensor_type.name, int(t.data_offset)]
    for t in v.tensors
}
assert len(meta) == 334
(d / "vision.json").write_text(json.dumps(meta))
main = {t.name: t for t in gguf.GGUFReader(str(src)).tensors}
assert main["per_layer_token_embd.weight"].data_offset == 24389828608
with src.open("rb") as f, (d / "ple.bf16").open("wb") as out:
    for proj, n in [("key", 8192), ("value", 2048)]:
        t = main["blk.1.ple_" + proj + ".weight"]
        assert t.tensor_type == gguf.GGMLQuantizationType.BF16 and list(t.shape) == [
            2048,
            n,
        ]
        f.seek(t.data_offset)
        b = f.read(n * 4096)
        w = (np.frombuffer(b, dtype="<u2").astype("uint32") << 16).view("f")
        assert len(b) == n * 4096 and np.isfinite(w).all() and abs(w).max() < 100
        out.write(b)

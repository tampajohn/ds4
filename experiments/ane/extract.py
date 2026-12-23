"""Extract the BF16 prefix used by the optional draft head without copying the model."""

import argparse
from pathlib import Path

import gguf

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
reader = gguf.GGUFReader(str(args.model))
t = next(t for t in reader.tensors if t.name == "output.weight")
if list(t.shape) != [2048, 248320] or t.tensor_type != gguf.GGMLQuantizationType.BF16:
    raise ValueError("Expected the DS4 Qwen4-35B BF16 head")
with args.model.open("rb") as f:
    f.seek(t.data_offset)
    chunk = f.read(98304 * 2048 * 2)
    assert len(chunk) == 98304 * 2048 * 2
    with args.output.open("xb") as out:
        out.write(chunk)

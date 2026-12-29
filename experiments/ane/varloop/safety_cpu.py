"""CPU control for Core AI models that cannot specialize to CPU."""

import sys

import numpy as np
import torch
from safety_train import ROOT, Safety
from specialist_train import Expert

torch.set_num_threads(2)
model = Safety([Expert() for _ in range(3)])
model.load_state_dict(
    torch.load(ROOT / "safety/model.pt", weights_only=True, map_location="cpu")
)
model.eval().half()
with torch.inference_mode():
    while data := sys.stdin.buffer.read(32 * 9216 * 4):
        x = torch.from_numpy(np.frombuffer(data, np.float32).copy()).view(32, 9216)
        sys.stdout.buffer.write(model(x.half()).float().numpy().tobytes())
        sys.stdout.buffer.flush()

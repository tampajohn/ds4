"""Re-export the existing safety weights with the same output payload."""

import torch
from safety_train import ROOT, Safety, export
from specialist_train import Expert
from torch import nn


class Padded(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Safety([Expert() for _ in range(3)])
        self.net.load_state_dict(
            torch.load(ROOT / "safety/model.pt", map_location="cpu", weights_only=True)
        )

    def forward(self, x):
        return torch.cat([self.net(x), x[:, 6144:]], dim=1)


if __name__ == "__main__":
    export(Padded().eval(), "latent/control.aimodel")

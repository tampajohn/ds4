import json

from evaluate import measure
from pair_train import data
from policy import Engine
from tasks import ROOT

if __name__ == "__main__":
    x, _, _ = data()
    engine = Engine("pair.aimodel")
    try:
        engine(x[:32])
        measured = measure(engine, x[:32])
        (ROOT / "pair_power.json").write_text(json.dumps(measured) + "\n")
    finally:
        engine.close()

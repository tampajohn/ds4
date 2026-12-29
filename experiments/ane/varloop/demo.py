"""Local, single-batch output prediction. Never execute the supplied programs."""

import json
import sys
from contextlib import redirect_stdout

from pair_policy import route
from policy import Engine
from serve import generate
from sweep import encode
from tasks import model, question


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "individual"
    latent = mode in ("latent", "latent-lift", "latent-midpoint", "latent-half")
    guard = mode == "adaptive-guard"
    queued = guard or mode == "adaptive-queued"
    if queued:
        mode = "adaptive"
    requests = [json.loads(s) for s in sys.stdin if s.strip()]
    if not 1 <= len(requests) <= 32:
        raise SystemExit("Supply 1–32 JSON lines with code and call")
    trained = mode in (
        "small",
        "scaled",
        "temporal",
        "specialist",
        "specialist6",
        "adaptive",
    )
    shared = trained or mode in ("coach", "observe", "sequence")
    if shared and len(requests) < 2:
        raise SystemExit("Mixed scheduling requires at least two requests")
    with redirect_stdout(sys.stderr):
        bot = model(4 if shared and mode not in ("specialist6", "adaptive") else 6)
    ids = encode(bot, [{"prompt": question(r["code"], r["call"])} for r in requests])
    if not all(64 < z.shape[1] <= 1024 for z in ids):
        raise SystemExit("Use a single chunk of 65–1024 encoded tokens per question")
    paired = mode in ("packed", "free")
    asset = "pair" if paired else "student"
    if shared:
        asset = "sequence" if mode == "sequence" else "coach"
    if trained:
        asset = f"pool1/{mode}"
    if mode in ("specialist", "specialist6", "adaptive"):
        asset = ("specialist6" if mode == "adaptive" else mode) + "/model"
    engine = (
        Engine("latent/latent.aimodel", width=3264)
        if latent
        else Engine(asset + ".aimodel")
    )
    try:
        if latent:
            from latent_live import run as predict

            outputs, stats = predict(
                bot,
                ids,
                engine,
                scale=float(mode == "latent-lift"),
                eighths={"latent-midpoint": 3, "latent-half": 4}.get(mode, 2),
            )
        elif shared:
            from concurrent.futures import ThreadPoolExecutor

            from mixed_trial import run

            budget = None
            if mode == "adaptive":
                from budget import Budget, baseline
                from budget_pressure import Probe

                probe = Probe()
                idle = float(sys.argv[2]) if len(sys.argv) > 2 else baseline(probe)
                budget = Budget(probe, idle, strict=queued, guard=guard)
            with ThreadPoolExecutor(max_workers=1) as pool:
                outputs, stats = run(
                    bot,
                    ids,
                    engine,
                    mode,
                    0,
                    pool,
                    answer_limit=64 if trained else None,
                    budget=budget,
                    queued=queued,
                    native_stop=mode in ("specialist", "specialist6", "adaptive"),
                )
        else:
            outputs, stats = generate(
                bot, engine, ids, mode, router=route if paired else None
            )
    finally:
        engine.close()
    for tokens, p in zip(outputs, stats["passes"], strict=True):
        end = bot.ids["<|end_message|>"]
        closed = end in tokens
        text = bot.tokenizer.decode(tokens[: tokens.index(end)]) if closed else None
        print(json.dumps({"passes": p, "answer": text, "closed": closed}))
    print(json.dumps(stats), file=sys.stderr)


if __name__ == "__main__":
    main()

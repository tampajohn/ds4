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
    requests = [json.loads(s) for s in sys.stdin if s.strip()]
    if not 1 <= len(requests) <= 32:
        raise SystemExit("Supply 1–32 JSON lines with code and call")
    with redirect_stdout(sys.stderr):
        bot = model()
    ids = encode(bot, [{"prompt": question(r["code"], r["call"])} for r in requests])
    if not all(64 < z.shape[1] <= 1024 for z in ids):
        raise SystemExit("Use a single chunk of 65–1024 encoded tokens per question")
    paired = mode in ("packed", "free")
    engine = Engine("pair.aimodel") if paired else Engine()
    try:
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

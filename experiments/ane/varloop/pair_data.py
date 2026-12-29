"""New tasks for the two-to-three pass decision."""

from tasks import ROOT, sample


def split():
    crux, lcb = sample(228, by_source=True)
    assert len(crux) == 228 and len(lcb) == 92
    extra = crux[100:]
    fresh = [x for pair in zip(crux[80:92], lcb[80:]) for x in pair] + crux[92:100]
    all_rows = crux + lcb
    assert len({r["key"] for r in all_rows}) == 320
    assert len({r["prompt"] for r in all_rows}) == 320
    return extra, fresh


if __name__ == "__main__":
    import numpy as np
    from sweep import collect, encode
    from tasks import model

    rows, fresh = split()
    bot = model()
    assert all(64 < z.shape[1] <= 1024 for z in encode(bot, rows + fresh))
    for j in range(0, len(rows), 16):
        for p in [2, 3] if j % 32 == 0 else [3, 2]:
            path = ROOT / f"extra{j}-{p}.npz"
            if path.exists():
                continue
            result = collect(bot, rows[j : j + 16], p)
            np.savez(ROOT / "pair-tmp.npz", **result)
            (ROOT / "pair-tmp.npz").replace(path)
            print(j, p, sum(result["correct"]), flush=True)

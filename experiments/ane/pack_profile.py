"""Map Metal timestamps to the packed Qwen4 graph, rejecting unexpected dispatches."""

import json
import sys
from collections import Counter
from pathlib import Path


def layout(w):
    # Narrow matmuls preserve the 128-token split-K order for each suffix.
    ops = []

    def add(name, kernel=None, count=1):
        ops.extend([(name, kernel or name)] * count)

    def dense(name):
        add(name, "dense_bf16_64")

    def narrow(name):
        for _ in range(w):
            add(name, "dense_mm")
            add(name, "dense_mm_reduce")

    def mix(last=False):
        add("hc_norm_f32" if last else "hc_norm_bf16")
        narrow("hc_down")
        add("hc_lo_act")
        dense("hc_up")
        add("hc_mix_rows")

    for i in range(40):
        if i == 1:
            dense("ple_key")
            dense("ple_value")
            add("ple_gate")
            add("ple_conv", count=w)
        mix()
        if i % 4 != 3:
            dense("gdn_qkv")
            dense("gdn_gate")
            narrow("gdn_alpha")
            narrow("gdn_beta")
            add("conv_stream", count=w)
            add("gdn_prep")
            add("gdn_scan_r4", count=w)
            add("gdn_out")
            dense("gdn_output")
        else:
            dense("attn_query")
            for name in ("attn_key", "attn_value", "index_query", "index_key"):
                narrow(name)
            for _ in range(w):
                for k in (
                    "attn_prep",
                    "idx_block_key",
                    "idx_score_mm",
                    "idx_select",
                    "idx_expand",
                    "attn_mm",
                ):
                    add(k)
            dense("attn_output")
        add("hc_combine")
        mix()
        narrow("router")
        for k in (
            "router_topk",
            "moe_build_lists",
            "rows_f32_to_f16",
            "moe_mm_mid_nax64",
            "moe_mm_mid_nax",
        ):
            add(k)
        narrow("shared_gate")
        narrow("shared_up")
        add("swiglu", "kernel_swiglu_flat_f32")
        add("moe_mm_down_nax64")
        add("moe_mm_down_nax")
        dense("shared_down")
        add("moe_reduce")
    mix(True)
    add("copy", "blit:tensor_copy", w)
    add("multi_gemv")
    return ops


def report(d, context):
    f = d / f"ops-{context}"

    def rows(tag):
        return [
            json.loads(s) for s in Path(f"{f}-{tag}.jsonl").read_text().splitlines()
        ]

    with f.with_suffix(".log").open("rb") as fp:
        for tr, base in zip(rows("trace"), rows("plain"), strict=True):
            for key in ("context", "pass", "width", "top"):
                assert tr[key] == base[key]
            fp.seek(tr["start"])
            lines = fp.read(tr["end"] - tr["start"]).decode().splitlines()
            events = [l.split() for l in lines if l.startswith("E ")]
            duration = Counter()
            names = layout(tr["width"])
            for (op, kernel), e in zip(names, events, strict=True):
                assert (
                    e[11]
                    .removesuffix("+kernel_dsv4_tp_keepalive")
                    .removeprefix("kernel_qwen4_")
                    == kernel
                ), (op, kernel, e)
                start, end = map(int, e[3:5])
                assert 0 < start <= end
                duration[op] += end - start
            yield {
                "context": context,
                "pass": tr["pass"],
                "width": tr["width"],
                "seconds": base["seconds"],
                "ngram_s": base["ngram"],
                "trace_s": tr["seconds"],
                "encoders": len(events),
                "ns": dict(duration),
            }


if __name__ == "__main__":
    print(
        json.dumps(
            [x for c in (8192, 32768) for x in report(Path(sys.argv[1]), c)], indent=2
        )
    )

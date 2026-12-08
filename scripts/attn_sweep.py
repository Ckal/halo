"""Attention backend sweep for the Halo competition row qwen3-4b-sft-1gpu.

Measures FA4 vs FA2 vs SDPA at the row's sequence lengths, on the row's own attention shape
(Qwen3-4B: 32 query heads, 8 KV heads, head_dim 128, bf16, causal), forward and forward+backward.

Why this script and not a local run: the local RTX 5090 is shared with another training job, and a
contended GPU measures contention rather than the kernel. This runs on HF Jobs rtx-pro-6000
(cc 12.0, the same SM120 architecture as the 5090, never contended, and a reportable tier).

Usage (on an HF Job, in the halo image):
    python /tmp/attn_sweep.py --seq 1024,2048,4096,8192,16384,32768 --iters 9
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

HQ, HKV, D = 32, 8, 128  # Qwen3-4B-Instruct-2507: 32 q heads, 8 kv heads, head_dim 128


def make_qkv(seq: int, dtype: torch.dtype):
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    # FA2 and FA4 take (B, S, H, D); SDPA takes (B, H, S, D). Keep the (B, S, H, D)
    # layout here and transpose inside sdpa_fn, so all three backends see the same
    # attention problem. The first version of this script passed (B, H, S, D) to
    # FA2/FA4, which silently computed an attention over 32 positions with seq
    # heads -- hence an impossible 0.0008 s at seq 32768 and a total mismatch
    # against the fp32 reference.
    q = torch.randn(1, seq, HQ, D, device="cuda", dtype=dtype, generator=g).requires_grad_(True)
    k = torch.randn(1, seq, HKV, D, device="cuda", dtype=dtype, generator=g).requires_grad_(True)
    v = torch.randn(1, seq, HKV, D, device="cuda", dtype=dtype, generator=g).requires_grad_(True)
    return q, k, v


def bench(fn, q, k, v, backward: bool, iters: int) -> dict:
    """Median of ``iters`` timed calls after warmup, on an exclusive GPU."""
    def call():
        for t in (q, k, v):
            t.grad = None
        out = fn()
        if isinstance(out, (tuple, list)):
            out = out[0]
        if backward:
            out.sum().backward()
        return out

    for _ in range(3):
        call()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        call()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return {
        "median": round(statistics.median(ts), 6),
        "min": round(ts[0], 6),
        "max": round(ts[-1], 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--iters", type=int, default=9)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="/tmp/attn_sweep.json")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name(0)}  cc={major}.{minor}  torch={torch.__version__}", flush=True)

    from flash_attn import flash_attn_func as fa2
    from flash_attn.cute.interface import flash_attn_func as fa4

    def sdpa_fn(q, k, v):
        # q/k/v are (B, S, H, D) here; SDPA wants (B, H, S, D).
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        ).transpose(1, 2)

    backends = {
        "fa4": lambda q, k, v: fa4(q, k, v, causal=True),
        "fa2": lambda q, k, v: fa2(q, k, v, causal=True),
        "sdpa": sdpa_fn,
    }

    results = []
    for seq in (int(s) for s in args.seq.split(",")):
        q, k, v = make_qkv(seq, dtype)
        row = {"seq": seq}
        for name, fn in backends.items():
            for backward in (False, True):
                key = f"{name}_{'fwd_bwd' if backward else 'fwd'}"
                try:
                    row[key] = bench(lambda: fn(q, k, v), q, k, v, backward, args.iters)
                    print(f"seq {seq:>6} {key:<12} {row[key]['median']:.6f}s", flush=True)
                except Exception as e:  # a backend may refuse a shape; record and continue
                    row[key] = {"error": f"{type(e).__name__}: {e}"}
                    print(f"seq {seq:>6} {key:<12} ERROR {type(e).__name__}: {e}", flush=True)
        # Numerics: FA4 vs an fp32 SDPA reference, the row's loss checks care about drift.
        try:
            with torch.autocast("cuda", dtype=torch.float32):
                ref = sdpa_fn(q.float(), k.float(), v.float())
            for name, fn in backends.items():
                out = fn(q, k, v)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                diff = (out.float() - ref).abs().max().item()
                row[f"{name}_max_abs_err_vs_fp32_sdpa"] = diff
                print(f"seq {seq:>6} {name} max|err| vs fp32 sdpa = {diff:.3e}", flush=True)
        except Exception as e:
            print(f"seq {seq:>6} numerics ERROR {type(e).__name__}: {e}", flush=True)
        results.append(row)
        del q, k, v
        torch.cuda.empty_cache()

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Where do the seconds actually go in one Halo training step?

The ZeroFLOPs project asks the same question of its own training loop
(``tg_stepprof.py``: "Where do the seconds actually go in one training step?")
instead of guessing at the lever.  This is that question asked of a Halo step:
a real forward, a real backward and a real optimizer step of a real model,
timed and broken down by operator.

What it prints:

* the steady-state step time and the tokens/s it implies,
* the split of that step into forward, backward and optimizer time,
* the top operators by self CUDA time and by total CUDA time,
* the peak memory.

It builds a synthetic batch of random token ids and labels: the *shape* of a
step decides its cost, not the content of the tokens, so a step here has the
same op mix and the same memory traffic as a step over real text.  A real
dataloader is not needed and cannot be the thing being measured.

Usage (on a GPU host, from the tree root)::

    python scripts/step_breakdown.py --seq 4096 --batch 1 --steps 8 --out step_breakdown.json

The defaults match the ``qwen3-4b-sft-1gpu`` reference row: Qwen3-4B-Instruct
at revision cdbee75f..., Liger on, no gradient checkpointing, AdamW fused.
``--attn`` defaults to flash_attention_2 because the RTX 6000 PRO's compute
capability 12.x cannot run FA4's SM100 kernels -- the reference row's own
notes say to pin FA2 there.
"""

import argparse
import json
import os
import statistics
import time

import torch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--revision", default="cdbee75f17c01a7cc42f958dc650907174af0554")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8, help="timed steps (warm-up excluded)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--no-liger", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--out", default="step_breakdown.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)

    if not args.no_liger:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3

        apply_liger_kernel_to_qwen3()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    vocab = len(tok)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn,
    )
    model.cuda()
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)

    b, s = args.batch, args.seq
    ids = torch.randint(0, vocab, (b, s), device="cuda")
    labels = ids.clone()
    labels[:, :-1] = ids[:, 1:].clone()
    labels[:, -1] = -100

    def step() -> tuple[float, float, float, float]:
        t0 = time.perf_counter()
        out = model(input_ids=ids, labels=labels)
        loss = out.loss
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t2, float(loss)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # --- timed steps -------------------------------------------------------
    fwds, bwds, opts, totals = [], [], [], []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f, bwd, o, loss = step()
        torch.cuda.synchronize()
        total = time.perf_counter() - t0
        fwds.append(f)
        bwds.append(bwd)
        opts.append(o)
        totals.append(total)
        print(
            f"step {total * 1000:8.1f} ms  fwd {f * 1000:7.1f}  bwd {bwd * 1000:7.1f}  "
            f"opt {o * 1000:7.1f}  loss {loss:.4f}",
            flush=True,
        )

    med = statistics.median
    step_s = med(totals)
    tokens = b * s
    result = {
        "model": args.model,
        "attn_implementation": args.attn,
        "liger": not args.no_liger,
        "grad_checkpointing": args.grad_checkpointing,
        "batch": b,
        "seq": s,
        "gpu": torch.cuda.get_device_name(0),
        "capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "step_ms": step_s * 1000,
        "tokens_per_s": tokens / step_s,
        "fwd_ms": med(fwds) * 1000,
        "bwd_ms": med(bwds) * 1000,
        "opt_ms": med(opts) * 1000,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
    }

    # --- operator breakdown ------------------------------------------------
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        step()
        torch.cuda.synchronize()

    def table(key: str, limit: int = 25) -> list[dict]:
        rows = []
        for e in prof.key_averages():
            cuda_us = getattr(e, "self_device_time_total", 0) or 0
            tot_us = getattr(e, "device_time_total", 0) or 0
            if tot_us <= 0 and cuda_us <= 0:
                continue
            rows.append(
                {
                    "op": e.key,
                    "count": e.count,
                    "self_cuda_ms": cuda_us / 1000.0,
                    "total_cuda_ms": tot_us / 1000.0,
                    "self_cpu_ms": e.self_cpu_time_total / 1000.0,
                }
            )
        rows.sort(key=lambda r: r[key], reverse=True)
        return rows[:limit]

    result["top_by_self_cuda"] = table("self_cuda_ms")
    result["top_by_total_cuda"] = table("total_cuda_ms")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("\n=== step ===")
    print(f"  gpu          {result['gpu']} (cc {result['capability']})")
    print(f"  shape        batch {b} x seq {s}")
    print(f"  step         {result['step_ms']:.1f} ms")
    print(f"  tokens/s     {result['tokens_per_s']:.1f}")
    print(
        f"  split        fwd {result['fwd_ms']:.1f} ms | bwd {result['bwd_ms']:.1f} ms | "
        f"opt {result['opt_ms']:.1f} ms"
    )
    print(f"  peak memory  {result['peak_memory_gib']:.1f} GiB")
    print("\n=== top ops by self CUDA time ===")
    for r in result["top_by_self_cuda"][:20]:
        print(f"  {r['self_cuda_ms']:9.2f} ms  x{r['count']:<5} {r['op'][:80]}")
    print(f"\nwrote {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()

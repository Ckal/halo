"""Local (RTX 5090) probe of the levers the Halo competition's qwen3-4b-sft-1gpu row exercises.

Reads the row's own config and recipe, so it measures what the row measures, on hardware that is not
reportable. Development signal only: the submission's numbers come from HF Jobs rtx-pro-6000.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROW_CONFIG = "scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml"
RECIPE = "examples/sft/qwen3/qwen3-4b-ultrachat.yaml"


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def run_launch(
    *,
    seq: int,
    batch: int,
    out_dir: Path,
    attn: str | None,
    flce: bool,
    extra_env: dict[str, str],
    steps: int,
) -> dict:
    """One training launch at (seq, batch); returns wall seconds and peak GiB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(extra_env)
    if attn:
        env["HALO_ATTN_IMPL"] = attn
    if flce:
        env["HALO_LIGER_FUSED_LINEAR_CE"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["HALO_DATA_ROOT"] = env.get("HALO_DATA_ROOT", "C:/halo-data")

    cmd = [
        "python",
        "scripts/training/sft.py",
        ROW_CONFIG,
        f"model_name_or_path=Qwen/Qwen3-4B-Instruct-2507",
        f"max_length={seq}",
        f"per_device_train_batch_size={batch}",
        f"max_steps={steps}",
        f"output_dir={out_dir}",
        "report_to=none",
        "save_strategy=no",
        "eval_strategy=no",
    ]
    started = time.monotonic()
    proc = sh(cmd, cwd=REPO, env=env)
    elapsed = time.monotonic() - started
    log = out_dir / "stdout.log"
    log.write_text(proc.stdout + "\n=== STDERR ===\n" + proc.stderr, encoding="utf-8", errors="replace")
    peak = None
    for line in (proc.stdout + proc.stderr).splitlines():
        if "peak_allocated" in line or "peak_reserved" in line:
            for tok in line.replace(",", " ").split():
                try:
                    if float(tok) > 1.0:
                        peak = float(tok)
                except ValueError:
                    continue
    return {
        "seq": seq,
        "batch": batch,
        "steps": steps,
        "attn": attn or "auto",
        "flce": flce,
        "seconds": round(elapsed, 3),
        "peak_gib": peak,
        "rc": proc.returncode,
        "log": str(log),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--attn", action="append", default=[], help="repeatable: attention impl to pin")
    ap.add_argument("--flce", action="store_true", help="enable fused linear cross entropy")
    ap.add_argument("--out", default="bench-out")
    args = ap.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    variants: list[tuple[str, str | None, bool]] = []
    for a in args.attn:
        variants.append((a, a, False))
    if not variants:
        variants.append(("auto", None, False))
    if args.flce:
        variants.append(("auto+flce", None, True))

    results = []
    for name, attn, flce in variants:
        times = []
        for r in range(args.repeats):
            out = root / f"{name.replace('/', '_')}_{args.seq}x{args.batch}_r{r}"
            rec = run_launch(
                seq=args.seq,
                batch=args.batch,
                out_dir=out,
                attn=attn,
                flce=flce,
                extra_env={},
                steps=args.steps,
            )
            print(json.dumps(rec), flush=True)
            results.append(rec)
            if rec["rc"] == 0:
                times.append(rec["seconds"])
        if times:
            print(f"[summary] {name}: median {statistics.median(times):.2f}s over {len(times)} ok runs", flush=True)

    (root / f"results_{args.seq}x{args.batch}.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

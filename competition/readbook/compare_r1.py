#!/usr/bin/env python
"""Compare base vs r1 eval metrics and print the table the submission needs.

Usage: python compare_r1.py [results/r1.full.metrics.json]
Baseline is results/base.full.metrics.json (same splits, same seed, same budget).

The named metrics live in the "summary" block of each metrics file, each entry
shaped {"mean": float, "sd": float}: reading, abstain, edit_follow, edit_memory,
missing_seen, missing_memory, real_follow, real_prior, real_control, strict_all,
no_box, general, general_capitals, general_arith, READBOOK.
The per_kind block holds the raw kinds (e.g. "fresh/hop1"), not these names.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "results" / "base.full.metrics.json"
R1 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "r1.full.metrics.json"


def model_identity(m):
    """Normalise a model string to the WEIGHTS it names.

    eval_worlds.py stores `model=args.model` verbatim, so the same checkpoint
    appears under two strings depending on how it was loaded:
      'Qwen/Qwen3-4B-Instruct-2507'
      'C:/.../models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<sha>'
    Comparing the raw strings would call two spellings of the same weights
    different models - or, worse, call the base model "different" from itself.
    """
    if not m:
        return ""
    s = str(m).replace("\\", "/")
    if "/models--" in s:
        tail = s.split("/models--", 1)[1]
        repo = tail.split("/snapshots/", 1)[0]
        org, _, name = repo.partition("--")
        if org and name:
            return f"{org}/{name}"
    return s

# READBOOK is the mean of these six (eval_worlds.py --help):
#   reading, abstain, edit_follow, missing_seen, real_follow, real_control
UP = ["reading", "abstain", "edit_follow", "missing_seen", "real_follow", "real_control"]
# Guards: must not regress (lower is better for the first three).
GUARD = ["edit_memory", "missing_memory", "real_prior", "general"]
# Everything the summary holds.
ALL = UP + GUARD + ["strict_all", "no_box", "general_capitals", "general_arith", "READBOOK"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def val(d, key):
    s = d.get("summary") or {}
    if key in s:
        return s[key]["mean"]
    return None


def main():
    base, r1 = load(BASE), load(R1)

    # Guard: a comparison of the base model against ITSELF reads as "no change"
    # and every delta is exactly 0.0 - which is what a missing/misnamed value
    # file looks like. Refuse rather than emit a table that says "0.0 everywhere".
    if model_identity(base.get("model")) == model_identity(r1.get("model")):
        raise SystemExit(
            f"REFUSING TO COMPARE: base and value are the same model "
            f"({base.get('model')!r}). The value file must be the trained "
            f"checkpoint - check the path you passed (default: {R1.name}).")

    print("=" * 74)
    print(f"{'metric':<24}{'base':>12}{'r1':>12}{'delta':>12}")
    print("-" * 74)

    rows = []
    for label in ALL:
        b, v = val(base, label), val(r1, label)
        if b is None or v is None:
            missing = "base" if b is None else "r1"
            print(f"{label:<24}{'MISSING':>12}   (absent in {missing} summary)")
            continue
        if label in UP:
            rows.append({"label": label, "baseline": b, "value": v, "delta": v - b})
        print(f"{label:<24}{b:>11.2f}%{v:>11.2f}%{v - b:>+11.2f}")

    print("=" * 74)

    out = {
        "metric": "READBOOK (mean of the six up-numbers, %)",
        "baseline": val(base, "READBOOK"),
        "value": val(r1, "READBOOK"),
        "per_metric": rows,
        "seeds": r1.get("seeds"),
        "max_tokens": r1.get("max_tokens"),
        "temperature": r1.get("temperature"),
        "backend": r1.get("backend"),
        "baseline_model": base.get("model"),
        "value_model": r1.get("model"),
    }
    (HERE / "results" / "compare_r1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote results/compare_r1.json")


if __name__ == "__main__":
    main()

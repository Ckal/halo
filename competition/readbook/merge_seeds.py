#!/usr/bin/env python
"""Merge the per-seed metrics files the eval chain writes into ONE multi-seed
metrics file with the same schema eval_worlds.py produces for a multi-seed run.

The chain runs one seed per invocation (so a crash costs only that seed) and
writes results/r1.s0.metrics.json, results/r1.s1.metrics.json, ... Each file has
seeds=[0] and a summary over that single seed. compare_r1.py and the submission
need the merged form: a summary averaged over the seeds, with the per-seed sd.

Usage:
    python merge_seeds.py results/r1.s0.metrics.json results/r1.s1.metrics.json ... \
        --out results/r1.full.metrics.json

The merge is only valid if every input used the same model, data, backend,
temperature and max_tokens. It refuses to merge otherwise - mixing a base-model
run into a trained-model average is exactly how a table ends up comparing a
model against itself.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

# Same metric set eval_worlds.py emits. "mean" over seeds, "sd" across them.
UPPER_ONLY = ("mean", "sd")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def model_identity(m):
    """Normalise a model string to the WEIGHTS it names.

    eval_worlds.py stores `model=args.model` verbatim, so the same checkpoint
    appears under two strings depending on how it was loaded:
      'Qwen/Qwen3-4B-Instruct-2507'
      'C:/.../models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<sha>'
    Both name the same weights, so a raw string compare would refuse a valid
    merge. Map a hub snapshot path back to its hub id, and treat a local
    directory as itself.
    """
    if not m:
        return ""
    s = str(m).replace("\\", "/")
    # hub cache dir: .../models--<org>--<name>/snapshots/<sha>  ->  "<org>/<name>"
    if "/models--" in s:
        tail = s.split("/models--", 1)[1]
        repo = tail.split("/snapshots/", 1)[0]
        org, _, name = repo.partition("--")
        if org and name:
            return f"{org}/{name}"
    return s


def check_compatible(docs):
    """Every input must describe the same measurement."""
    first = docs[0]
    fields = ("data", "backend", "temperature", "max_tokens")
    for d in docs[1:]:
        for f in fields:
            if d.get(f) != first.get(f):
                raise SystemExit(
                    f"REFUSING TO MERGE: {f} differs ({first.get(f)!r} vs {d.get(f)!r}). "
                    "A merged file must describe one model measured the same way.")
    # model: compare the normalised identity, not the raw string
    m0 = model_identity(first.get("model"))
    for d in docs[1:]:
        if model_identity(d.get("model")) != m0:
            raise SystemExit(
                f"REFUSING TO MERGE: model differs ({first.get('model')!r} vs "
                f"{d.get('model')!r}). A merged file must describe one model.")
    # per_kind keys must match too, or the average mixes different row sets
    k0 = set(first.get("per_kind") or {})
    for d in docs[1:]:
        if set(d.get("per_kind") or {}) != k0:
            raise SystemExit(
                "REFUSING TO MERGE: the inputs cover different kinds - "
                f"{sorted(k0 ^ set(d.get('per_kind') or {}))}")
    return first


def merge(docs):
    first = docs[0]
    seeds = []
    for d in docs:
        seeds += list(d.get("seeds") or [])

    summary = {}
    for key in (first.get("summary") or {}):
        vals = []
        for d in docs:
            entry = (d.get("summary") or {}).get(key)
            if entry is None:
                raise SystemExit(f"REFUSING TO MERGE: {key} missing from one input")
            vals.append(entry["mean"] if isinstance(entry, dict) else entry)
        summary[key] = {"mean": statistics.mean(vals),
                        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}

    # per_kind: average every numeric field over the seeds
    kinds = {}
    k0 = list((first.get("per_kind") or {}).keys())
    for key in k0:
        fields = (first["per_kind"][key] or {}).keys()
        kinds[key] = {}
        for f in fields:
            vals = [d["per_kind"][key][f] for d in docs if key in (d.get("per_kind") or {})]
            kinds[key][f] = statistics.mean(vals)

    # errors: {split: {error_type: pct}}
    errors = {}
    for d in docs:
        for split, es in (d.get("errors") or {}).items():
            tgt = errors.setdefault(split, {})
            for name, val in es.items():
                tgt.setdefault(name, []).append(val)
    errors = {s: {k: statistics.mean(v) for k, v in es.items()} for s, es in errors.items()}

    out = dict(model=first.get("model"), data=first.get("data"), backend=first.get("backend"),
               seeds=seeds, temperature=first.get("temperature"),
               max_tokens=first.get("max_tokens"), summary=summary,
               per_seed=[s for d in docs for s in (d.get("per_seed") or [])],
               per_kind=kinds, errors=errors)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="per-seed metrics json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="",
                    help="a metrics file to compare the kind set against. The merge "
                         "is refused if the merged file does not cover the SAME kinds "
                         "- a partial smoke file merged into a full result is a "
                         "silent measurement change.")
    args = ap.parse_args()

    docs = [load(p) for p in args.inputs]
    first = check_compatible(docs)
    out = merge(docs)

    if args.baseline:
        base = load(args.baseline)
        mk, bk = set(out.get("per_kind") or {}), set(base.get("per_kind") or {})
        if mk != bk:
            raise SystemExit(
                f"REFUSING TO MERGE: the merged file covers {len(mk)} kinds, the "
                f"baseline {len(bk)}. missing={sorted(bk - mk)} extra={sorted(mk - bk)}")
        if model_identity(out.get("model")) == model_identity(base.get("model")):
            raise SystemExit(
                f"REFUSING TO MERGE: the merged file carries the baseline's model "
                f"({out.get('model')!r}) - it must be a different checkpoint")

    # Write to a temp name and rename on success. A refused or crashed run must
    # never leave a plausible-looking artifact under the real name - a stale
    # metrics file reads exactly like a successful one.
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(outp.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, outp)

    print(f"merged {len(docs)} file(s), seeds {out['seeds']} -> {args.out}")
    rb = out["summary"].get("READBOOK")
    if rb:
        print(f"  READBOOK {rb['mean']:.2f} +- {rb['sd']:.2f}")
    for k in ("reading", "abstain", "edit_follow", "missing_seen", "real_follow",
              "real_control", "edit_memory", "missing_memory", "real_prior", "general"):
        if k in out["summary"]:
            v = out["summary"][k]
            print(f"  {k:<16}{v['mean']:6.2f}  +- {v['sd']:4.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Write results/compare.md from measured metrics files - the local equivalent of
modal_eval.py's table.

modal_eval.py produces results/compare.md, but it runs on Modal, and every Modal
GPU tier fails on this account ("Please add a payment method to use L4 GPU
functions."). The evaluation was therefore done locally with
`eval_worlds.py --backend hf`, so this script builds the SAME table from the
local metrics files.

Usage:
    python compare_md.py results/base.full.metrics.json results/r1.full.metrics.json

It refuses to write a table where both sides are the same model: that reads as
"no change" and is indistinguishable from a missing value file.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

HEADLINE = ["READBOOK", "reading", "abstain", "edit_follow", "missing_seen",
            "real_follow", "real_control", "edit_memory", "missing_memory",
            "real_prior", "general", "strict_all", "no_box",
            "general_capitals", "general_arith"]
LOWER_BETTER = {"edit_memory", "missing_memory", "real_prior", "no_box"}


def model_identity(m):
    """Normalise a model string to the WEIGHTS it names.

    eval_worlds.py stores `model=args.model` verbatim, so the same checkpoint
    appears under two strings: the hub id and the hub snapshot path.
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


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def val(d, key):
    s = d.get("summary") or {}
    return s.get(key)


def table(docs):
    names = [str(d.get("model", "?")).split("/")[-1] for d in docs]
    lines = ["| metric | " + " | ".join(names) + " |",
             "|---" + "---|" * len(names)]
    for k in HEADLINE:
        cells = []
        for d in docs:
            v = val(d, k)
            if v is None:
                cells.append("MISSING")
            else:
                cells.append(f"{v['mean']:.1f} ± {v['sd']:.1f}")
        lines.append(f"| {k}{' (lower is better)' if k in LOWER_BETTER else ''} | "
                     + " | ".join(cells) + " |")
    lines += ["", "Per split and kind (accuracy %, mean over seeds):", "",
              "| split/kind | " + " | ".join(names) + " |",
              "|---" + "---|" * len(names)]
    keys = sorted((docs[0].get("per_kind") or {}).keys())
    for key in keys:
        cells = []
        for d in docs:
            pk = (d.get("per_kind") or {}).get(key)
            cells.append(f"{pk['acc']:.1f}" if pk else "MISSING")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: compare_md.py <base.metrics.json> [<value.metrics.json>]")
    paths = sys.argv[1:]
    docs = [load(p) for p in paths]

    ids = [model_identity(d.get("model")) for d in docs]
    if len(set(ids)) != len(ids):
        raise SystemExit(
            f"REFUSING TO WRITE: two files describe the same model ({ids}). "
            "A table of zeros looks like 'no change' and is indistinguishable "
            "from a missing value file.")

    # every side must cover the same rows, or the table mixes row sets
    kindsets = [set(d.get("per_kind") or {}) for d in docs]
    if len(set(map(frozenset, kindsets))) != 1:
        raise SystemExit(
            "REFUSING TO WRITE: the files cover different kinds: "
            + " vs ".join(str(sorted(k)) for k in kindsets))

    out = HERE / "results" / "compare.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = ", ".join(str(s) for d in docs for s in (d.get("seeds") or []))
    header = (f"# ReadBook results\n\nseeds {seeds}, "
              f"temperature {docs[0].get('temperature')}, "
              f"data {docs[0].get('data')}, "
              f"backend {docs[0].get('backend')}, "
              f"max_tokens {docs[0].get('max_tokens')}\n")
    out.write_text(header + "\n" + table(docs) + "\n", encoding="utf-8")
    print(f"written: {out}")
    print()
    print(table(docs))


if __name__ == "__main__":
    main()

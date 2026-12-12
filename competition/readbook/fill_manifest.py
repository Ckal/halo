#!/usr/bin/env python
"""Fill competition/submission.yaml from measured metrics files.

Usage:
    python fill_manifest.py --base results/base.s012.metrics.json \
                            --value results/r1.s012.metrics.json \
                            --out competition/submission.yaml

It rewrites the tracked keys of the manifest in place, keeping the template's
comments and key order, and leaves every key it was not told about untouched.

Rules it enforces (from AGENTS.md):
  - numbers stay unquoted numbers, lists stay lists, `extra` values stay quoted strings
  - `run.hardware` is one of H100 | H200 | B200 | B300 | RTX 6000 PRO
  - `result.baseline` is the base model's number, `result.value` the trained one
  - `result.repeats` is the number of seeds measured on both sides
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # competition/readbook/ -> competition/ -> repo root
HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}

UP = ["reading", "abstain", "edit_follow", "missing_seen", "real_follow", "real_control"]
POINTS = [
    ("reading (fresh worlds, 1-4 hops)", "reading"),
    ("abstain (missing link -> unknown)", "abstain"),
    ("edit_follow (changed fact, notes win)", "edit_follow"),
    ("edit_memory (old answer, lower is better)", "edit_memory"),
    ("missing_seen (deleted fact -> unknown)", "missing_seen"),
    ("missing_memory (old answer, lower is better)", "missing_memory"),
    ("real_follow (notes change a real capital)", "real_follow"),
    ("real_prior (real answer, lower is better)", "real_prior"),
    ("real_control (true capital, no notes)", "real_control"),
    ("general: capitals without notes (must not drop)", "general"),
    ("general: arithmetic without notes (must not drop)", "general_arith"),
]


def load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    s = d["summary"]
    return {k: s[k]["mean"] for k in s}, d


def num(x):
    """A number the YAML parser reads back as a number."""
    return f"{x:.4f}".rstrip("0").rstrip(".")


def set_key(text, key, value):
    """Replace `key: <old>` at the top level of the YAML block, keeping the comment after it."""
    pat = re.compile(rf"^({re.escape(key)}:\s*)(.*)$", re.M)

    def repl(m):
        rest = m.group(2)
        comment = ""
        cm = re.search(r"(\s+#.*)$", rest)
        if cm:
            comment = cm.group(1)
        return f"{m.group(1)}{value}{comment}"

    new, n = pat.subn(repl, text, count=1)
    if n != 1:
        raise SystemExit(f"key not found: {key}")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--out", default=str(REPO / "competition" / "submission.yaml"))
    ap.add_argument("--hardware", default="H200")
    ap.add_argument("--minutes", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="only validate the given files")
    args = ap.parse_args()

    base, bd = load(args.base)
    val, vd = load(args.value)

    seeds_b = bd.get("seeds") or []
    seeds_v = vd.get("seeds") or []
    if sorted(seeds_b) != sorted(seeds_v):
        raise SystemExit(f"seed mismatch: base {seeds_b} vs value {seeds_v}")
    if args.hardware not in HARDWARE:
        raise SystemExit(f"run.hardware must be one of {sorted(HARDWARE)}, got {args.hardware!r}")

    print(f"base  READBOOK {base['READBOOK']:.2f}  seeds {seeds_b}")
    print(f"value READBOOK {val['READBOOK']:.2f}  seeds {seeds_v}")
    for label, key in POINTS:
        print(f"  {label:52} {base[key]:6.2f} -> {val[key]:6.2f}  ({val[key]-base[key]:+.2f})")
    print(f"  {'READBOOK':52} {base['READBOOK']:6.2f} -> {val['READBOOK']:6.2f} "
          f"({val['READBOOK']-base['READBOOK']:+.2f})")
    if args.check:
        return

    text = Path(args.out).read_text(encoding="utf-8")
    text = set_key(text, "track", '"ft-hf"')
    text = set_key(text, "title",
                   '"ReadBook: GRPO teaches Qwen3-4B to answer from its notes, follow edits and abstain, not recall"')
    text = set_key(text, "result.metric", '"READBOOK"')
    text = set_key(text, "result.unit", '"percent"')
    text = set_key(text, "result.baseline", num(base["READBOOK"]))
    text = set_key(text, "result.value", num(val["READBOOK"]))
    text = set_key(text, "result.repeats", str(len(seeds_b)))
    text = set_key(text, "result.seed", str(seeds_b[0]))
    text = set_key(text, "result.conditions",
                   f'"temperature {vd.get("temperature")}, top_p 0.95, max_tokens {vd.get("max_tokens")}, '
                   f'{bd.get("backend")} backend, 1,436 eval rows, seeds {",".join(map(str, seeds_b))}"')
    text = set_key(text, "run.hardware", f'"{args.hardware}"')
    text = set_key(text, "finetune.checkpoint", '"Chris4K/readbook-qwen3-4b-r1"')
    text = set_key(text, "finetune.dataset", '"Chris4K/readbook-worlds"')
    text = set_key(text, "finetune.eval_data", '"Chris4K/readbook-worlds"')
    text = set_key(text, "extra", '{model: "Qwen/Qwen3-4B-Instruct-2507"}')

    # points: a YAML list of flow mappings
    lines = []
    for label, key in POINTS:
        lines.append(f'    - {{label: "{label}", baseline: {num(base[key])}, value: {num(val[key])}}}')
    text = re.sub(r"^  points: \[\].*$", "  points:\n" + "\n".join(lines), text, flags=re.M)

    Path(args.out).write_text(text, encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

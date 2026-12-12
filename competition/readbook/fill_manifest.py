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
# The manifest lives in the Halo checkout (halo-private/competition/submission.yaml),
# not next to this kit: the kit is copied into that checkout as competition/readbook/.
# Find it by walking up from the kit until a competition/submission.yaml shows up.
REPO = None
for cand in [HERE.parent.parent, *HERE.parents]:
    if (cand / "competition" / "submission.yaml").exists():
        REPO = cand
        break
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


def set_key(text, key, value, section=None):
    """Replace `key: <old>` in the YAML, keeping the comment that follows it.

    `section` names the parent block (e.g. "result"): the key is then only
    replaced inside that block, so `command` in `run` is not confused with
    `command` in `finetune`.
    """
    if section:
        # find the block, then the key inside it
        start = re.search(rf"^{re.escape(section)}:\s*$", text, re.M)
        if not start:
            raise SystemExit(f"section not found: {section}")
        rest = text[start.end():]
        nxt = re.search(r"^[a-z_]+:\s*", rest, re.M)
        body = rest[:nxt.start()] if nxt else rest
        tail = rest[nxt.start():] if nxt else ""
        # keys inside a block are indented: match them at any indentation
        pat = re.compile(rf"^(\s+{re.escape(key)}:\s*)(.*)$", re.M)

        def repl(m):
            cm = re.search(r"(\s+#.*)$", m.group(2))
            comment = cm.group(1) if cm else ""
            return f"{m.group(1)}{value}{comment}"

        body, n = pat.subn(repl, body, count=1)
        if n != 1:
            raise SystemExit(f"key not found in {section}: {key}")
        return text[:start.end()] + body + tail

    pat = re.compile(rf"^({re.escape(key)}:\s*)(.*)$", re.M)

    def repl(m):
        cm = re.search(r"(\s+#.*)$", m.group(2))
        comment = cm.group(1) if cm else ""
        return f"{m.group(1)}{value}{comment}"

    new, n = pat.subn(repl, text, count=1)
    if n != 1:
        raise SystemExit(f"key not found: {key}")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--out", default="",
                    help="manifest to write (default: the competition/submission.yaml of the Halo checkout)")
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

    out = args.out
    if not out:
        if REPO is None:
            raise SystemExit("could not find competition/submission.yaml above this kit; pass --out")
        out = str(REPO / "competition" / "submission.yaml")
    text = Path(out).read_text(encoding="utf-8")
    text = set_key(text, "track", '"ft-hf"')
    text = set_key(text, "title",
                   '"ReadBook: GRPO teaches Qwen3-4B to answer from its notes, follow edits and abstain, not recall"')
    text = set_key(text, "metric", '"READBOOK"', section="result")
    text = set_key(text, "unit", '"percent"', section="result")
    text = set_key(text, "baseline", num(base["READBOOK"]), section="result")
    text = set_key(text, "value", num(val["READBOOK"]), section="result")
    text = set_key(text, "repeats", str(len(seeds_b)), section="result")
    text = set_key(text, "seed", str(seeds_b[0]), section="result")
    text = set_key(text, "conditions",
                   f'"temperature {vd.get("temperature")}, top_p 0.95, max_tokens {vd.get("max_tokens")}, '
                   f'{bd.get("backend")} backend, 1,436 eval rows, seeds {",".join(map(str, seeds_b))}"',
                   section="result")
    text = set_key(text, "hardware", f'"{args.hardware}"', section="run")
    text = set_key(text, "checkpoint", '"Chris4K/readbook-qwen3-4b-r1"', section="finetune")
    text = set_key(text, "dataset", '"Chris4K/readbook-worlds"', section="finetune")
    text = set_key(text, "eval_data", '"Chris4K/readbook-worlds"', section="finetune")
    text = set_key(text, "extra", '{model: "Qwen/Qwen3-4B-Instruct-2507"}')

    # points: a YAML list of flow mappings, inside the result block
    lines = []
    for label, key in POINTS:
        lines.append(f'    - {{label: "{label}", baseline: {num(base[key])}, value: {num(val[key])}}}')
    start = re.search(r"^result:\s*$", text, re.M)
    if not start:
        raise SystemExit("result block not found")
    rest = text[start.end():]
    nxt = re.search(r"^[a-z_]+:\s*", rest, re.M)
    body = rest[:nxt.start()] if nxt else rest
    tail = rest[nxt.start():] if nxt else ""
    body, n = re.subn(r"^  points: \[\].*$", "  points:\n" + "\n".join(lines), body, flags=re.M)
    if n != 1:
        raise SystemExit("points line not found in result block")
    text = text[:start.end()] + body + tail

    Path(args.out).write_text(text, encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

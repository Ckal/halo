#!/usr/bin/env python
"""Check competition/submission.yaml against the rules in AGENTS.md.

    python check_manifest.py competition/submission.yaml

Checks, in the order AGENTS.md states them:
  1. it parses as YAML
  2. it holds exactly the template's keys (no key of your own outside `extra`)
  3. every value keeps the template's type (numbers stay unquoted, lists stay
     lists, `extra` values stay quoted strings)
  4. `run.hardware` is one of H100 | H200 | B200 | B300 | RTX 6000 PRO
  5. the ft-* fields are filled: track, title, description, base_commit,
     result.*, finetune.*, writeup
  6. `result.repeats` is at least 3, and `result.baseline`/`value` are numbers
  7. no secret-looking string anywhere

The template is read from the competition branch of whitecircle/halo if it is
available locally, otherwise from competition/submission.yaml's own sibling
`submission.yaml.template`; when neither exists the key set is hard-coded.
"""
import re
import subprocess
import sys
from pathlib import Path

HARDWARE = {"H100", "H200", "B200", "B300", "RTX 6000 PRO"}
TEMPLATE_KEYS = {
    "schema", "track", "partner_tracks", "title", "description", "base_commit",
    "run", "result", "optimization", "finetune", "partner", "final_review",
    "trajectories", "builds_on", "writeup", "artifacts", "agents", "notes",
    "limitations", "extra",
}
TEMPLATE_BLOCKS = {
    "run": {"command", "config", "gpus", "hardware", "minutes"},
    "result": {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"},
    "optimization": {"category", "dataset", "subset", "dataset_reason", "post"},
    "finetune": {"checkpoint", "recipe", "command", "dataset", "dataset_code",
                 "generated_with", "eval_command", "eval_data", "post"},
    "partner": {"used", "url", "video"},
}
FT_REQUIRED = ["track", "title", "description", "base_commit", "writeup"]
FT_BLOCK_REQUIRED = {
    "run": ["command", "hardware"],
    "result": ["metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"],
    "finetune": ["checkpoint", "recipe", "command", "dataset", "dataset_code",
                 "eval_command", "eval_data"],
}
SECRET_PAT = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{12,}|as-[A-Za-z0-9]{12,}|wceu-[A-Za-z0-9]{8,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9]{20,})")

ok = True
warn = []


def fail(msg):
    global ok
    ok = False
    print(f"FAIL  {msg}")


def good(msg):
    print(f"ok    {msg}")


def note(msg):
    warn.append(msg)
    print(f"warn  {msg}")


def main():
    import yaml
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "competition/submission.yaml")
    text = path.read_text(encoding="utf-8")

    # 1. parses
    try:
        d = yaml.safe_load(text)
    except Exception as e:
        fail(f"the file does not parse as YAML: {e}")
        return 1
    good("parses as YAML")

    # 2. exactly the template's keys
    keys = set(d.keys())
    missing = TEMPLATE_KEYS - keys
    extra = keys - TEMPLATE_KEYS
    if missing:
        fail(f"keys the template has and this file lacks: {sorted(missing)}")
    if extra:
        fail(f"keys the template does not have: {sorted(extra)} (only `extra` may hold names of your own)")
    if not missing and not extra:
        good("holds exactly the template's keys")

    for block, subkeys in TEMPLATE_BLOCKS.items():
        got = set((d.get(block) or {}).keys())
        miss = subkeys - got
        add = got - subkeys
        if miss:
            fail(f"{block}: missing {sorted(miss)}")
        if add:
            fail(f"{block}: unknown keys {sorted(add)}")

    # 3. types
    r = d.get("result") or {}
    for k in ("baseline", "value"):
        if r.get(k) is not None and not isinstance(r.get(k), (int, float)):
            fail(f"result.{k} must be a number, got {type(r.get(k)).__name__}")
    for k in ("repeats", "seed"):
        if r.get(k) is not None and not isinstance(r.get(k), int):
            fail(f"result.{k} must be an integer, got {type(r.get(k)).__name__}")
    if not isinstance(d.get("partner_tracks"), list):
        fail("partner_tracks must be a list")
    if not isinstance(d.get("trajectories"), list):
        fail("trajectories must be a list")
    if not isinstance(d.get("builds_on"), list):
        fail("builds_on must be a list")
    for k, v in (d.get("extra") or {}).items():
        if not isinstance(v, str):
            fail(f"extra.{k} must be a quoted string, got {type(v).__name__}")
    for p in (r.get("points") or []):
        if not isinstance(p, dict) or "label" not in p or "baseline" not in p or "value" not in p:
            fail(f"result.points entry must hold label/baseline/value: {p!r}")
            continue
        for k in ("baseline", "value"):
            if not isinstance(p[k], (int, float)):
                fail(f"result.points[{p.get('label')}].{k} must be a number")
    if not any(not isinstance(r.get(k), (int, float)) for k in ("baseline", "value")):
        good("numbers in result stay numbers")

    # 4. hardware
    hw = (d.get("run") or {}).get("hardware")
    if hw not in HARDWARE:
        fail(f"run.hardware must be one of {sorted(HARDWARE)}, got {hw!r}")
    else:
        good(f"run.hardware = {hw}")

    # 5/6. the ft-* track fields
    track = d.get("track") or ""
    if not track.startswith("ft-"):
        fail(f"track must be an ft-* track, got {track!r}")
    else:
        good(f"track = {track}")
    for k in FT_REQUIRED:
        if not (d.get(k) or ""):
            fail(f"{k} is empty")
    for block, keys in FT_BLOCK_REQUIRED.items():
        b = d.get(block) or {}
        for k in keys:
            v = b.get(k)
            if v is None or v == "" or v == []:
                fail(f"{block}.{k} is empty")
    if r.get("repeats") is not None and r["repeats"] < 3:
        fail(f"result.repeats is {r['repeats']}; at least 3 measurements per side are required")
    elif r.get("repeats"):
        good(f"result.repeats = {r['repeats']}")
    if r.get("points"):
        good(f"result.points has {len(r['points'])} entries")
    else:
        fail("result.points is empty")

    # 7. secrets
    m = SECRET_PAT.search(text)
    if m:
        fail(f"a secret-looking string is in the manifest: {m.group(0)[:12]}...")
    else:
        good("no secret-looking string")

    # 8. the fork and the branch
    if d.get("final_review"):
        note("final_review is true: this commit is the judged submission")

    print()
    if ok:
        print("MANIFEST OK" + (f" ({len(warn)} warnings)" if warn else ""))
    else:
        print("MANIFEST HAS FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

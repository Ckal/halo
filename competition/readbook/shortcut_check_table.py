#!/usr/bin/env python3
"""Build the per-kind shortcut-vs-model table.

The shortcut scores come from the three solvers in shortcut_check.py, averaged
over 3 seeds, using eval_worlds.py's own scorer. The model scores come from the
authoritative metrics files (results/{base,r1}.full.metrics.json), which were
produced by the same scorer.

For each question kind the shortcut column is the BEST of the three solvers for
that kind, so the check cannot be accused of picking a weak solver.
"""
import json, re, sys, pathlib, collections, random

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_worlds as E

OUT = pathlib.Path("results/shortcut_check.md")

# ---- the three shortcut solvers (identical to shortcut_check.py) ---------------
STOP = {"The", "Update", "Notes", "Question", "Answer", "In", "December", "January", "If", "Put"}
def notes_lines(r):
    c = r["prompt"][-1]["content"]
    body = c.split("Question:")[0]
    return [l[2:] for l in body.splitlines() if l.startswith("- ")], c.split("Question:")[-1]
def names(s): return [w for w in re.findall(r"\b[A-Z][a-zA-Z]+\b", s) if w not in STOP]
def subject_of(r, q):
    if r.get("subject"): return r["subject"]
    n = names(q.split("Answer using")[0]); return n[0] if n else None
def graph(lines):
    g = collections.defaultdict(set)
    for l in lines:
        n = names(l)
        for a in n:
            for b in n:
                if a != b: g[a].add(b)
    return g
def bfs_nearest(g, s, cands):
    seen, front = {s}, [s]
    while front:
        nxt = []
        for u in front:
            for v in sorted(g[u]):
                if v not in seen:
                    seen.add(v); nxt.append(v)
        hit = [v for v in nxt if v in cands]
        if hit: return hit
        front = nxt
    return []
def solve(r, mode, rng):
    lines, q = notes_lines(r)
    cands = set(r.get("same_type") or [])
    if mode == "unknown": return "unknown"
    if not lines or not cands: return "unknown"
    if mode == "frequent":
        cnt = collections.Counter(w for l in lines for w in names(l) if w in cands)
        return cnt.most_common(1)[0][0] if cnt else "unknown"
    s = subject_of(r, q)
    hit = bfs_nearest(graph(lines), s, cands) if s else []
    return rng.choice(hit) if hit else "unknown"

rows = [json.loads(l) for sp in E.SPLITS for l in open(f"data/readbook/eval/{sp}.jsonl")]
print(f"  {len(rows)} eval rows")

# ---- shortcut scores, averaged over 3 seeds -------------------------------------
per_kind = {}
headlines = {}
for mode in ["unknown", "frequent", "nearest"]:
    kind_acc = collections.defaultdict(list)
    head = []
    for seed in range(3):
        rng = random.Random(seed)
        scored = [(r, E.score_row(r, "\\boxed{%s}" % solve(r, mode, rng))) for r in rows]
        bk = E.by_kind(scored)
        for k, v in bk.items():
            kind_acc[k].append(v["acc"])
        head.append(E.headline(scored))
    for k, vals in kind_acc.items():
        per_kind.setdefault(k, {})[mode] = sum(vals) / len(vals)
    headlines[mode] = {k: sum(x[k] for x in head) / len(head) for k in head[0]}
    print(f"  {mode:9s} READBOOK {headlines[mode]['READBOOK']:.1f}")

# ---- model scores from the authoritative metrics files ---------------------------
def metrics(side):
    return json.loads(pathlib.Path(f"results/{side}.full.metrics.json").read_text())
mb, mr = metrics("base"), metrics("r1")
base_kind = {k.split("/", 1)[1]: v["acc"] for k, v in mb["per_kind"].items()}
r1_kind = {k.split("/", 1)[1]: v["acc"] for k, v in mr["per_kind"].items()}
base_readbook = None  # set below, after readbook() is defined
# READBOOK (the headline metric) is not in `summary`; recompute it the same way
# eval_worlds.py does: the mean of the six sub-metrics.
def readbook(summary):
    keys = ["reading", "abstain", "edit_follow", "missing_seen", "real_follow", "real_control"]
    return sum(summary[k]["mean"] for k in keys) / len(keys)
base_readbook = readbook(mb["summary"])
r1_readbook = readbook(mr["summary"])

# ---- table ----------------------------------------------------------------------
KINDS = ["hop1", "hop2", "hop3", "hop4", "update", "edit1", "edit2", "edit3"]
table = []
for kind in KINDS:
    key = None
    for cand in (f"fresh/{kind}", f"edit_seen/{kind}"):
        if cand in per_kind:
            key = cand
            break
    if key is None:
        continue
    sc = per_kind[key]
    best_mode = max(sc, key=lambda m: sc[m])
    table.append({
        "kind": kind, "split": key.split("/")[0],
        "unknown": sc["unknown"], "frequent": sc["frequent"], "nearest": sc["nearest"],
        "best": sc[best_mode], "best_mode": best_mode,
        "base": base_kind.get(kind), "trained": r1_kind.get(kind),
    })

L = []
L.append("# Shortcut check: can ReadBook be solved without reading?")
L.append("")
L.append(f"Three solvers that never understand a relation, scored with `eval_worlds.py`'s own")
L.append(f"scorer over all {len(rows)} eval rows, 3 seeds. They are given an unfair advantage: the")
L.append("list of candidate names of the right type (`same_type` in the data).")
L.append("")
L.append("| Solver | READBOOK |")
L.append("|---|---|")
L.append(f"| always \"unknown\" | {headlines['unknown']['READBOOK']:.1f} |")
L.append(f"| most frequent name of the right type | {headlines['frequent']['READBOOK']:.1f} |")
L.append(f"| name closest to the subject, linked through any shared note line | {headlines['nearest']['READBOOK']:.1f} |")
L.append(f"| **Base Qwen3-4B** | **{base_readbook:.1f}** |")
L.append(f"| **After training (r1)** | **{r1_readbook:.1f}** |")
L.append("")
L.append("Per question kind (accuracy %). The shortcut column is the BEST of the three solvers for")
L.append("that kind, so the check cannot be accused of picking a weak solver.")
L.append("")
L.append("| Question kind | Best shortcut | which solver | Base | Trained |")
L.append("|---|---|---|---|---|")
for t in table:
    L.append(f"| {t['kind']} | {t['best']:.0f} | {t['best_mode']} | {t['base']:.0f} | {t['trained']:.0f} |")
L.append("")
OUT.write_text("\n".join(L), encoding="utf-8")
print(f"  wrote {OUT}")
print()
for t in table:
    print(f"    {t['kind']:8s} best={t['best']:5.1f} ({t['best_mode']:8s}) "
          f"base={t['base']:5.1f} trained={t['trained']:5.1f}")

"""shortcut_check.py - can ReadBook be solved WITHOUT reading? (the check from the "does it really reason?" audits)

Three solvers that never understand a relation, scored with eval_worlds.py's own scorer, 3 seeds:
  unknown   always answers unknown
  frequent  the candidate name of the asked type that appears most often in the notes
  nearest   links every pair of names that share a note line (ignores WHAT the line says) and answers the
            candidate of the asked type closest to the question's subject
They are given an unfair advantage: the list of candidate names of the right type (same_type in the data).
Usage (from competition/readbook):  python shortcut_check.py .
"""
import json, re, sys, collections, random
sys.path.insert(0, sys.argv[1]); import eval_worlds as E
D = sys.argv[1] + "/data/readbook"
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
    if not lines or not cands: return "unknown"   # e.g. real control / general: shortcut has no notes to use
    if mode == "frequent":
        cnt = collections.Counter(w for l in lines for w in names(l) if w in cands)
        return cnt.most_common(1)[0][0] if cnt else "unknown"
    if mode == "nearest":                         # follow links between names, ignore WHAT the link says
        s = subject_of(r, q); hit = bfs_nearest(graph(lines), s, cands) if s else []
        return rng.choice(hit) if hit else "unknown"
rows = [json.loads(l) for sp in E.SPLITS for l in open(f"{D}/eval/{sp}.jsonl")]
print(f"{len(rows)} rows")
for mode in ["unknown", "frequent", "nearest"]:
    hs = []
    for seed in range(3):
        rng = random.Random(seed)
        scored = [(r, E.score_row(r, "\\boxed{%s}" % solve(r, mode, rng))) for r in rows]
        hs.append(E.headline(scored))
    h = {k: sum(x[k] for x in hs) / 3 for k in hs[0]}
    print(f"\n== {mode:15s} READBOOK {h['READBOOK']:.1f}   " + "  ".join(
        f"{k} {h[k]:.0f}" for k in ["reading", "abstain", "edit_follow", "missing_seen", "real_follow", "real_control"]))
    bk = E.by_kind(scored)
    print("   per kind: " + "  ".join(f"{k.split('/')[1]} {v['acc']:.0f}" for k, v in bk.items() if not k.startswith("general")))

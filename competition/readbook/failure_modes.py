#!/usr/bin/env python3
"""failure_modes.py - why does the base model fail the hard question kinds?

The note templates come straight from make_worlds.py (T_WORKS, T_BASED, T_CITY,
T_COUNTRY, T_BORN, T_FRIEND), so the type of every name is read off the notes
rather than guessed. Then we ask what TYPE the model answered, compared to the
type of the gold answer. That separates three failure modes:

  overshot        answered a type further along the chain than asked for
                  (e.g. the continent where the question asks for the country)
  stopped early   answered a type earlier in the chain (e.g. the city)
  gave up         answered \\boxed{unknown}
  wrong node      the right type, but the wrong name of that type

Reads the completions of a side (results/<side>.full.completions.jsonl) and
prints the breakdown per question kind. Run from competition/readbook:

  python failure_modes.py base
  python failure_modes.py r1
"""
import json, sys, re, pathlib, collections

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_worlds as E

BOX = re.compile(r"\\boxed\{([^}]*)\}")
ORDER = {"person": 0, "company": 1, "city": 2, "country": 3, "continent": 4}

# (regex, [(group, type), ...]) -- mirrors make_worlds.py's note templates
PATTERNS = [
    (r"(.+?) works for (.+?)\.",                       [(1, "person"), (2, "company")]),
    (r"(.+?) is employed by (.+?)\.",                  [(1, "person"), (2, "company")]),
    (r"(.+?) employs (.+?)\.",                         [(1, "company"), (2, "person")]),
    (r"(.+?) has a job at (.+?)\.",                    [(1, "person"), (2, "company")]),
    (r"(.+?) is based in (.+?)\.",                     [(1, "company"), (2, "city")]),
    (r"(.+?) has its headquarters in (.+?)\.",         [(1, "company"), (2, "city")]),
    (r"The headquarters of (.+?) are in (.+?)\.",      [(1, "company"), (2, "city")]),
    (r"(.+?) is a city in (.+?)\.",                    [(1, "city"), (2, "country")]),
    (r"(.+?) lies in (.+?)\.",                         [(1, "city"), (2, "country")]),
    (r"(.+?) is located in (.+?)\.",                   [(1, "city"), (2, "country")]),
    (r"(.+?) is in (.+?)\.",                           [(1, "country"), (2, "continent")]),
    (r"(.+?) is a country on the continent of (.+?)\.", [(1, "country"), (2, "continent")]),
    (r"(.+?) lies on the continent (.+?)\.",           [(1, "country"), (2, "continent")]),
    (r"(.+?) was born in (.+?)\.",                     [(1, "person"), (2, "city")]),
    (r"(.+?) grew up in (.+?)\.",                      [(1, "person"), (2, "city")]),
    (r"(.+?) and (.+?) are friends\.",                 [(1, "person"), (2, "person")]),
    (r"(.+?) is a close friend of (.+?)\.",            [(1, "person"), (2, "person")]),
]
COMPILED = [(re.compile(p), spec) for p, spec in PATTERNS]

def type_map(lines):
    """{name: type} for one row, read off its note lines."""
    t = {}
    for l in lines:
        s = l.strip()
        for rx, spec in COMPILED:
            m = rx.match(s)
            if m:
                for g, ty in spec:
                    t.setdefault(m.group(g).strip().rstrip("."), ty)
                break
    return t

def main(side):
    comp_path = pathlib.Path(f"results/{side}.full.completions.jsonl")
    if not comp_path.exists():
        raise SystemExit(f"  no completions at {comp_path}")
    comp = [json.loads(l) for l in open(comp_path)]

    # index the eval rows by their prompt, to get the gold and the notes
    rows = {}
    for sp in E.SPLITS:
        for l in open(f"data/readbook/eval/{sp}.jsonl"):
            r = json.loads(l)
            rows[r["prompt"][-1]["content"]] = r

    for kind in ["hop1", "hop2", "hop3", "hop4", "update", "edit1", "edit2", "edit3"]:
        sel = [c for c in comp if c["kind"] == kind]
        if not sel:
            continue
        cats = collections.Counter()
        for c in sel:
            r = rows.get(c["prompt"][-1]["content"])
            if not r:
                continue
            body = c["prompt"][-1]["content"].split("Question:")[0]
            lines = [l[2:] for l in body.splitlines() if l.startswith("- ")]
            tm = type_map(lines)
            m = BOX.findall(c["completions"][0])
            pred = m[-1].strip() if m else None
            gold = c["answer"]
            gold_t = tm.get(gold, "?")
            if pred is None:
                cats["no \\boxed{}"] += 1
            elif pred == gold:
                cats["correct"] += 1
            elif pred.lower() in ("unknown", "unclear", "not enough information"):
                cats["gave up (unknown)"] += 1
            else:
                pt = tm.get(pred)
                if pt is None:
                    cats["predicted a name of unknown type"] += 1
                elif pt == gold_t:
                    cats[f"wrong node, right type ({gold_t})"] += 1
                elif ORDER[pt] < ORDER[gold_t]:
                    cats[f"stopped early (answered {pt}, wanted {gold_t})"] += 1
                else:
                    cats[f"overshot (answered {pt}, wanted {gold_t})"] += 1
        print(f"  {side} {kind} (n={len(sel)}):")
        for k, v in cats.most_common():
            print(f"    {k}: {v} ({v/len(sel)*100:.0f}%)")
        print()

if __name__ == "__main__":
    for s in (sys.argv[1:] or ["base"]):
        main(s)

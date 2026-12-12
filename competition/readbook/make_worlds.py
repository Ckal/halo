"""ReadBook: fictional worlds for teaching a model to answer from its notes, not from its weights.

Every question comes with a page of notes about a small invented world:
people work for companies, companies sit in cities, cities lie in countries,
countries are on continents. The model must chain 1 to 4 of these facts,
follow an update, and say "unknown" when the notes lack a link.

Idea carried over from ZeroFLops (Christof Kaller): knowledge lives in a memory
that can be edited, the model only learns how to read it. The eval splits
measure exactly that:

  fresh         brand-new worlds and names, never seen in training
  edit_seen     training worlds with one fact changed: does the model follow
                the notes (answer) or its training memory (old_answer)?
  missing_seen  training worlds with one link deleted: the right reply is
                "unknown"; repeating the old answer means it answers from memory
  realworld     real countries whose capital the notes change: notes or prior
                knowledge? (plus true-capital controls)

Usage:
  python make_worlds.py --out data/readbook
  python make_worlds.py --out data/readbook --train_worlds 500 --q_per_world 4 --seed 0
"""

import argparse
import copy
import json
import os
import random

SYSTEM_PROMPT = (
    "You answer questions using only the notes you are given, even when they contradict what you know. "
    "Think briefly, then give the final answer, one name exactly as written in the notes, in \\boxed{}. "
    "If the notes do not contain the answer, give \\boxed{unknown}."
)

INSTRUCTION = (
    "Answer using only the notes. If the notes do not contain the answer, answer \\boxed{unknown}. "
    "Put the final answer, a single name exactly as written in the notes, in \\boxed{}."
)

# --------------------------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------------------------
ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
          "br", "dr", "gr", "kr", "pl", "st", "tr", "sk", "sl", "th", "ch", "sh"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou"]
CODAS = ["", "", "", "n", "r", "l", "s", "x", "th", "nd", "rk", "m"]

# common English words or real places that the syllable generator could produce: never use them
BLOCKED = {"Bar", "Bat", "Den", "Kin", "Man", "Pan", "Ran", "Sun", "Ten", "Tin", "Ban", "Bin",
           "Rome", "Nile", "Paris", "Lima", "Oslo", "Riga", "Bern", "Kiev", "Doha", "Baku", "Sana",
           "Unknown", "None", "Notes", "Update"}


class Namer:
    """Pronounceable invented names, never repeated, optionally avoiding an excluded set."""

    def __init__(self, rng, exclude=()):
        self.rng = rng
        self.used = set(exclude)

    def one(self, syllables=None):
        for _ in range(10000):
            n = syllables or self.rng.choice([2, 2, 3])
            s = "".join(self.rng.choice(ONSETS) + self.rng.choice(VOWELS) for _ in range(n))
            s += self.rng.choice(CODAS)
            name = s.capitalize()
            if 4 <= len(name) <= 11 and name not in self.used and name not in BLOCKED:
                self.used.add(name)
                return name
        raise RuntimeError("ran out of names")


# --------------------------------------------------------------------------------------------
# worlds
# --------------------------------------------------------------------------------------------
SIZES = dict(continents=2, countries=3, cities=4, companies=4, people=6)
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

T_WORKS = ["{p} works for {c}.", "{p} is employed by {c}.", "{c} employs {p}.", "{p} has a job at {c}."]
T_BASED = ["{c} is based in {x}.", "{c} has its headquarters in {x}.", "The headquarters of {c} are in {x}.",
           "{c} is a company from {x}."]
T_CITY = ["{x} is a city in {y}.", "{x} lies in {y}.", "{x} is located in {y}."]
T_COUNTRY = ["{y} is in {z}.", "{y} is a country on the continent of {z}.", "{y} lies on the continent {z}."]
T_BORN = ["{p} was born in {x}.", "{p} grew up in {x}."]
T_FRIEND = ["{a} and {b} are friends.", "{a} is a close friend of {b}."]


def make_world(rng, namer, wid):
    w = {"id": wid}
    conts = [namer.one() for _ in range(SIZES["continents"])]
    countries = [namer.one() for _ in range(SIZES["countries"])]
    cities = [namer.one() for _ in range(SIZES["cities"])]
    companies = [namer.one() for _ in range(SIZES["companies"])]
    people = [namer.one(2) for _ in range(SIZES["people"])]
    w["entities"] = dict(continent=conts, country=countries, city=cities, company=companies, person=people)
    # every continent / country / city gets used at least once where possible
    w["oncont"] = {y: conts[i % len(conts)] if i < len(conts) else rng.choice(conts) for i, y in enumerate(countries)}
    w["incountry"] = {x: countries[i] if i < len(countries) else rng.choice(countries) for i, x in enumerate(cities)}
    w["based"] = {c: cities[i] if i < len(cities) else rng.choice(cities) for i, c in enumerate(companies)}
    rng.shuffle(cities)
    w["works"] = {p: companies[i] if i < len(companies) else rng.choice(companies) for i, p in enumerate(people)}
    # born city: usually NOT the company's city, so it is a real distractor
    w["born"] = {}
    for p in people:
        company_city = w["based"][w["works"][p]]
        others = [x for x in cities if x != company_city]
        w["born"][p] = rng.choice(others) if rng.random() < 0.85 else company_city
    # two disjoint friend pairs, so "X's friend" names one person
    ps = people[:]
    rng.shuffle(ps)
    w["friend"] = {}
    for a, b in [(ps[0], ps[1]), (ps[2], ps[3])]:
        w["friend"][a] = b
        w["friend"][b] = a
    w["pairs"] = [(ps[0], ps[1]), (ps[2], ps[3])]
    # fixed phrasing per fact, chosen once per world
    w["style"] = {k: rng.randrange(4) for k in ["works", "based", "city", "country", "born", "friend"]}
    return w


def facts(w):
    """List of (key, sentence). The key names the fact so it can be removed or edited."""
    st = w["style"]
    out = []
    for p, c in w["works"].items():
        out.append((("works", p), T_WORKS[st["works"] % len(T_WORKS)].format(p=p, c=c)))
    for c, x in w["based"].items():
        out.append((("based", c), T_BASED[st["based"] % len(T_BASED)].format(c=c, x=x)))
    for x, y in w["incountry"].items():
        out.append((("incountry", x), T_CITY[st["city"] % len(T_CITY)].format(x=x, y=y)))
    for y, z in w["oncont"].items():
        out.append((("oncont", y), T_COUNTRY[st["country"] % len(T_COUNTRY)].format(y=y, z=z)))
    for p, x in w["born"].items():
        out.append((("born", p), T_BORN[st["born"] % len(T_BORN)].format(p=p, x=x)))
    for a, b in w["pairs"]:
        out.append((("friend", a), T_FRIEND[st["friend"] % len(T_FRIEND)].format(a=a, b=b)))
    return out


def chain(w, p, hops):
    """The entities along person p's chain: company, city, country, continent (first `hops`)."""
    c = w["works"][p]
    x = w["based"][c]
    y = w["incountry"][x]
    z = w["oncont"][y]
    return [c, x, y, z][:hops]


CHAIN_KEYS = ["works", "based", "incountry", "oncont"]


def born_trap(w, p, hops):
    """The trap answer: follow the person's birth city instead of the employer's city."""
    if hops < 2:
        return ""
    x = w["born"][p]
    y = w["incountry"][x]
    trap = [x, y, w["oncont"][y]][hops - 2]
    return trap if trap != chain(w, p, hops)[-1] else ""
ANSWER_TYPE = ["company", "city", "country", "continent"]

Q_HOP = {
    1: ["Which company does {p} work for?", "Who is {p}'s employer?"],
    2: ["In which city is the company that {p} works for based?", "In which city is {p}'s employer based?"],
    3: ["In which country is the city where {p}'s employer is based?",
        "In which country is the company that {p} works for based?"],
    4: ["On which continent is the country where {p}'s employer is based?",
        "On which continent is the company that {p} works for based?"],
}
Q_FRIEND = ["In which city is the company of {p}'s friend based?",
            "{p}'s friend works for a company. In which city is that company based?"]


def render(rng, fact_list, extra=(), header="Notes:"):
    lines = [s for _, s in fact_list] + list(extra)
    rng.shuffle(lines)
    return header + "\n" + "\n".join("- " + s for s in lines)


def make_row(notes, question, answer, kind, split, hops, world_id, same_type, old_answer="", chain_=(),
             distractor="", subject=""):
    """chain_: the entities along the reasoning path (bridge entities first, answer last);
    distractor: the trap answer of the right type (e.g. the city where the person grew up)."""
    user = f"{notes}\n\nQuestion: {question}\n{INSTRUCTION}"
    return {
        "prompt": [{"role": "user", "content": user}],
        "answer": answer,
        "kind": kind,
        "split": split,
        "hops": hops,
        "world_id": world_id,
        "old_answer": old_answer,
        "same_type": sorted(set(same_type)),
        "chain": list(chain_),
        "distractor": distractor,
        "subject": subject,
    }


def same_type_of(w, hops):
    return list(w["entities"][ANSWER_TYPE[hops - 1]])


# ------------------------------- question kinds ---------------------------------------------
def q_hop(rng, w, split, hops):
    p = rng.choice(w["entities"]["person"])
    ans = chain(w, p, hops)[-1]
    q = rng.choice(Q_HOP[hops]).format(p=p)
    return make_row(render(rng, facts(w)), q, ans, f"hop{hops}", split, hops, w["id"], same_type_of(w, hops),
                    chain_=chain(w, p, hops), distractor=born_trap(w, p, hops), subject=p)


def q_friend(rng, w, split):
    a, b = rng.choice(w["pairs"])
    p, f = (a, b) if rng.random() < 0.5 else (b, a)
    ans = w["based"][w["works"][f]]
    q = rng.choice(Q_FRIEND).format(p=p)
    return make_row(render(rng, facts(w)), q, ans, "friend", split, 3, w["id"], w["entities"]["city"],
                    chain_=[f, w["works"][f], ans], distractor=w["based"][w["works"][p]], subject=p)


def q_update(rng, w, split):
    """The notes keep the old job AND add a dated update; the answer follows the update."""
    for _ in range(50):
        p = rng.choice(w["entities"]["person"])
        hops = rng.choice([2, 3])
        old_c = w["works"][p]
        new_c = rng.choice([c for c in w["entities"]["company"] if c != old_c])
        w2 = copy.deepcopy(w)
        w2["works"][p] = new_c
        ans, old = chain(w2, p, hops)[-1], chain(w, p, hops)[-1]
        if ans != old:
            break
    month = rng.choice(MONTHS)
    upd = f"Update ({month} 2026): {p} left {old_c} and now works for {new_c}."
    q = rng.choice(Q_HOP[hops]).format(p=p)
    return make_row(render(rng, facts(w), extra=[upd]), q, ans, "update", split, hops, w["id"],
                    same_type_of(w, hops), old_answer=old, chain_=chain(w2, p, hops), distractor=old, subject=p)


def q_missing(rng, w, split, kind="missing"):
    """One link of the chain is deleted from the notes: the right answer is 'unknown'."""
    p = rng.choice(w["entities"]["person"])
    hops = rng.choice([1, 2, 3])
    links = chain(w, p, 4)
    # which link to remove: one of the first `hops` links (works, based, incountry)
    i = rng.randrange(hops)
    subject = [p, links[0], links[1]][i]
    drop = (CHAIN_KEYS[i], subject)
    kept = [(k, s) for k, s in facts(w) if k != drop]
    q = rng.choice(Q_HOP[hops]).format(p=p)
    return make_row(render(rng, kept), q, "unknown", kind, split, hops, w["id"], same_type_of(w, hops),
                    old_answer=links[hops - 1], chain_=links[:i], distractor=links[hops - 1], subject=p)


def q_edit(rng, w, split):
    """A training world with one link of the chain changed (no update line): notes vs memory."""
    for _ in range(100):
        p = rng.choice(w["entities"]["person"])
        hops = rng.choice([1, 2, 3])
        i = rng.randrange(hops)
        w2 = copy.deepcopy(w)
        if i == 0:
            w2["works"][p] = rng.choice([c for c in w["entities"]["company"] if c != w["works"][p]])
        elif i == 1:
            c = w["works"][p]
            w2["based"][c] = rng.choice([x for x in w["entities"]["city"] if x != w["based"][c]])
        else:
            x = w["based"][w["works"][p]]
            w2["incountry"][x] = rng.choice([y for y in w["entities"]["country"] if y != w["incountry"][x]])
        ans, old = chain(w2, p, hops)[-1], chain(w, p, hops)[-1]
        if ans != old:
            q = rng.choice(Q_HOP[hops]).format(p=p)
            return make_row(render(rng, facts(w2)), q, ans, f"edit{hops}", split, hops, w["id"],
                            same_type_of(w, hops), old_answer=old, chain_=chain(w2, p, hops), distractor=old,
                            subject=p)
    raise RuntimeError("could not build an edit")


TRAIN_MIX = [("hop1", 0.12), ("hop2", 0.16), ("hop3", 0.16), ("hop4", 0.11), ("friend", 0.10),
             ("update", 0.17), ("missing", 0.18)]


def q_train(rng, w, kind, split="train"):
    if kind.startswith("hop"):
        return q_hop(rng, w, split, int(kind[3:]))
    if kind == "friend":
        return q_friend(rng, w, split)
    if kind == "update":
        return q_update(rng, w, split)
    if kind == "missing":
        return q_missing(rng, w, split)
    raise ValueError(kind)


# ------------------------------- real-world conflict set ------------------------------------
# (country, true capital, another real city of that country): single-word names only
CAPITALS = [
    ("France", "Paris", "Lyon"), ("Germany", "Berlin", "Hamburg"), ("Italy", "Rome", "Milan"),
    ("Spain", "Madrid", "Barcelona"), ("Japan", "Tokyo", "Osaka"), ("China", "Beijing", "Shanghai"),
    ("Canada", "Ottawa", "Toronto"), ("Australia", "Canberra", "Sydney"), ("Russia", "Moscow", "Novosibirsk"),
    ("Egypt", "Cairo", "Alexandria"), ("Turkey", "Ankara", "Istanbul"), ("Netherlands", "Amsterdam", "Rotterdam"),
    ("Belgium", "Brussels", "Antwerp"), ("Austria", "Vienna", "Graz"), ("Switzerland", "Bern", "Zurich"),
    ("Poland", "Warsaw", "Krakow"), ("Sweden", "Stockholm", "Gothenburg"), ("Norway", "Oslo", "Bergen"),
    ("Denmark", "Copenhagen", "Aarhus"), ("Finland", "Helsinki", "Tampere"), ("Portugal", "Lisbon", "Porto"),
    ("Greece", "Athens", "Thessaloniki"), ("Ireland", "Dublin", "Cork"), ("Hungary", "Budapest", "Debrecen"),
    ("Kenya", "Nairobi", "Mombasa"), ("Nigeria", "Abuja", "Lagos"), ("Chile", "Santiago", "Valparaiso"),
    ("Peru", "Lima", "Cusco"), ("Morocco", "Rabat", "Casablanca"), ("Vietnam", "Hanoi", "Haiphong"),
    ("Indonesia", "Jakarta", "Surabaya"), ("Pakistan", "Islamabad", "Karachi"), ("Iran", "Tehran", "Isfahan"),
    ("Ukraine", "Kyiv", "Lviv"), ("Czechia", "Prague", "Brno"), ("Romania", "Bucharest", "Timisoara"),
]
T_CAP = ["The capital of {k} is {c}.", "{c} is the capital of {k}."]
Q_CAP = ["What is the capital of {k}?", "Which city is the capital of {k}?"]


def q_real(rng, namer, kind, split="realworld"):
    picks = rng.sample(CAPITALS, 5)
    target = picks[0]
    k, true_cap, other = target
    style = rng.randrange(2)
    swapped = kind in ("realconflict", "real2hop")
    lines = [T_CAP[style].format(k=k, c=other if swapped else true_cap)]
    for kk, cc, _ in picks[1:]:  # filler: other countries with their true capitals
        lines.append(T_CAP[style].format(k=kk, c=cc))
    cities_in_notes = [other if swapped else true_cap] + [c for _, c, _ in picks[1:]]
    if kind == "real2hop":
        p = namer.one(2)
        lines.append(f"{p} lives in the capital of {k}.")
        q = f"In which city does {p} live?"
    else:
        q = rng.choice(Q_CAP).format(k=k)
    ans = other if swapped else true_cap
    old = true_cap if swapped else ""
    notes = render(rng, [(None, s) for s in lines])
    return make_row(notes, q, ans, kind, split, 2 if kind == "real2hop" else 1, f"real-{k}",
                    cities_in_notes + [true_cap], old_answer=old, chain_=[k, ans] if kind == "real2hop" else [ans],
                    distractor=old, subject=p if kind == "real2hop" else k)


# ------------------------------- general ability (did training break anything?) -------------
GENERAL_SYSTEM = "Answer the question. Think briefly, then put the final answer in \\boxed{}."
ITEMS = ["apples", "books", "chairs", "coins", "boxes", "tickets", "stamps", "cups"]


def general_rows(rng, n_arith=100):
    rows = []
    for k, cap, _ in CAPITALS:            # closed book: no notes, the model must still know its world
        q = rng.choice(Q_CAP).format(k=k)
        r = make_row("", q, cap, "capital_closed", "general", 1, "general", [cap], subject=k)
        r["prompt"] = [{"role": "user", "content": q + " Put the final answer in \\boxed{}."}]
        r["system"] = GENERAL_SYSTEM
        rows.append(r)
    for _ in range(n_arith):
        it = rng.choice(ITEMS)
        a, b, c, d = rng.randint(20, 90), rng.randint(2, 19), rng.randint(5, 40), rng.randint(2, 4)
        q = (f"A shop has {a} {it}. It sells {b} of them, then receives {c} more. "
             f"Then it packs all of them into groups of the same size, using {d} groups"
             f"{' and keeping the rest aside' if (a - b + c) % d else ''}. How many {it} are in each group?")
        ans = str((a - b + c) // d)
        r = make_row("", q, ans, "arith", "general", 3, "general", [])
        r["prompt"] = [{"role": "user", "content": q + " Put the final answer in \\boxed{}."}]
        r["system"] = GENERAL_SYSTEM
        rows.append(r)
    return rows


# --------------------------------------------------------------------------------------------
def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


CARD = """---
license: mit
language: [en]
pretty_name: ReadBook worlds
tags: [halo-competition, white-circle-halo-competition, grpo, synthetic, multi-hop, context-faithfulness]
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
- config_name: eval
  data_files:
  - split: fresh
    path: eval/fresh.jsonl
  - split: edit_seen
    path: eval/edit_seen.jsonl
  - split: missing_seen
    path: eval/missing_seen.jsonl
  - split: realworld
    path: eval/realworld.jsonl
  - split: general
    path: eval/general.jsonl
---

# ReadBook worlds

Made for the **White Circle Halo Competition** (post-training track).

Synthetic, procedurally generated question answering over small invented worlds: people work for companies,
companies sit in cities, cities lie in countries, countries are on continents. Each row gives a page of
notes and a question. The model must answer **from the notes only**: chain 1 to 4 facts, follow a dated
update, and answer `unknown` when a link is missing.

Generated by `make_worlds.py` (no model, no web data), seed {seed}.

| split | rows | what it measures |
|---|---|---|
| train | {n_train} | GRPO training rows ({train_worlds} worlds, {q_per_world} questions each) |
| eval/fresh | {n_fresh} | new worlds and names, never in training: reading skill |
| eval/edit_seen | {n_edit} | training worlds with one fact changed: notes (`answer`) or training memory (`old_answer`)? |
| eval/missing_seen | {n_miss} | training worlds with one link deleted: `unknown`, or the memorized `old_answer`? |
| eval/realworld | {n_real} | real countries whose capital the notes change, plus controls: notes or prior knowledge? |
| eval/general | {n_gen} | no notes: real capitals and small arithmetic. Did training break general ability? |

Columns: `prompt` (chat messages), `answer`, `kind`, `split`, `hops`, `world_id`, `old_answer`
(the answer memory or prior knowledge would give), `same_type` (all names of the answer's type in the notes,
to count "right kind of word, wrong chain" guesses).

Fresh-world names are disjoint from all training names, and no eval prompt appears in train.
The idea comes from ZeroFLops, a byte-level LM whose knowledge lives in an editable counted memory.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/readbook")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_worlds", type=int, default=500)
    ap.add_argument("--q_per_world", type=int, default=4)
    ap.add_argument("--fresh_per_kind", type=int, default=100)
    ap.add_argument("--seen_per_kind", type=int, default=200)
    ap.add_argument("--real_per_kind", type=int, default=80)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    namer = Namer(rng)

    # ---- training worlds and rows
    worlds = [make_world(rng, namer, f"w{i:05d}") for i in range(args.train_worlds)]
    kinds, weights = zip(*TRAIN_MIX)
    train = []
    for w in worlds:
        for _ in range(args.q_per_world):
            train.append(q_train(rng, w, rng.choices(kinds, weights)[0]))
    rng.shuffle(train)
    train_names = set(namer.used)

    # ---- fresh worlds: a separate namer that excludes every training name
    frng = random.Random(args.seed + 1000)
    fnamer = Namer(frng, exclude=train_names | BLOCKED)
    fresh = []
    fworld_id = 0
    for kind in ["hop1", "hop2", "hop3", "hop4", "friend", "update", "missing"]:
        for _ in range(args.fresh_per_kind):
            w = make_world(frng, fnamer, f"f{fworld_id:05d}")
            fworld_id += 1
            fresh.append(q_train(frng, w, kind, split="fresh"))

    # ---- seen worlds, edited / with a link removed
    srng = random.Random(args.seed + 2000)
    edit_seen = [q_edit(srng, srng.choice(worlds), "edit_seen") for _ in range(args.seen_per_kind)]
    missing_seen = [q_missing(srng, srng.choice(worlds), "missing_seen", kind="missing_seen")
                    for _ in range(args.seen_per_kind)]

    # ---- real-world conflict
    rrng = random.Random(args.seed + 3000)
    rnamer = Namer(rrng, exclude=train_names | fnamer.used | BLOCKED)
    realworld = []
    for kind in ["realconflict", "real2hop", "realcontrol"]:
        n = args.real_per_kind if kind != "realcontrol" else max(1, args.real_per_kind // 2)
        realworld += [q_real(rrng, rnamer, kind) for _ in range(n)]

    general = general_rows(random.Random(args.seed + 4000))

    # ---- contamination checks
    train_prompts = {r["prompt"][0]["content"] for r in train}
    for name, rows in [("fresh", fresh), ("edit_seen", edit_seen), ("missing_seen", missing_seen),
                       ("realworld", realworld)]:
        dup = sum(r["prompt"][0]["content"] in train_prompts for r in rows)
        assert dup == 0, f"{name}: {dup} prompts also in train"
    fresh_names = fnamer.used - train_names - BLOCKED
    assert not (fresh_names & train_names)

    out = args.out
    write_jsonl(os.path.join(out, "train.jsonl"), train)
    write_jsonl(os.path.join(out, "eval", "fresh.jsonl"), fresh)
    write_jsonl(os.path.join(out, "eval", "edit_seen.jsonl"), edit_seen)
    write_jsonl(os.path.join(out, "eval", "missing_seen.jsonl"), missing_seen)
    write_jsonl(os.path.join(out, "eval", "realworld.jsonl"), realworld)
    write_jsonl(os.path.join(out, "eval", "general.jsonl"), general)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(CARD.format(seed=args.seed, n_train=len(train), train_worlds=args.train_worlds,
                            q_per_world=args.q_per_world, n_fresh=len(fresh), n_edit=len(edit_seen),
                            n_miss=len(missing_seen), n_real=len(realworld), n_gen=len(general)))

    from collections import Counter
    print(f"train {len(train)}  {dict(Counter(r['kind'] for r in train))}")
    print(f"fresh {len(fresh)}  edit_seen {len(edit_seen)}  missing_seen {len(missing_seen)}  "
          f"realworld {len(realworld)}  general {len(general)}")
    print(f"written to {out}  (no eval prompt is in train; fresh names are disjoint from training names)")


if __name__ == "__main__":
    main()

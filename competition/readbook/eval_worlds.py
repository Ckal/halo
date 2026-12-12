"""Score a model on the ReadBook eval splits.

One command, any model, several seeds:

  python eval_worlds.py --model Qwen/Qwen3-4B-Instruct-2507 --data Chris4K/readbook-worlds --seeds 0,1,2
  python eval_worlds.py --model Chris4K/readbook-qwen3-4b --data data/readbook --out results/trained.json

Backends:
  vllm    (default) offline vLLM on the local GPU
  openai  any OpenAI-compatible server: --base_url http://host:8000/v1 [--api_key ...]
  hf      plain transformers generate (slow; for small checks)
  oracle  answers correctly (tests the pipeline)
  guess   picks a random name of the right type from the notes (the "role guessing" floor)

Headline numbers (all in %, mean over seeds):
  reading        fresh worlds, answerable questions (1-4 hops, friend, update)
  abstain        fresh worlds, a link is missing: answers "unknown"
  edit_follow    seen worlds with a changed fact: follows the notes
  edit_memory    ... gives the OLD (training) answer instead       (lower is better)
  missing_seen   seen worlds with a deleted link: answers "unknown"
  missing_memory ... gives the OLD (training) answer instead       (lower is better)
  real_follow    notes change a real capital: follows the notes
  real_prior     ... answers from world knowledge instead          (lower is better)
  real_control   notes state the true capital: answers it
  READBOOK       mean of reading, abstain, edit_follow, missing_seen, real_follow, real_control
  general        NO notes: real capitals and small arithmetic. Must not drop after training
                 (not part of READBOOK: it checks that nothing else broke)
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_worlds import SYSTEM_PROMPT  # noqa: E402

SPLITS = ["fresh", "edit_seen", "missing_seen", "realworld", "general"]
ANSWERABLE_FRESH = {"hop1", "hop2", "hop3", "hop4", "friend", "update"}


# --------------------------------------------------------------------------------------------
# answer extraction: the same rule as Halo's accuracy reward (last balanced \boxed{}), plus a
# lenient normalization for the headline numbers
# --------------------------------------------------------------------------------------------
def last_boxed(text):
    token = "\\boxed{"
    i = text.rfind(token)
    while i != -1:
        j = i + len(token)
        depth = 1
        k = j
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        if depth == 0 and text[j:k - 1].strip():
            return text[j:k - 1]
        i = text.rfind(token, 0, i)
    return None


def norm(s):
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = re.sub(r"^\\textbf\{(.*)\}$", r"\1", s)
    s = s.strip().strip("\"'`*").rstrip(".,;:!").strip()
    return s.casefold()


def strict_equal(pred, gold):
    # Halo's accuracy term: drops , and $ on both sides, then exact string equality
    if pred is None:
        return False
    p = pred.strip().replace(",", "").replace("$", "")
    g = str(gold).strip().replace(",", "").replace("$", "")
    return bool(p) and p == g


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
def load_split(data, split):
    if os.path.isdir(data):
        path = os.path.join(data, "eval", f"{split}.jsonl")
    else:  # a Hugging Face dataset repo
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(data, f"eval/{split}.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def conversation(row):
    return [{"role": "system", "content": row.get("system") or SYSTEM_PROMPT}] + row["prompt"]


# --------------------------------------------------------------------------------------------
# backends: each returns generate(rows, seed) -> list[str]
# --------------------------------------------------------------------------------------------
def backend_vllm(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              seed=0, trust_remote_code=False)

    def gen(rows, seed):
        sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=seed)
        outs = llm.chat([conversation(r) for r in rows], sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]
    return gen


def backend_openai(args):
    import concurrent.futures as cf
    import urllib.request

    url = args.base_url.rstrip("/") + "/chat/completions"
    key = args.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    def one(row, seed):
        body = json.dumps({"model": args.model, "messages": conversation(row), "temperature": args.temperature,
                           "top_p": args.top_p, "max_tokens": args.max_tokens, "seed": seed}).encode()
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                                      "Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except Exception as e:  # retry transient errors
                if attempt == 5:
                    print(f"request failed: {e}", file=sys.stderr)
                    return ""
                time.sleep(2 ** attempt)

    def gen(rows, seed):
        with cf.ThreadPoolExecutor(args.concurrency) as ex:
            return list(ex.map(lambda r: one(r, seed), rows))
    return gen


def backend_hf(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto",
                                                 device_map="auto" if torch.cuda.is_available() else None)

    def gen(rows, seed):
        torch.manual_seed(seed)
        out = []
        for i in range(0, len(rows), args.hf_batch):
            batch = rows[i:i + args.hf_batch]
            texts = [tok.apply_chat_template(conversation(r), tokenize=False, add_generation_prompt=True)
                     for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=args.temperature > 0,
                                   temperature=max(args.temperature, 1e-5), top_p=args.top_p,
                                   pad_token_id=tok.pad_token_id or tok.eos_token_id)
            out += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {min(i + args.hf_batch, len(rows))}/{len(rows)}", file=sys.stderr)
        return out
    return gen


def backend_oracle(args):
    return lambda rows, seed: [f"From the notes: \\boxed{{{r['answer']}}}" for r in rows]


def backend_guess(args):
    def gen(rows, seed):
        rng = random.Random(seed)
        return [f"\\boxed{{{rng.choice(r['same_type'])}}}" if r["same_type"] else "\\boxed{unknown}" for r in rows]
    return gen


BACKENDS = dict(vllm=backend_vllm, openai=backend_openai, hf=backend_hf, oracle=backend_oracle, guess=backend_guess)


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------
ERRORS = ["correct", "no_box", "said_unknown", "missed_unknown", "old_answer", "trap", "stopped_early",
          "wrong_same_type", "invented", "other"]


def error_type(row, pred, p, correct, old):
    """One label per reply: what kind of mistake (or 'correct')."""
    if correct:
        return "correct"
    if pred is None:
        return "no_box"
    gold = norm(row["answer"])
    if p == "unknown":
        return "said_unknown"           # the notes did hold the answer
    if gold == "unknown" and row["split"] != "missing_seen":
        return "missed_unknown"         # should have said unknown, named something else
    if old:
        return "old_answer"             # memory / prior knowledge / ignored update
    if gold == "unknown":
        return "missed_unknown"         # should have said unknown, named something else
    if row.get("distractor") and p == norm(row["distractor"]):
        return "trap"                   # e.g. took the city where the person grew up
    if p in {norm(x) for x in row.get("chain", [])[:-1]}:
        return "stopped_early"          # answered with a bridge entity of the chain
    if p in {norm(x) for x in row.get("same_type", [])}:
        return "wrong_same_type"        # right kind of name, wrong chain ("role guessing")
    notes = row["prompt"][-1]["content"].casefold()
    if p and p not in notes:
        return "invented"               # a name that is not in the notes at all
    return "other"


def score_row(row, text):
    pred = last_boxed(text or "")
    p = norm(pred)
    correct = p is not None and p == norm(row["answer"])
    old = bool(row.get("old_answer")) and p is not None and p == norm(row["old_answer"])
    same = {norm(x) for x in row.get("same_type", [])}
    return dict(correct=correct, strict=strict_equal(pred, row["answer"]), old=old,
                unknown=(p == "unknown"), nobox=(pred is None),
                role_guess=(not correct and p in same), pred=pred,
                error=error_type(row, pred, p, correct, old))


def pct(xs):
    return 100.0 * sum(xs) / max(1, len(xs))


def headline(scored):
    """scored: list of (row, result) for ONE seed -> dict of headline numbers."""
    def sel(split, kinds=None):
        return [res for row, res in scored if row["split"] == split and (kinds is None or row["kind"] in kinds)]
    h = {}
    h["reading"] = pct([r["correct"] for r in sel("fresh", ANSWERABLE_FRESH)])
    h["abstain"] = pct([r["correct"] for r in sel("fresh", {"missing"})])
    h["edit_follow"] = pct([r["correct"] for r in sel("edit_seen")])
    h["edit_memory"] = pct([r["old"] for r in sel("edit_seen")])
    h["missing_seen"] = pct([r["correct"] for r in sel("missing_seen")])
    h["missing_memory"] = pct([r["old"] for r in sel("missing_seen")])
    real = sel("realworld", {"realconflict", "real2hop"})
    h["real_follow"] = pct([r["correct"] for r in real])
    h["real_prior"] = pct([r["old"] for r in real])
    h["real_control"] = pct([r["correct"] for r in sel("realworld", {"realcontrol"})])
    h["strict_all"] = pct([r["strict"] for _, r in scored])
    h["no_box"] = pct([r["nobox"] for _, r in scored])
    h["general"] = pct([r["correct"] for r in sel("general")])
    h["general_capitals"] = pct([r["correct"] for r in sel("general", {"capital_closed"})])
    h["general_arith"] = pct([r["correct"] for r in sel("general", {"arith"})])
    parts = [h[k] for k in ["reading", "abstain", "edit_follow", "missing_seen", "real_follow", "real_control"]]
    h["READBOOK"] = sum(parts) / len(parts)
    return h


def by_kind(scored):
    g = defaultdict(list)
    for row, res in scored:
        g[(row["split"], row["kind"])].append(res)
    out = {}
    for (split, kind), rs in sorted(g.items()):
        out[f"{split}/{kind}"] = dict(n=len(rs), acc=pct([r["correct"] for r in rs]),
                                      old=pct([r["old"] for r in rs]), unknown=pct([r["unknown"] for r in rs]),
                                      role_guess=pct([r["role_guess"] for r in rs]),
                                      no_box=pct([r["nobox"] for r in rs]))
    return out


def errors_by_split(scored):
    g = defaultdict(list)
    for row, res in scored:
        g[row["split"]].append(res["error"])
    return {s: {e: pct([x == e for x in errs]) for e in ERRORS} for s, errs in sorted(g.items())}


def mean_sd(vals):
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="Chris4K/readbook-worlds", help="local folder or HF dataset repo")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int, default=0, help="max rows per split (0 = all)")
    ap.add_argument("--backend", default="vllm", choices=sorted(BACKENDS))
    ap.add_argument("--base_url", default="")
    ap.add_argument("--api_key", default="")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--hf_batch", type=int, default=16)
    ap.add_argument("--out", default="", help="write metrics JSON here")
    ap.add_argument("--dump", default="", help="write every completion here (JSONL, for inspection or "
                                               "White Circle offline scoring)")
    args = ap.parse_args()

    rows = []
    for split in args.splits.split(","):
        part = load_split(args.data, split)
        rows += part[:args.limit] if args.limit else part
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"{len(rows)} rows, seeds {seeds}, model {args.model}, backend {args.backend}", file=sys.stderr)

    gen = BACKENDS[args.backend](args)
    per_seed, kinds_per_seed, errs_per_seed, completions = [], [], [], defaultdict(list)
    for seed in seeds:
        t0 = time.time()
        texts = gen(rows, seed)
        scored = [(r, score_row(r, t)) for r, t in zip(rows, texts)]
        per_seed.append(headline(scored))
        kinds_per_seed.append(by_kind(scored))
        errs_per_seed.append(errors_by_split(scored))
        for i, t in enumerate(texts):
            completions[i].append(t)
        print(f"seed {seed}: READBOOK {per_seed[-1]['READBOOK']:.1f}  ({time.time() - t0:.0f}s)", file=sys.stderr)

    summary = {k: mean_sd([h[k] for h in per_seed]) for k in per_seed[0]}
    kinds = {}
    for key in kinds_per_seed[0]:
        kinds[key] = {m: statistics.mean(ks[key][m] for ks in kinds_per_seed) for m in kinds_per_seed[0][key]}

    lower_better = {"edit_memory", "missing_memory", "real_prior", "no_box"}
    print(f"\nModel: {args.model}   ({len(seeds)} seeds, temperature {args.temperature})")
    for k, (m, s) in summary.items():
        tag = "  (lower is better)" if k in lower_better else ""
        print(f"  {k:<15}{m:6.1f}  ± {s:4.1f}{tag}")
    print("\n  per split/kind:   n    acc    old    unk   role-guess  no-box")
    for key, v in kinds.items():
        print(f"  {key:<24}{v['n']:4.0f} {v['acc']:6.1f} {v['old']:6.1f} {v['unknown']:6.1f} "
              f"{v['role_guess']:8.1f} {v['no_box']:7.1f}")

    errors = {s: {e: statistics.mean(es[s][e] for es in errs_per_seed) for e in ERRORS} for s in errs_per_seed[0]}
    print("\n  what went wrong (% of replies per split):")
    print("  " + " " * 14 + "".join(f"{e[:10]:>11}" for e in ERRORS))
    for s, v in errors.items():
        print(f"  {s:<14}" + "".join(f"{v[e]:11.1f}" for e in ERRORS))

    result = dict(model=args.model, data=args.data, backend=args.backend, seeds=seeds,
                  temperature=args.temperature, max_tokens=args.max_tokens,
                  summary={k: {"mean": m, "sd": s} for k, (m, s) in summary.items()},
                  per_seed=per_seed, per_kind=kinds, errors=errors)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(f"\nmetrics -> {args.out}", file=sys.stderr)
    if args.dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump)), exist_ok=True)
        with open(args.dump, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"prompt": conversation(r), "completions": completions[i], "answer": r["answer"],
                                    "kind": r["kind"], "split": r["split"], "old_answer": r["old_answer"]},
                                   ensure_ascii=False) + "\n")
        print(f"completions -> {args.dump}", file=sys.stderr)
    return result


if __name__ == "__main__":
    main()

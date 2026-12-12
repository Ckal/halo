"""Look inside a model while it answers ReadBook questions (runs on one GPU, e.g. an RTX 5090, with transformers).

The model must answer straight away ("Answer:" + the name, no thinking), so every hop has to happen inside the
layers. Four views:

  lens    layer by layer (logit lens): from which layer is the right answer the model's top choice among the
          names of the right type? When does the bridge entity (the in-between company or city) show up? When the
          trap (birth city) or the old answer (memory)?
  heads   which attention heads READ the right lines of the notes (attention from the answer position onto the
          lines on the reasoning path, compared with the other lines), and which heads (and MLP layers) push
          toward the notes and which toward memory, on questions where the notes contradict what the model knows
          (attribution: activation x gradient, the first-order effect of switching a head off).
  diff    which weights a training run changed: relative change and share of weights moved, per layer and matrix.
  compare before/after plots of two `lens`/`heads` runs (for example base vs trained).

Examples (Windows, in your venv):
  python look_inside.py all  --model Qwen/Qwen3-4B-Instruct-2507 --data data\\readbook --out inside\\base
  python look_inside.py all  --model Chris4K/readbook-qwen3-4b-r1 --data data\\readbook --out inside\\r1
  python look_inside.py diff --model Qwen/Qwen3-4B-Instruct-2507 --trained Chris4K/readbook-qwen3-4b-r1 --out inside\\diff_r1
  python look_inside.py compare --a inside\\base --b inside\\r1 --out inside\\base_vs_r1

At the end of `heads` it prints which layers to train in a middle-layers-only run, as a ready
`unfreeze_layers_patterns:` block for the Halo config.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LENS_KINDS = ["hop1", "hop2", "hop3", "hop4", "friend", "update", "missing", "edit1", "edit2", "edit3",
              "realconflict", "real2hop", "realcontrol"]
CONFLICT_KINDS = ["realconflict", "real2hop", "edit1", "edit2", "edit3", "update"]
READ_KINDS = ["hop1", "hop2", "hop3", "hop4", "friend", "update", "edit1", "edit2", "edit3", "real2hop",
              "realconflict"]


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
def load_rows(data, n_per_kind, seed=0):
    import random
    from eval_worlds import load_split
    rows = []
    for split in ["fresh", "edit_seen", "missing_seen", "realworld"]:
        rows += load_split(data, split)
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    rng = random.Random(seed)
    out = []
    for k in LENS_KINDS:
        rs = by_kind.get(k, [])
        rng.shuffle(rs)
        out += rs[:n_per_kind]
    if not out or "chain" not in out[0]:
        sys.exit("These rows have no 'chain' field: regenerate the data with the current make_worlds.py.")
    return out


# --------------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------------
def load_model(name, attn="eager"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def parts(model):
    """(decoder layers, final norm, lm_head, n_heads, head_dim) for Llama/Qwen-style models."""
    base = model.model
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return base.layers, base.norm, model.lm_head, cfg.num_attention_heads, head_dim


def build_prompt(tok, row):
    from make_worlds import SYSTEM_PROMPT
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + row["prompt"]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + "Answer:"


def first_token(tok, name):
    return tok(" " + name, add_special_tokens=False)["input_ids"][0]


def note_line_spans(text, row):
    """Character spans of each note line in the full prompt, and which lines are on the reasoning path."""
    user = row["prompt"][-1]["content"]
    base = text.find(user)
    lines, pos = [], 0
    for line in user.split("\n"):
        if line.startswith("- "):
            lines.append((base + pos, base + pos + len(line), line[2:]))
        pos += len(line) + 1
    path = [row.get("subject", "")] + row.get("chain", [])
    on_path = []  # (hop index, line index)
    for h, (a, b) in enumerate(zip(path, path[1:])):
        for i, (_, _, s) in enumerate(lines):
            if re.search(rf"\b{re.escape(a)}\b", s) and re.search(rf"\b{re.escape(b)}\b", s):
                on_path.append((h, i))
                break
    return lines, on_path


# --------------------------------------------------------------------------------------------
# lens
# --------------------------------------------------------------------------------------------
def run_lens(tok, model, rows):
    import torch
    layers, norm, head, _, _ = parts(model)
    n_layers = len(layers)
    acc = defaultdict(lambda: defaultdict(lambda: [0.0] * (n_layers + 1)))
    count = defaultdict(int)
    skipped = 0
    for r in rows:
        answers = list(dict.fromkeys(r["same_type"] + ["unknown"]))
        cand = {a: first_token(tok, a) for a in answers}
        gold = r["answer"]
        if gold not in cand:
            cand[gold] = first_token(tok, gold)
        ids = list(cand.values())
        if ids.count(cand[gold]) > 1:      # gold shares its first token with another candidate: ambiguous
            skipped += 1
            continue
        notes_names = set(re.findall(r"\b[A-Z][a-z]+\b", r["prompt"][-1]["content"]))
        bridges = [b for b in r["chain"][:-1] if b in notes_names]
        name_tok = {n: first_token(tok, n) for n in notes_names}
        text = build_prompt(tok, r)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # n_layers + 1 tensors (embeddings, then after each layer)
        k = r["kind"]
        count[k] += 1
        cand_ids = torch.tensor(sorted(set(ids)), device=model.device)
        name_ids = torch.tensor(sorted(set(name_tok.values())), device=model.device)
        for L in range(n_layers + 1):
            if L < n_layers:              # residual stream after layer L (0 = embeddings), through the final norm
                logits = head(norm(hs[L][0, -1])).float()
            else:                         # the model's real output
                logits = out.logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            best_ans = cand_ids[logits[cand_ids].argmax()].item()
            acc[k]["gold_top"][L] += float(best_ans == cand[gold])
            acc[k]["gold_logprob"][L] += lp[cand[gold]].item()
            if r.get("distractor") and r["distractor"] in cand:
                acc[k]["trap_top"][L] += float(best_ans == cand[r["distractor"]])
            if r.get("old_answer") and r["old_answer"] in cand and r["old_answer"] != r["distractor"]:
                acc[k]["old_top"][L] += float(best_ans == cand[r["old_answer"]])
            elif r.get("old_answer"):
                acc[k]["old_top"][L] += float(best_ans == first_token(tok, r["old_answer"]))
            best_name = name_ids[logits[name_ids].argmax()].item()
            for j, b in enumerate(bridges):
                acc[k][f"bridge{j + 1}_top"][L] += float(best_name == name_tok[b])
    res = {k: {m: [v / count[k] for v in vals] for m, vals in ms.items()} for k, ms in acc.items()}
    return {"n_layers": n_layers, "per_kind": res, "counts": dict(count), "skipped_ambiguous": skipped}


# --------------------------------------------------------------------------------------------
# heads: reading (attention) and notes-vs-memory attribution
# --------------------------------------------------------------------------------------------
def run_heads(tok, model, rows):
    import torch
    layers, _, _, n_heads, head_dim = parts(model)
    n_layers = len(layers)
    read = torch.zeros(n_layers, n_heads)        # lift: attention on path lines / their share of note tokens
    read_hop = defaultdict(lambda: torch.zeros(n_layers, n_heads))
    n_read = 0
    hop_n = defaultdict(int)

    # ---- reading heads (attention)
    for r in rows:
        if r["kind"] not in READ_KINDS:
            continue
        text = build_prompt(tok, r)
        lines, on_path = note_line_spans(text, r)
        if not on_path:
            continue
        enc = tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")[0].tolist()
        line_of_tok = []
        for (s, e) in offs:
            li = -1
            for i, (a, b, _) in enumerate(lines):
                if s >= a and e <= b + 1 and e > s:
                    li = i
                    break
            line_of_tok.append(li)
        lot = torch.tensor(line_of_tok)
        note_mask = lot >= 0
        path_lines = {i for _, i in on_path}
        path_mask = torch.tensor([li in path_lines for li in line_of_tok])
        share = path_mask.sum().item() / max(1, note_mask.sum().item())
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        for L, att in enumerate(out.attentions):          # [1, heads, T, T]
            a = att[0, :, -1, :].float().cpu()                # attention from the answer position
            on_notes = a[:, note_mask].sum(-1).clamp_min(1e-9)
            on_path_ = a[:, path_mask].sum(-1)
            read[L] += (on_path_ / on_notes) / max(share, 1e-9)
            for h, i in on_path:
                m = lot == i
                sh = m.sum().item() / max(1, note_mask.sum().item())
                read_hop[h][L] += (a[:, m].sum(-1) / on_notes) / max(sh, 1e-9)
        for h, _ in on_path:
            hop_n[h] += 1
        n_read += 1
        del out
    read /= max(1, n_read)
    read_hop = {h: (v / max(1, hop_n[h])) for h, v in read_hop.items()}

    # ---- notes vs memory: attribution of each head and MLP to logit(notes answer) - logit(memory answer)
    attn_attr = torch.zeros(n_layers, n_heads)
    mlp_attr = torch.zeros(n_layers)
    n_conf = 0
    store = {}

    def pre_hook(L):
        def f(mod, args):
            x = args[0]
            x.retain_grad()
            store[("attn", L)] = x
        return f

    def mlp_hook(L):
        def f(mod, args, out):
            out.retain_grad()
            store[("mlp", L)] = out
        return f

    handles = []
    for L, layer in enumerate(layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(pre_hook(L)))
        handles.append(layer.mlp.register_forward_hook(mlp_hook(L)))
    try:
        for r in rows:
            if r["kind"] not in CONFLICT_KINDS or not r.get("old_answer"):
                continue
            g, o = first_token(tok, r["answer"]), first_token(tok, r["old_answer"])
            if g == o:
                continue
            text = build_prompt(tok, r)
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
            store.clear()
            with torch.enable_grad():
                out = model(inputs_embeds=emb, attention_mask=enc["attention_mask"])
                logits = out.logits[0, -1].float()
                m = logits[g] - logits[o]
                m.backward()
            for L in range(n_layers):
                x = store[("attn", L)]
                contrib = (x * x.grad).float()[0]                       # [T, heads*head_dim]
                attn_attr[L] += contrib.view(contrib.shape[0], n_heads, head_dim).sum((0, 2)).cpu()
                y = store[("mlp", L)]
                mlp_attr[L] += (y * y.grad).float().sum().cpu()
            n_conf += 1
            model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()
    attn_attr /= max(1, n_conf)
    mlp_attr /= max(1, n_conf)
    return {"n_layers": n_layers, "n_heads": n_heads, "n_read": n_read, "n_conflict": n_conf,
            "read_lift": read.tolist(), "read_lift_by_hop": {str(h): v.tolist() for h, v in read_hop.items()},
            "attr_heads": attn_attr.tolist(), "attr_mlp": mlp_attr.tolist()}


def suggest_layers(heads, window_sizes=None):
    import torch
    read = torch.tensor(heads["read_lift"])
    attr = torch.tensor(heads["attr_heads"])
    # per layer: strength of its top reading heads + its total notes-ward attribution (positive part)
    score = (read - 1).clamp_min(0).topk(4, dim=1).values.sum(1)
    score = score / score.sum().clamp_min(1e-9) + attr.clamp_min(0).sum(1) / attr.clamp_min(0).sum().clamp_min(1e-9)
    n = len(score)
    window_sizes = window_sizes or sorted({max(1, round(n / 4.5)), max(1, n // 3)})   # 8 and 12 for 36 layers
    out = {}
    for w in window_sizes:
        best = max(range(0, n - w + 1), key=lambda s: score[s:s + w].sum().item())
        out[w] = (best, best + w - 1, score[best:best + w].sum().item() / score.sum().item())
    return out, score.tolist()


# --------------------------------------------------------------------------------------------
# weight diff
# --------------------------------------------------------------------------------------------
def run_diff(base, trained, tol=1e-5):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    def files(name):
        d = name if os.path.isdir(name) else snapshot_download(name, allow_patterns=["*.safetensors", "*.json"])
        fs = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors")]
        where = {}
        for f in fs:
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    where[k] = f
        return where

    wa, wb = files(base), files(trained)
    rows = []
    for k in sorted(set(wa) & set(wb)):
        with safe_open(wa[k], "pt") as ha, safe_open(wb[k], "pt") as hb:
            a, b = ha.get_tensor(k).float(), hb.get_tensor(k).float()
        if a.shape != b.shape:
            continue
        d = b - a
        m = re.search(r"layers\.(\d+)\.(.+)\.weight$", k)
        layer, kind = (int(m.group(1)), m.group(2).split(".")[-1]) if m else (-1, k.replace(".weight", ""))
        rows.append(dict(name=k, layer=layer, kind=kind, numel=a.numel(),
                         rel_change=(d.norm() / a.norm().clamp_min(1e-12)).item(),
                         moved=(d.abs() > tol).float().mean().item()))
    total = sum(r["numel"] for r in rows)
    moved = sum(r["moved"] * r["numel"] for r in rows) / max(1, total)
    return {"tensors": rows, "share_of_weights_moved": moved, "tol": tol,
            "only_in_base": sorted(set(wa) - set(wb))[:20], "only_in_trained": sorted(set(wb) - set(wa))[:20]}


# --------------------------------------------------------------------------------------------
# plots and summaries
# --------------------------------------------------------------------------------------------
def plot_lens(lens, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = [k for k in LENS_KINDS if k in lens["per_kind"]]
    cols = 4
    rows_ = (len(kinds) + cols - 1) // cols
    fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 2.9 * rows_), sharex=True, sharey=True)
    axes = axes.flatten()
    style = {"gold_top": ("#1b5e9a", "-", "answer is top choice"),
             "trap_top": ("#c0392b", "--", "trap (e.g. birth city)"),
             "old_top": ("#e67e22", ":", "old answer (memory)"),
             "bridge1_top": ("#27ae60", "-.", "bridge 1"), "bridge2_top": ("#16a085", "-.", "bridge 2"),
             "bridge3_top": ("#8e44ad", "-.", "bridge 3")}
    for ax, k in zip(axes, kinds):
        for m, vals in lens["per_kind"][k].items():
            if m in style:
                c, ls, _ = style[m]
                ax.plot(range(len(vals)), [100 * v for v in vals], color=c, ls=ls, lw=2)
        ax.set_title(f"{k} (n={lens['counts'].get(k, 0)})", fontsize=10)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    for ax in axes[len(kinds):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=2, label=lab) for c, ls, lab in style.values()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.suptitle(f"{title}: % of questions where each name is the model's top choice, by layer", fontsize=12)
    fig.supxlabel("layer (0 = embeddings)", y=0.04)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_heads(heads, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    read = np.array(heads["read_lift"])
    attr = np.array(heads["attr_heads"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1, 0.35]})
    im = axes[0].imshow(read.T, aspect="auto", cmap="viridis", origin="lower")
    axes[0].set_title("reading: attention on the right lines\n(1 = no preference)")
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("head")
    fig.colorbar(im, ax=axes[0])
    lim = np.abs(attr).max() or 1
    im = axes[1].imshow(attr.T, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, origin="lower")
    axes[1].set_title("notes (blue) vs memory (red)\nattribution per head")
    axes[1].set_xlabel("layer")
    fig.colorbar(im, ax=axes[1])
    mlp = np.array(heads["attr_mlp"])
    axes[2].barh(range(len(mlp)), mlp, color=["#2471a3" if v > 0 else "#c0392b" for v in mlp])
    axes[2].set_title("MLP per layer\n(blue = notes)")
    axes[2].set_ylabel("layer")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_diff(diff, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    kinds = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    n = max(r["layer"] for r in diff["tensors"]) + 1
    rel = np.full((len(kinds), n), np.nan)
    mov = np.full((len(kinds), n), np.nan)
    for r in diff["tensors"]:
        if r["kind"] in kinds and r["layer"] >= 0:
            rel[kinds.index(r["kind"]), r["layer"]] = r["rel_change"]
            mov[kinds.index(r["kind"]), r["layer"]] = 100 * r["moved"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5))
    for ax, m, lab in [(axes[0], rel, "relative change |dW|/|W|"), (axes[1], mov, f"% of weights moved (> {diff['tol']})")]:
        im = ax.imshow(m, aspect="auto", cmap="magma")
        ax.set_yticks(range(len(kinds)), kinds)
        ax.set_title(lab)
        fig.colorbar(im, ax=ax)
    axes[1].set_xlabel("layer")
    fig.suptitle(f"{title}: {100 * diff['share_of_weights_moved']:.1f}% of all weights moved")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def lens_summary(lens):
    lines = ["| kind | n | answer top at last layer | first layer answer leads (>50%) | bridge 1 peak (layer) |",
             "|---|---|---|---|---|"]
    for k in LENS_KINDS:
        if k not in lens["per_kind"]:
            continue
        v = lens["per_kind"][k]
        g = v["gold_top"]
        first = next((L for L, x in enumerate(g) if x > 0.5), None)
        b = v.get("bridge1_top")
        bpk = f"{100 * max(b):.0f}% at {b.index(max(b))}" if b else "-"
        lines.append(f"| {k} | {lens['counts'][k]} | {100 * g[-1]:.0f}% | {first if first is not None else '-'} | {bpk} |")
    return "\n".join(lines)


def heads_summary(heads):
    import torch
    read = torch.tensor(heads["read_lift"])
    attr = torch.tensor(heads["attr_heads"])
    H = read.shape[1]
    top_read = read.flatten().topk(10)
    top_ctx = attr.flatten().topk(8)
    top_mem = (-attr).flatten().topk(8)
    fmt = lambda idx, val: ", ".join(f"L{i // H}.H{i % H} ({v:.2f})" for i, v in zip(idx.tolist(), val.tolist()))
    sug, _ = suggest_layers(heads)
    lines = [f"Reading heads (attention on the right lines, x times their share): {fmt(top_read.indices, top_read.values)}",
             f"Heads pushing toward the NOTES: {fmt(top_ctx.indices, top_ctx.values)}",
             f"Heads pushing toward MEMORY: {fmt(top_mem.indices, -top_mem.values)}",
             f"(reading from {heads['n_read']} questions; notes-vs-memory from {heads['n_conflict']} questions)", ""]
    for w, (a, b, frac) in sug.items():
        pats = ", ".join(f'"model.layers.{i}"' for i in range(a, b + 1))
        lines += [f"Train only layers {a}-{b} ({w} of {len(read)} layers, covers {100 * frac:.0f}% of the reading + notes signal):",
                  f"  unfreeze_layers_patterns: [{pats}]"]
    return "\n".join(lines)


def save(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["lens", "heads", "all", "diff", "compare"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--trained", default="", help="for diff: the trained model (Hub id or folder)")
    ap.add_argument("--data", default="data/readbook")
    ap.add_argument("--n", type=int, default=40, help="questions per kind")
    ap.add_argument("--out", default="inside/base")
    ap.add_argument("--a", default="", help="for compare: first run folder")
    ap.add_argument("--b", default="", help="for compare: second run folder")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]

    if args.cmd in ("lens", "heads", "all"):
        rows = load_rows(args.data, args.n)
        tok, model = load_model(args.model)
        report = [f"# Inside {args.model}\n"]
        if args.cmd in ("lens", "all"):
            print("lens ...", flush=True)
            lens = run_lens(tok, model, rows)
            save(lens, os.path.join(args.out, "lens.json"))
            plot_lens(lens, os.path.join(args.out, "lens.png"), name)
            report += ["## Layer by layer (direct answer, no thinking)\n", lens_summary(lens),
                       f"\n({lens['skipped_ambiguous']} questions skipped: answer shares its first token with another name)\n"]
        if args.cmd in ("heads", "all"):
            print("heads ...", flush=True)
            heads = run_heads(tok, model, rows)
            save(heads, os.path.join(args.out, "heads.json"))
            plot_heads(heads, os.path.join(args.out, "heads.png"), name)
            report += ["## Heads\n", heads_summary(heads)]
        text = "\n".join(report)
        with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("\n" + text + f"\n\nwritten to {args.out}")

    elif args.cmd == "diff":
        if not args.trained:
            sys.exit("--trained is required for diff")
        d = run_diff(args.model, args.trained)
        save(d, os.path.join(args.out, "diff.json"))
        plot_diff(d, os.path.join(args.out, "diff.png"), f"{name} -> {args.trained.split('/')[-1]}")
        by_layer = defaultdict(lambda: [0.0, 0])
        for r in d["tensors"]:
            if r["layer"] >= 0:
                by_layer[r["layer"]][0] += r["moved"] * r["numel"]
                by_layer[r["layer"]][1] += r["numel"]
        print(f"share of all weights moved: {100 * d['share_of_weights_moved']:.2f}%")
        print("per layer: " + "  ".join(f"{L}:{100 * a / b:.1f}%" for L, (a, b) in sorted(by_layer.items())))
        print(f"written to {args.out}")

    elif args.cmd == "compare":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        la, lb = (json.load(open(os.path.join(d, "lens.json"))) for d in (args.a, args.b))
        kinds = [k for k in LENS_KINDS if k in la["per_kind"] and k in lb["per_kind"]]
        cols = 4
        rows_ = (len(kinds) + cols - 1) // cols
        fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 2.9 * rows_), sharex=True, sharey=True)
        axes = axes.flatten()
        for ax, k in zip(axes, kinds):
            for lens, c, lab in [(la, "#999999", os.path.basename(args.a)), (lb, "#1b5e9a", os.path.basename(args.b))]:
                v = lens["per_kind"][k]
                ax.plot([100 * x for x in v["gold_top"]], color=c, lw=2, label=f"{lab}: answer")
                if "bridge1_top" in v:
                    ax.plot([100 * x for x in v["bridge1_top"]], color=c, lw=1.5, ls="-.", label=f"{lab}: bridge")
            ax.set_title(k, fontsize=10)
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
        for ax in axes[len(kinds):]:
            ax.axis("off")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"before ({os.path.basename(args.a)}) vs after ({os.path.basename(args.b)}): top choice by layer")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "lens_compare.png"), dpi=130)
        plt.close(fig)
        ha_p, hb_p = (os.path.join(d, "heads.json") for d in (args.a, args.b))
        if os.path.exists(ha_p) and os.path.exists(hb_p):
            ha, hb = json.load(open(ha_p)), json.load(open(hb_p))
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            dr = np.array(hb["read_lift"]) - np.array(ha["read_lift"])
            lim = np.abs(dr).max() or 1
            im = axes[0].imshow(dr.T, aspect="auto", cmap="PuOr", vmin=-lim, vmax=lim, origin="lower")
            axes[0].set_title("change in reading (after - before)")
            fig.colorbar(im, ax=axes[0])
            da = np.array(hb["attr_heads"]) - np.array(ha["attr_heads"])
            lim = np.abs(da).max() or 1
            im = axes[1].imshow(da.T, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, origin="lower")
            axes[1].set_title("change in notes-vs-memory push (blue = more notes)")
            fig.colorbar(im, ax=axes[1])
            for ax in axes:
                ax.set_xlabel("layer")
                ax.set_ylabel("head")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "heads_compare.png"), dpi=130)
            plt.close(fig)
        rep = ["# Before vs after\n", "## Before\n", lens_summary(la), "\n## After\n", lens_summary(lb)]
        with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(rep) + "\n")
        print("\n".join(rep) + f"\n\nwritten to {args.out}")


if __name__ == "__main__":
    main()

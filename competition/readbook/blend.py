"""Blend a trained model with its base model, weight by weight: new = base + alpha * (trained - base).

alpha 1.0 is the trained model, 0.0 the base. In-between values often keep most of what training taught
while giving back what it broke ("WiSE-FT", Wortsman et al. 2022). It costs no training: a few minutes on
the CPU, one tensor at a time (needs about 2 x 8 GB of disk, little RAM).

  python blend.py --trained Chris4K/readbook-qwen3-4b-r1 --alpha 0.7 --out blends\\r1-a70
  python blend.py --trained Chris4K/readbook-qwen3-4b-r1 --alpha 0.7 --out blends\\r1-a70 --push Chris4K/readbook-qwen3-4b-r1-a70

Then score it like any model: modal run modal_eval.py --models Chris4K/readbook-qwen3-4b-r1-a70
"""

import argparse
import os
import shutil

from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def local(name):
    if os.path.isdir(name):
        return name
    return snapshot_download(name, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--trained", required=True)
    ap.add_argument("--alpha", type=float, default=0.7, help="share of the training change to keep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", default="", help="Hub repo id to upload to (private)")
    args = ap.parse_args()

    db, dt = local(args.base), local(args.trained)
    base_where = {}
    for f in os.listdir(db):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(db, f), "pt") as h:
                for k in h.keys():
                    base_where[k] = os.path.join(db, f)
    os.makedirs(args.out, exist_ok=True)
    n_mixed = n_copied = 0
    for f in sorted(os.listdir(dt)):
        src = os.path.join(dt, f)
        if f.endswith(".safetensors"):
            out = {}
            with safe_open(src, "pt") as ht:
                meta = ht.metadata()
                for k in ht.keys():
                    t = ht.get_tensor(k)
                    if k in base_where:
                        with safe_open(base_where[k], "pt") as hb:
                            b = hb.get_tensor(k)
                        if b.shape == t.shape:
                            t = (b.float() + args.alpha * (t.float() - b.float())).to(t.dtype)
                            n_mixed += 1
                            out[k] = t
                            continue
                    n_copied += 1
                    out[k] = t
            save_file(out, os.path.join(args.out, f), metadata=meta or {"format": "pt"})
            print(f"  {f}: {len(out)} tensors")
        elif os.path.isfile(src):
            shutil.copy(src, os.path.join(args.out, f))
    with open(os.path.join(args.out, "BLEND.md"), "w") as fh:
        fh.write(f"base + {args.alpha} x (trained - base)\n\nbase: {args.base}\ntrained: {args.trained}\n")
    print(f"blended {n_mixed} tensors (alpha {args.alpha}), copied {n_copied} unchanged -> {args.out}")
    if args.push:
        api = HfApi()
        api.create_repo(args.push, private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.push, commit_message=f"blend alpha {args.alpha}")
        print(f"uploaded -> https://huggingface.co/{args.push} (private)")


if __name__ == "__main__":
    main()

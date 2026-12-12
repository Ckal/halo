"""Evaluate models on ReadBook with Modal: one H100 container per model, all seeds, in parallel.

  modal run modal_eval.py                                           # the base model, 3 seeds
  modal run modal_eval.py --models Qwen/Qwen3-4B-Instruct-2507,Chris4K/readbook-qwen3-4b-r1
  modal run modal_eval.py --models ... --limit 50                   # quick look, 50 rows per split

Runs eval_worlds.py (the same script the judges run) inside Halo's own vLLM image, so the numbers match a
rerun on the Halo stack. Writes to ./results/: one JSON per model, every completion as JSONL (for White
Circle offline scoring), and compare.md, a table of base vs trained.

Needs: pip install modal ; modal setup ; modal secret create huggingface-secret HF_TOKEN=hf_...
"""

import json
import os

import modal

HALO = "1.3.1"
HERE = os.path.dirname(os.path.abspath(__file__))

app = modal.App("readbook-eval")

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO}")
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "VLLM_SERVER_DEV_MODE": "0", "PYTHONUNBUFFERED": "1"})
    .add_local_file(os.path.join(HERE, "make_worlds.py"), "/app/make_worlds.py")
    .add_local_file(os.path.join(HERE, "eval_worlds.py"), "/app/eval_worlds.py")
)
cache = modal.Volume.from_name("readbook-cache", create_if_missing=True, version=2)

HEADLINE = ["READBOOK", "reading", "abstain", "edit_follow", "edit_memory", "missing_seen", "missing_memory",
            "real_follow", "real_prior", "real_control", "general", "general_capitals", "general_arith", "no_box"]
LOWER_BETTER = {"edit_memory", "missing_memory", "real_prior", "no_box"}


@app.function(image=image, gpu="H100", volumes={"/cache": cache},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=2 * 3600)
def evaluate(model: str, seeds: str, data: str, limit: int, temperature: float, max_tokens: int) -> dict:
    import subprocess
    safe = model.replace("/", "__")
    out, dump = f"/tmp/{safe}.json", f"/tmp/{safe}.completions.jsonl"
    cmd = ["python3", "/app/eval_worlds.py", "--model", model, "--data", data, "--seeds", seeds,
           "--temperature", str(temperature), "--max_tokens", str(max_tokens), "--out", out, "--dump", dump]
    if limit:
        cmd += ["--limit", str(limit)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd="/app")
    cache.commit()
    with open(out) as f:
        metrics = json.load(f)
    with open(dump) as f:
        completions = f.read()
    return {"metrics": metrics, "completions": completions}


def table(results):
    names = [r["metrics"]["model"] for r in results]
    lines = ["| metric | " + " | ".join(n.split("/")[-1] for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for k in HEADLINE:
        cells = []
        for r in results:
            s = r["metrics"]["summary"][k]
            cells.append(f"{s['mean']:.1f} ± {s['sd']:.1f}")
        lines.append(f"| {k}{' (lower is better)' if k in LOWER_BETTER else ''} | " + " | ".join(cells) + " |")
    lines += ["", "Per split and kind (accuracy %, mean over seeds):", "",
              "| split/kind | " + " | ".join(n.split("/")[-1] for n in names) + " |",
              "|---|" + "---|" * len(names)]
    for key in results[0]["metrics"]["per_kind"]:
        cells = [f"{r['metrics']['per_kind'][key]['acc']:.1f}" for r in results]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3-4B-Instruct-2507", seeds: str = "0,1,2",
         data: str = "Chris4K/readbook-worlds", limit: int = 0, temperature: float = 0.7, max_tokens: int = 768):
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    jobs = [(m, seeds, data, limit, temperature, max_tokens) for m in model_list]
    results = list(evaluate.starmap(jobs))

    os.makedirs("results", exist_ok=True)
    for r in results:
        safe = r["metrics"]["model"].replace("/", "__")
        with open(f"results/{safe}.json", "w") as f:
            json.dump(r["metrics"], f, indent=1)
        with open(f"results/{safe}.completions.jsonl", "w", encoding="utf-8") as f:
            f.write(r["completions"])
    md = table(results)
    with open("results/compare.md", "w", encoding="utf-8") as f:
        f.write(f"# ReadBook results\n\nseeds {seeds}, temperature {temperature}, data {data}"
                f"{f', {limit} rows per split' if limit else ''}\n\n{md}\n")
    print("\n" + md + "\n\nwritten: results/compare.md and one JSON + completions file per model")

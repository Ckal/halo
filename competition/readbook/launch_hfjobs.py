"""Run Halo online GRPO on Hugging Face Jobs: a vLLM rollout server and the trainer, side by side.

This follows Halo's own recipe (human-docs/huggingface-jobs.md, "Online GRPO in a network group"):
two jobs in one network group, the trainer reaches the server as "<prefix>vllm:8000".

  python launch_hfjobs.py --shipped_smoke --wait                 # 1. prove the setup with Halo's 3-step GSM8K smoke
  python launch_hfjobs.py --config readbook-qwen3-4b.yaml --run r1 --wait
  python launch_hfjobs.py --config readbook-qwen3-4b-wc.yaml --run r2 --wait   # needs WHITECIRCLE_API_KEY

White Circle helpers (run Halo's own tools as a small CPU job, so you need no Docker on Windows):
  python launch_hfjobs.py --create_policies ENV_ID --dry_policies    # show what would be created
  python launch_hfjobs.py --create_policies ENV_ID                   # create them; the log prints the policy ids
  python launch_hfjobs.py --score_offline results/X.completions.jsonl --config readbook-qwen3-4b-wc.yaml

What it does:
  1. uploads your config into the dataset repo (folder halo/), which the trainer job mounts read-only
  2. starts the vLLM server job, then the trainer job
  3. with --wait: follows the trainer, and cancels the server when the trainer stops (so you do not pay for an
     idle GPU). If you close the window, the server still stops at its --timeout.

The trained model is pushed (private) to <user>/readbook-qwen3-4b-<run>; checkpoints also land in your bucket.
Needs: pip install -U "huggingface_hub>=1.8.0" ; hf auth login (token with job.write and repo.write).
"""

import argparse
import os
import sys
import time

from huggingface_hub import (HfApi, Volume, cancel_job, fetch_job_logs, get_token, inspect_job, run_job)

HALO = "1.3.1"
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO}"
DONE = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="readbook-qwen3-4b.yaml")
    ap.add_argument("--run", default="r1", help="short run name, used for job, model and folder names")
    ap.add_argument("--user", default=os.environ.get("HF_USER", "Chris4K"))
    ap.add_argument("--dataset", default="", help="default: <user>/readbook-worlds")
    ap.add_argument("--bucket", default="", help="default: <user>/readbook-runs (create it once: "
                                                   "hf buckets create readbook-runs --private --exist-ok)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="must match model_name_or_path")
    ap.add_argument("--flavor", default="h200", help="trainer flavor (1 GPU); see: hf jobs hardware")
    ap.add_argument("--vllm_flavor", default="h200")
    ap.add_argument("--timeout", default="4h", help="hard stop for both jobs")
    ap.add_argument("--max_steps", type=int, default=0, help="override max_steps (0 = keep the config's)")
    ap.add_argument("--shipped_smoke", action="store_true",
                    help="run Halo's own 3-step GSM8K smoke config instead of ours (tests the setup only)")
    ap.add_argument("--no_push", action="store_true", help="do not push the trained model to the Hub")
    ap.add_argument("--wait", action="store_true", help="follow the trainer and stop the server when it ends")
    ap.add_argument("--dry_run", action="store_true", help="print the two jobs, start nothing")
    ap.add_argument("--create_policies", default="", metavar="ENV_ID",
                    help="create the White Circle policies of --policies in this environment, then exit")
    ap.add_argument("--policies", default="readbook-policies.json")
    ap.add_argument("--region", default="us", choices=["us", "eu"])
    ap.add_argument("--dry_policies", action="store_true", help="with --create_policies: only show the plan")
    ap.add_argument("--score_offline", default="", metavar="JSONL",
                    help="score a completions file (from modal_eval.py) with the reward terms of --config")
    ap.add_argument("--cpu_flavor", default="cpu-upgrade")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        sys.exit("Run `hf auth login` first (token needs job.write and repo.write).")
    dataset = args.dataset or f"{args.user}/readbook-worlds"
    bucket = args.bucket or f"{args.user}/readbook-runs"
    group = f"readbook-{args.run}"
    hub_model = f"{args.user}/readbook-qwen3-4b-{args.run}"

    if args.create_policies or args.score_offline:
        return tool_job(args, token, dataset, bucket)

    # ---------------- trainer command
    trainer_args = [
        '--vllm_server_host="${HF_NETWORK_GROUP_PREFIX}vllm"',
        "--vllm_server_port=8000",
        f"--output_dir=/outputs/{args.run}",
    ]
    if args.shipped_smoke:
        config_path = "examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml"   # inside the image
        trainer_args += ["--vllm_server_timeout=1800"]
    else:
        config_path = f"/readbook/halo/{os.path.basename(args.config)}"
        if not args.no_push:
            trainer_args += ["--push_to_hub=true", f"--hub_model_id={hub_model}", "--hub_private_repo=true"]
    if args.max_steps:
        trainer_args.append(f"--max_steps={args.max_steps}")
    trainer_cmd = (f"uvx whitehalo=={HALO} launch grpo/online {config_path} --nproc 1 -- "
                   + " ".join(trainer_args))

    vllm_cmd = ["vllm", "serve", args.model, "--port", "8000", "--dtype", "auto",
                "--weight-transfer-config", '{"backend":"nccl"}',
                "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                "--enable-prefix-caching"]

    secrets = {"HF_TOKEN": token}
    wc = os.environ.get("WHITECIRCLE_API_KEY")
    if wc:
        secrets["WHITECIRCLE_API_KEY"] = wc
    elif "wc" in os.path.basename(args.config) and not args.shipped_smoke:
        sys.exit("This config uses White Circle: set WHITECIRCLE_API_KEY first (set WHITECIRCLE_API_KEY=wc...).")

    volumes = [Volume(type="bucket", source=bucket, mount_path="/outputs")]
    if not args.shipped_smoke:
        volumes.append(Volume(type="dataset", source=dataset, mount_path="/readbook"))

    print(f"network group : {group}")
    print(f"vLLM job      : {args.vllm_flavor}  {VLLM_IMAGE}\n                {' '.join(vllm_cmd)}")
    print(f"trainer job   : {args.flavor}  {TRAIN_IMAGE}\n                {trainer_cmd}")
    print(f"outputs       : hf://buckets/{bucket}/{args.run}" + ("" if args.no_push or args.shipped_smoke
                                                                  else f"   model -> {hub_model} (private)"))
    if args.dry_run:
        return

    # ---------------- 1. put the config where the trainer can read it
    if not args.shipped_smoke:
        api = HfApi(token=token)
        api.upload_file(path_or_fileobj=args.config, path_in_repo=f"halo/{os.path.basename(args.config)}",
                        repo_id=dataset, repo_type="dataset", commit_message=f"config for run {args.run}")
        print(f"uploaded {args.config} -> {dataset}/halo/")

    # ---------------- 2. start the server, then the trainer
    vjob = run_job(image=VLLM_IMAGE, command=vllm_cmd, flavor=args.vllm_flavor, timeout=args.timeout,
                   name=f"{group}-vllm", network_group=group, network_aliases=["vllm"],
                   env={"VLLM_SERVER_DEV_MODE": "1"}, secrets={"HF_TOKEN": token}, token=token)
    print(f"vLLM job      : {vjob.id}  {vjob.url}")
    tjob = run_job(image=TRAIN_IMAGE, command=["bash", "-lc", trainer_cmd], flavor=args.flavor,
                   timeout=args.timeout, name=f"{group}-trainer", network_group=group, secrets=secrets,
                   env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, volumes=volumes, token=token)
    print(f"trainer job   : {tjob.id}  {tjob.url}")
    print(f"\nlogs:   hf jobs logs {tjob.id}\nstop:   hf jobs cancel {tjob.id}  and  hf jobs cancel {vjob.id}")

    if not args.wait:
        print("\nNot waiting. Remember to cancel the vLLM job when training ends (or it runs to its timeout).")
        return

    # ---------------- 3. follow the trainer, then stop the server
    try:
        for line in fetch_job_logs(job_id=tjob.id, follow=True, token=token):
            print(line, flush=True)
    except Exception as e:  # the log stream can drop; fall back to polling
        print(f"(log stream ended: {e}); polling status ...")
    while True:
        stage = str(inspect_job(job_id=tjob.id, token=token).status.stage)
        stage = stage.split(".")[-1]
        if stage in DONE:
            break
        time.sleep(30)
    print(f"\ntrainer finished: {stage}")
    try:
        cancel_job(job_id=vjob.id, token=token)
        print("vLLM job cancelled.")
    except Exception as e:
        print(f"could not cancel the vLLM job ({e}); run: hf jobs cancel {vjob.id}")
    if stage != "COMPLETED":
        sys.exit(1)


def tool_job(args, token, dataset, bucket):
    """A one-off CPU job in the Halo image: create White Circle policies, or score completions offline."""
    wc = os.environ.get("WHITECIRCLE_API_KEY")
    if not wc:
        sys.exit("Set WHITECIRCLE_API_KEY first (set WHITECIRCLE_API_KEY=wc...).")
    api = HfApi(token=token)
    uploads = []
    if args.create_policies:
        uploads.append((args.policies, f"halo/{os.path.basename(args.policies)}"))
        cmd = (f"halo run create-whitecircle-policies --environment-id {args.create_policies} "
               f"--policies /readbook/halo/{os.path.basename(args.policies)} --region {args.region}"
               + (" --dry-run" if args.dry_policies else ""))
        name = "readbook-policies"
    else:
        base = os.path.basename(args.score_offline)
        uploads += [(args.config, f"halo/{os.path.basename(args.config)}"), (args.score_offline, f"scoring/{base}")]
        cmd = (f"mkdir -p /outputs/scoring && halo run score-offline-grpo /readbook/halo/{os.path.basename(args.config)} "
               f"--input /readbook/scoring/{base} --output /outputs/scoring/{base}.scored.jsonl --answer_field answer")
        name = "readbook-score"
    print(f"job: {args.cpu_flavor}  {TRAIN_IMAGE}\n     {cmd}")
    if args.dry_run:
        return
    for local, remote in uploads:
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=dataset, repo_type="dataset",
                        commit_message=f"upload {remote}")
        print(f"uploaded {local} -> {dataset}/{remote}")
    job = run_job(image=TRAIN_IMAGE, command=["bash", "-lc", cmd], flavor=args.cpu_flavor, timeout="3h", name=name,
                  secrets={"HF_TOKEN": token, "WHITECIRCLE_API_KEY": wc},
                  volumes=[Volume(type="dataset", source=dataset, mount_path="/readbook"),
                           Volume(type="bucket", source=bucket, mount_path="/outputs")], token=token)
    print(f"job {job.id}  {job.url}  (following the log)")
    try:
        for line in fetch_job_logs(job_id=job.id, follow=True, token=token):
            print(line, flush=True)
    except Exception as e:
        print(f"(log stream ended: {e}); see: hf jobs logs {job.id}")
    if args.score_offline:
        print(f"\nresult: hf cp hf://buckets/{bucket}/scoring/{os.path.basename(args.score_offline)}.scored.jsonl results/")


if __name__ == "__main__":
    main()

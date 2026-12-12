"""Run the ReadBook eval on Hugging Face Jobs: one vLLM server plus one eval job, in a network group.

    python launch_eval_job.py --model Chris4K/readbook-qwen3-4b-r1 --run r1eval --seeds 0,1,2

This is the same shape as the judges' eval_command (eval_worlds.py over the OpenAI-compatible
endpoint of a vLLM server in Halo's own image), so the numbers it produces are the ones the
manifest reports. The model and the eval data are both public, so no secret is needed.
"""
import argparse
import os
import sys
import time

from huggingface_hub import HfApi, Volume, cancel_job, fetch_job_logs, get_token, inspect_job, run_job

HALO = "1.3.1"
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO}"
DONE = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Chris4K/readbook-qwen3-4b-r1")
    ap.add_argument("--run", default="r1eval", help="name of the job pair and of the output folder")
    ap.add_argument("--user", default=os.environ.get("HF_USER", "Chris4K"))
    ap.add_argument("--dataset", default="")
    ap.add_argument("--bucket", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--vllm_flavor", default="h200")
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--splits", default="fresh,edit_seen,missing_seen,realworld,general")
    ap.add_argument("--timeout", default="4h")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        sys.exit("Run `hf auth login` first.")
    dataset = args.dataset or f"{args.user}/readbook-worlds"
    bucket = args.bucket or f"{args.user}/readbook-runs"
    group = f"rb-{args.run}"
    served = args.model

    vllm_cmd = ["bash", "-lc",
                f"vllm serve {served} --port 8000 --dtype auto --enable-prefix-caching "
                f"--served-model-name {served}"]
    eval_cmd = ["bash", "-lc",
                f"BASE=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000/v1; "
                f"for i in $(seq 1 180); do curl -sf $BASE/models >/dev/null 2>&1 && break; "
                f'echo "waiting for vLLM ($i/180)"; sleep 10; done; '
                f"curl -sf $BASE/models >/dev/null 2>&1 || {{ echo 'vLLM never became ready'; exit 1; }}; "
                f"python /readbook/halo/eval_worlds.py --model {served} --data {dataset} "
                f"--backend openai --base_url $BASE --seeds {args.seeds} --temperature 0.7 --top_p 0.95 "
                f"--max_tokens {args.max_tokens} --concurrency {args.concurrency} "
                f"--splits {args.splits} "
                f"--out /outputs/{args.run}.metrics.json --dump /outputs/{args.run}.completions.jsonl"]

    print(f"network group : {group}")
    print(f"vLLM job      : {args.vllm_flavor}  {VLLM_IMAGE}")
    print(f"eval job      : {args.flavor}  {TRAIN_IMAGE}")
    print(f"outputs       : hf://buckets/{bucket}/{args.run}")
    if args.dry_run:
        return

    vjob = run_job(image=VLLM_IMAGE, command=vllm_cmd, flavor=args.vllm_flavor, timeout=args.timeout,
                   name=f"{group}-vllm", network_group=group, network_aliases=["vllm"],
                   env={"VLLM_SERVER_DEV_MODE": "1", "HALO_IN_CONTAINER": "1", "HF_HOME": "/outputs/hf"},
                   secrets={"HF_TOKEN": token}, token=token)
    print(f"vLLM job      : {vjob.id}  {vjob.url}")

    ejob = run_job(image=TRAIN_IMAGE, command=eval_cmd, flavor=args.flavor, timeout=args.timeout,
                   name=f"{group}-eval", network_group=group, secrets={"HF_TOKEN": token},
                   env={"HALO_IN_CONTAINER": "1", "HF_HOME": "/outputs/hf"},
                   volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs", read_only=False),
                            Volume(type="dataset", source=dataset, mount_path="/readbook", read_only=True)],
                   token=token)
    print(f"eval job      : {ejob.id}  {ejob.url}")

    if not args.wait:
        print("\nNot waiting. Cancel both when the eval ends.")
        return

    try:
        for line in fetch_job_logs(job_id=ejob.id, follow=True, token=token):
            print(line, flush=True)
    except Exception as e:
        print(f"(log stream ended: {e}); polling status ...")
    while True:
        stage = str(inspect_job(job_id=ejob.id, token=token).status.stage)
        stage = stage.split(".")[-1]
        if stage in DONE:
            break
        time.sleep(30)
    print(f"\neval finished: {stage}")
    for jid in (ejob.id, vjob.id):
        try:
            cancel_job(job_id=jid, token=token)
        except Exception as e:
            print(f"could not cancel {jid}: {e}")
    if stage != "COMPLETED":
        sys.exit(1)


if __name__ == "__main__":
    main()

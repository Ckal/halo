"""Halo on Modal — the measurement + submission side of the local 5090 workflow.

Local (RTX 5090) is for development. Every number in competition/submission.yaml must come from a
GPU type the manifest accepts: H100 | H200 | B200 | B300 | RTX 6000 PRO. Modal gives us H100/H200/B200.

Docs: human-docs/modal.md in the halo repo.

Prerequisites:
    uv tool install modal          # or: pip install -U modal
    modal setup                    # browser login
    modal secret create huggingface-secret HF_TOKEN=hf_...

Usage:
    modal run train_halo_modal.py --hub-model-id Ckal/qwen3-4b-ultrachat-lora
    modal run train_halo_modal.py --gpu H200 --config examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import modal

# H200 -> halo:hopper-1.3.0, H100 -> halo:hopper-1.3.0, B200 -> halo:blackwell-1.3.0
IMAGES = {
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}
MULTI_GPU_IMAGES = {
    "H100:8": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200:8": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200:8": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}

app = modal.App("halo-competition")

VOLUME = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# The image holds Halo 1.3.0 at /workspace. It does NOT contain our checkout, so the code that
# runs there is the published release. For our own optimization we mount the checkout instead.
BASE_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    # Inside the Halo image, whitehalo runs Halo directly instead of reaching for a Docker daemon.
    "HALO_IN_CONTAINER": "1",
}


def build_image(tag: str, with_checkout: bool) -> modal.Image:
    image = (
        modal.Image.from_registry(IMAGES.get(tag) or MULTI_GPU_IMAGES[tag])
        .entrypoint([])
        .run_commands(
            "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
        )
        .env(BASE_ENV)
    )
    if with_checkout:
        # Mount our private checkout so our optimization is what runs.
        image = image.add_local_dir("/workspace", remote_path="/workspace")
    return image


@app.function(
    image=build_image("H200", with_checkout=True),
    gpu="H200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    config_path: str,
    output_dir: str = "/mnt/halo/checkpoints/run",
    hub_model_id: str | None = None,
    attn_implementation: str | None = None,
) -> int:
    """Run one Halo SFT job and return its exit code.

    attn_implementation is only needed on compute capability 12.x (the local 5090); on H200 the
    image's own FA3 default is correct and should be left alone.
    """
    import os

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")

    overrides = [
        wh.override("output_dir", output_dir),
        wh.override("report_to", "none"),
    ]
    if attn_implementation:
        overrides.append(wh.override("attn_implementation", attn_implementation))
    if hub_model_id:
        overrides.extend(
            [
                wh.override("push_to_hub", True),
                wh.override("hub_model_id", hub_model_id),
            ]
        )

    # wh.example() resolves a shipped recipe relative to the Halo release in the image.
    # It is already a ConfigSource, so it can be passed to wh.sft() directly.
    result = wh.sft(wh.example(config_path), overrides=overrides)
    VOLUME.commit()
    return result.returncode


@app.local_entrypoint()
def main(
    config: str = "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
    gpu: str = "H200",
    hub_model_id: str = "",
    attn: str = "",
) -> None:
    rc = train_sft.remote(
        config_path=config,
        hub_model_id=hub_model_id or None,
        attn_implementation=attn or None,
    )
    if rc != 0:
        raise SystemExit(rc)

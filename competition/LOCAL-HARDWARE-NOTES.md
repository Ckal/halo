# Local hardware notes — Halo Competition on this workstation

Author: Christof Ckal (`@Ckal`), host: Windows 11, single NVIDIA GeForce RTX 5090 (32,607 MiB, driver 610.88).

## Summary

| Use | Hardware | Why |
| --- | --- | --- |
| Development, debugging, code iteration | **Local RTX 5090** | Zero cost, instant iteration on the real image |
| Official measurement + submission | **Modal H100 / H200 / B200** | `run.hardware` only accepts `H100 \| H200 \| B200 \| B300 \| RTX 6000 PRO`. There is no "RTX 5090" option — you are ranked per hardware type, and the judges rerun on their own node. |

## The manifest constraint (decisive)

`competition/submission.yaml`, section 2:

```
run:
  hardware: ""      # GPU type you measured on: H100 | H200 | B200 | B300 | RTX 6000 PRO. You are ranked per type.
```

A 5090 cannot be reported as a measurement hardware. So every number in
`result.baseline` / `result.value` must come from Modal (or another rented H100/H200/B200),
not from this workstation.

## What the local 5090 can and cannot do

From `human-docs/supported-matrix.md`:

| Hardware | Image | Status |
| --- | --- | --- |
| NVIDIA B200 / B300 | `halo:blackwell` | supported, primary target |
| NVIDIA H100 / H200 | `halo:hopper` | supported |
| NVIDIA A100, RTX 3090 / 4090 | `halo:blackwell` | single-GPU LoRA/QLoRA only (torch, FA2 and bitsandbytes carry sm_80–sm_89 kernels; DeepEP, FA3 and FA4 do not run); not validated |
| RTX 50-series, RTX PRO 6000 Blackwell (compute capability 12.x) | `halo:blackwell` | **FA4 runs here** (measured — the upstream note below is wrong); no expert parallelism, since DeepEP needs NVLink between the GPUs; not validated |

Consequences for the 5090:

- **Image:** `halo:blackwell` (there is no 5090-specific image).
- **Attention:** the auto-selected FA4 **does** run on compute capability 12.x — measured, see
  "FA4 on compute capability 12.x" below. Leave `attn_implementation` unset to let Halo auto-select
  FA4, or pin it explicitly.
- **No expert parallelism.** DeepEP needs NVLink between GPUs; the 5090 has no NVLink. Every `ep8`/`ep2` reference row is out of reach locally.
- **32 GB VRAM.** From `examples/sft/qwen3/`: Qwen3-4B LoRA peaks at 25.4 GiB as written (batch 4) — fits. Qwen3-4B QLoRA peaks at 7.9 GiB (batch 1) — fits comfortably. Full fine-tunes of 20B+ models do not fit.
- **Not validated** by the Halo team: every local number is a development signal, not a submission number.

## FA4 on compute capability 12.x — measured, upstream note is wrong

`human-docs/supported-matrix.md` and the `qwen3-4b-sft-1gpu` row's `notes` both say the
auto-selected FA4 "does not run on compute capability 12.x". **On this host it runs**, and it is
faster than the FA2 the upstream docs tell you to pin instead. Measured in `halo:blackwell`
(RTX 5090, cc 12.0, torch 2.11.0+cu130), Qwen3-4B shapes (32 q heads, 8 kv heads, head_dim 128,
bf16), same `causal` flag for every backend:

| Path | FA4 | FA2 | SDPA |
| --- | --- | --- | --- |
| dense fwd (B=4, S=4096) | 0.0049 s | 0.0030 s | 0.0030 s |
| dense fwd+bwd | **0.0129 s** | 0.0169 s | 0.0121 s |
| varlen fwd (4 docs x 1024) | 0.0021 s | 0.0023 s | — |
| varlen fwd+bwd | 0.0038 s | 0.0011 s | — |

- FA4 dense fwd+bwd is **1.31x faster than FA2** at these shapes.
- FA4 varlen forward and backward both run, with native GQA (8 kv heads, no manual expansion).
- `flash_attn.cute` imports cleanly; `flash_attn_interface` / `flash_attn_3` are absent from the
  image (Hopper-only, expected).
- Halo's own selection code agrees FA4 is the pick here:
  `is_blackwell_gpu()` is `True` (it tests `capability[0] >= 10`, and cc 12.0 has major 12),
  `preferred_flash_impl()` returns `flash_attention_4`, `_detect_attention_impl()` returns
  `flash_attention_4`.

Caveats before this goes in a writeup: the varlen backward timing is not yet trustworthy (the
FA2 backward measured *faster* than its forward, which is a GPU-clock artifact of a benchmark this
short), and FA4 at cc 12.x is upstream-"not validated". The dense numbers are the solid part.
**This is a candidate optimization, not a finished measurement** — it needs the `compare.py`
protocol with >= 3 repeats per side on reportable hardware.

## Reportable hardware that actually works from here

`run.hardware` accepts `H100 | H200 | B200 | B300 | RTX 6000 PRO`. Modal is not authenticated on
this host (it wants a GitHub OAuth in a browser). **Hugging Face Jobs works**, with the token in
`~/.cache/huggingface/token`, and the account has compute billing:

| Flavor | GPU | Verified |
| --- | --- | --- |
| `h200` | 1x NVIDIA H200 (141 GB) | yes — job ran, `nvidia-smi -L` returned the H200 |
| `rtx-pro-6000` | 1x NVIDIA RTX PRO 6000 Blackwell Server Edition, **cc 12.0**, 97,887 MiB | yes — job ran |

`rtx-pro-6000` matters: it is a **reportable** tier that is the **same compute capability 12.0**
as the local 5090, so a local 5090 result transfers to it without re-tuning. That makes the 5090 a
valid proxy for the RTX 6000 PRO tier, and the RTX PRO 6000 a valid proxy for nothing else.
`hf jobs run --flavor rtx-pro-6000 <image> -- <cmd>` needs no bucket for a job that only reads.

## Reference rows: local vs Modal

Rows live in `scripts/benchmarks/reference/rows.yaml`. The ones that can run locally are:

| Row | Needs | Local 5090? |
| --- | --- | --- |
| `qwen3-4b-sft-1gpu` | 1 GPU | Yes (pin `attn_implementation: sdpa`) |
| `qwen3-4b-sft-lora-1gpu` | 1 GPU | Yes |
| `inkling2-mini-sft-lora-1gpu` | 1 GPU | Likely yes |
| `qwen3-4b-offline-grpo-1gpu` | 1 GPU | Yes, but slow |
| `*-tokenization-cpu16`, `*-data-processing-cpu16` | 16 CPUs, **no GPU** | Yes — pure CPU, no VRAM limit at all |

Everything else (`ep8`, `ep2`, `cp8`, `tp2`, `fsdp2` on 20B–119B, the Muse 816B row) needs 8 GPUs and
multi-hundred-GB VRAM: **Modal only**. `muse-spark-open-sft-lora-ep8` additionally wants 8×B300 and a
1,644 GB model download.

## The split that works

1. **Local (5090, `halo:blackwell`)** — write the optimization, get it correct, run the 1-GPU rows
   and the CPU rows, iterate fast and free.
2. **Modal (H100/H200/B200)** — run the same row on the same config, get the numbers that go into
   `submission.yaml`, and claim the `modal` partner track.
3. **CPU rows are a real, cheap track** — `data-processing` and `tokenization` need no GPU at all.
   They are `optimization.category: data-processing` / `tokenization`, ranked separately from
   `sft-step-time`, and are judged with the same `compare.py` kit.

## Known environment gotchas on this host

- `whitehalo` (the launcher/SDK) resolves the Docker daemon through the context. On Windows that
  context host is `npipe:////./pipe/docker_engine`, and `whitehalo` rejects npipe URIs —
  it accepts only `unix://`, `tcp://`, `http://` and `https://`. So `whitehalo doctor` / `whitehalo setup`
  fail on this host unless Docker Desktop exposes a TCP endpoint or you use `docker`/`make` directly.
- The image must be retagged locally: `docker tag public.ecr.aws/whitecircle/halo:blackwell halo:blackwell`.
  The make targets and compose files use the local name.
- `pip` on this host resolves to Python 3.11 and has a broken NVIDIA extra-index configured.
  `whitehalo` needs Python ≥ 3.12 — use `python3.13 -m pip install --index-url https://pypi.org/simple whitehalo==1.3.0`.

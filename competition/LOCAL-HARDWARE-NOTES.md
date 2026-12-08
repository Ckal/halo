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
| RTX 50-series, RTX PRO 6000 Blackwell (compute capability 12.x) | `halo:blackwell` | set `attn_implementation: flash_attention_2` or `sdpa`, since the auto-selected FA4 does not run on compute capability 12.x; no expert parallelism, since DeepEP needs NVLink between the GPUs; not validated |

Consequences for the 5090:

- **Image:** `halo:blackwell` (there is no 5090-specific image).
- **Attention:** the auto-selected FA4 does **not** run on compute capability 12.x. Pin `attn_implementation: sdpa` (or `flash_attention_2`) in any local config.
- **No expert parallelism.** DeepEP needs NVLink between GPUs; the 5090 has no NVLink. Every `ep8`/`ep2` reference row is out of reach locally.
- **32 GB VRAM.** From `examples/sft/qwen3/`: Qwen3-4B LoRA peaks at 25.4 GiB as written (batch 4) — fits. Qwen3-4B QLoRA peaks at 7.9 GiB (batch 1) — fits comfortably. Full fine-tunes of 20B+ models do not fit.
- **Not validated** by the Halo team: every local number is a development signal, not a submission number.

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

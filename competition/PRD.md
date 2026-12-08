# PRD — Halo Competition: Optimization Track Entry (`opt-hf` / Qwen3-4B SFT step time)

**Status:** active, in execution
**Deadline:** 2026-12-14 07:59 UTC (Dec 13 23:59 PT) — hard cutoff; nothing pushed after counts
**Repo:** `C:/Users/Chris4K/projects/halo-setup/halo-private`
**Public fork:** `github.com/Ckal/halo` (branch `competition`) · **Private:** `github.com/Ckal/halo-private` (branch `work`)
**Base commit:** `d18283633f241412d888c2d9a3c3858698be38bd` (upstream `origin/competition` HEAD)

---

## 1. What this is

Compete in the **optimization** track of the WhiteCircle Halo competition: make Halo train a model
faster (or with less memory) than upstream, prove it with the competition's own measurement harness,
and submit the code plus a writeup.

**Nothing in this PRD touches ZeroFLOPs.** ZeroFLOPs is a separate, unrelated project in
`C:/Users/Chris4K/projects/ZeroFLops` (not even a git repo) and contributes no code, no config and no
idea here. Verified: `git grep -i zeroflops` over our Halo branch returns nothing. The two Halo repos
on this machine (`projects/halo` and `projects/halo-setup/halo-private`) are both copies of the *same*
upstream Halo project — the second is the one carrying our work.

## 2. Track and target

| Field | Value | Why |
|---|---|---|
| Track ID | `opt-hf` | README's track table: `opt-hf` → rows `qwen3-*` and `qwen3.5-*`. |
| Model | `Qwen/Qwen3-4B-Instruct-2507` | The row is `qwen3-4b-sft-1gpu`; `extra.model` must name it by Hub ID. |
| Reference row | `qwen3-4b-sft-1gpu` | Gives the category (`sft-step-time`) and the measurement harness for free. |
| Category | `sft-step-time` | Row `category: step-time`, `method: sft`. |
| Hardware tier | **RTX 6000 PRO** | One of the five allowed values in `run.hardware` (`H100 \| H200 \| B200 \| B300 \| RTX 6000 PRO`). |
| GPUs | 1 | Row `nproc: 1`, `dp: 1`. |

## 3. Why the RTX 6000 PRO tier is the right target

The local RTX 5090 is **not** a reportable tier. But the **RTX PRO 6000 Blackwell Server Edition** is,
and it is **compute capability 12.0 — the same SM120 architecture as the local RTX 5090**. Therefore the
local 5090 is a valid *proxy* for that tier: same FA4 kernels, same Liger paths, same Triton JIT targets.

Verified from this host on 2026-12-08:

| Check | Result |
|---|---|
| `hf jobs run --flavor rtx-pro-6000` | Job accepted and ran; GPU reported as NVIDIA RTX PRO 6000 Blackwell Server Edition, cc 12.0, 97 887 MiB |
| `hf jobs run --flavor h200` | Job ran; NVIDIA H200, 141 GB |
| HF account compute billing | Working (both flavors billed and executed) |

Modal is **not** usable from this host (it demands a GitHub OAuth in a browser session we cannot
complete headlessly). HF Jobs is the working path for reportable hardware.

## 4. The core technical finding (measured, not assumed)

**FA4 runs on compute capability 12.0 — upstream's prose is wrong — but it is *not* faster there.
Both halves matter, and the second half decides the entry.**

Upstream says, in two places:

- `human-docs/supported-matrix.md`: *"RTX 50-series, RTX PRO 6000 Blackwell (compute capability 12.x) …
  set `attn_implementation: flash_attention_2` or `sdpa`, since the auto-selected FA4 does not run
  on compute capability 12.x"*
- `scripts/benchmarks/reference/rows.yaml` (`qwen3-4b-sft-1gpu` notes): *"On an RTX 6000 PRO (compute
  capability 12.x) the auto-selected FA4 does not run … set attn_implementation: flash_attention_2 in
  this row's config, which both sides then read."*

**Measured on the RTX 5090 (cc 12.0) in `halo:blackwell`: FA4 runs fine.** `flash_attn.cute.interface`
imports and executes fwd + bwd, native GQA (32 q / 8 kv / head_dim 128) works without manual kv
expansion, and Halo's own dispatch selects it: `is_blackwell_gpu()` → `True` (`halo/hardware.py:36`:
`torch.cuda.get_device_capability()[0] >= 10`), `preferred_flash_impl()` → `flash_attention_4`.

**But the long-sequence sweep says FA4 loses on SM120.** Attention alone, B=1, bf16, GQA 32/8/128,
same `causal=True` on every backend, median of 5 after warmup (local RTX 5090, `halo:blackwell`):

| seq | FA4 fwd | FA2 fwd | SDPA fwd | FA4 f+b | FA2 f+b | SDPA f+b | best |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 024 | 0.0022 | 0.0012 | 0.0008 | 0.0007 | 0.0024 | 0.0009 | FA4 |
| 2 048 | 0.0006 | 0.0005 | 0.0005 | 0.0011 | 0.0010 | 0.0010 | FA2 |
| 4 096 | 0.0011 | 0.0029 | 0.0011 | 0.0047 | 0.0048 | **0.0031** | SDPA |
| 8 192 | 0.0050 | 0.0048 | 0.0031 | 0.0124 | 0.0115 | **0.0098** | SDPA |
| 16 384 | 0.0127 | 0.0128 | 0.0117 | 0.0539 | **0.0447** | 0.0454 | FA2 |
| 32 768 | 0.0557 | 0.0512 | 0.0562 | 0.2020 | **0.1835** | 0.1937 | FA2 |

> ### ⚠️ 2026-12-08 16:35 — THIS TABLE IS CONTAMINATED. Do not act on it.
>
> These numbers were measured on the **local RTX 5090 between 15:38 and 16:00**, while the user's
> **ZeroFLOPs "platinum" training run was occupying the same GPU** (started 02:13, still running at
> 66 % utilization, 15 060 MiB used). A shared GPU makes every timing a measurement of *contention*,
> not of the kernel.
>
> The contamination is **demonstrated, not assumed**: an earlier, shorter sweep on the same host
> (15:40, `competition/LOCAL-HARDWARE-NOTES.md`) recorded FA4 dense fwd+bwd at 4096 tokens as
> **0.0129 s vs FA2 0.0169 s — FA4 1.31× faster** — and this later sweep records the *same* shape
> (4096, dense, fwd+bwd) as FA4 0.0047 vs FA2 0.0048. The two disagree by ~2.7× on the identical
> configuration. At most one can be right; contention and GPU clock drift explain the difference.
>
> **Every local microbenchmark must be re-run on exclusive hardware** — either after platinum
> finishes, or on the HF Jobs `rtx-pro-6000` tier (cc 12.0, the same architecture, never contended).
> The upstream-style table above is retained only to show *what the hypothesis is*, not what is true.

Two things fall out (subject to the re-measurement above):

1. **Upstream's B300 table transfers to SM120 as a *ranking*, not as numbers.** Upstream
   (`agent-docs/optimization/flash-attention.md`) shows SDPA ahead of FA4 by 9 % at seq 4 096 on
   Blackwell and within 3 % from 16k on. On SM120 the same ordering holds — SDPA wins at 4 096 and
   8 192, FA2 wins at 16 384 and 32 768, and no backend is a clear winner at 1 024. FA4's edge on
   Blackwell is at *long* sequence, where its dedicated **SM100/SM110 2-CTA backward kernel**
   dominates. SM120 does not have that kernel; it falls back to the generic one, so FA4's Blackwell
   advantage does not exist on SM120.
2. **The best backend is length-dependent**, which no single `attn_implementation` value expresses.
   SDPA wins the mid-range (4k–8k), FA2 wins the long range (16k–32k). Upstream pins FA2 for cc 12.x —
   *correct for 16k/32k*, *suboptimal for 4k/8k* — but one pinned value applies to all points.

**So H1 (switch to FA4) is dead.** FA4 is slower than FA2 at 8k–32k on SM120, and the row's required
points include 8 192, 16 384 and 32 768. Switching to FA4 would *lose* on the long points.
**H2 (length-dependent backend selection) is alive** and is the sharper hypothesis.

**The upstream doc bug is still a real result — but on its own it is not a speedup.** It is a
*correctness-of-documentation* finding: the code deliberately includes SM120 (`hardware.py:36`,
docstring *"open-ended so a later SM keeps FA4"*), and only the prose excludes it. That belongs in the
writeup. It also tells us the *judges* run on cc 12.x hardware where FA4 is auto-selected by default —
i.e. our `attn_implementation` change is exactly the knob the row notes describe.

### 4b. The legal-lever question — answered by reading the kit

`scripts/benchmarks/reference/judging.py` answers this precisely:

```python
def result_block_problems(result):
    """Why ``result`` gives no result block; ``[]`` when it gives one. A kit file that differs from the
    base's copy gives none, the row's config among them: the base is launched with the head's config, so a
    changed config changes the workload of both sides and the block would name a reference row that was not
    measured."""
    ...
    if kit := changed_kit_files(result):
        problems.append(f"the kit differs from the base commit's copy in {', '.join(kit)}")
```

`changed_kit_files` = every file under `scripts/benchmarks/reference/` **plus the row's config**, whose
sha256 differs between base and head. **A changed row config → no result block → the submission is void.**
The row's own note (*"set attn_implementation: flash_attention_2 in this row's config, which both sides
then read"*) describes what a *user* must do on cc 12.x hardware — **not** a licence to edit the config
in the repo. The judges rerun from a clean checkout, and the base is launched with the head's config, so
editing it makes the block name a row that was not measured.

`AGENTS.md:128` is unambiguous: *"Never edit the kit's files, `rows.yaml`, a row's config or its data, and
never change one to make a row show a result: a benchmark of the participant's own goes in new files."*

**Consequence: `scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml` is OFF LIMITS.**
Every lever must live in `halo/**` or `scripts/training/**`.

**The legitimate route to the same effect — and it is explicitly sanctioned.** `README.md:231`:

> "A row runs its own config on both commits, and `compare.py` takes no override. So a change that needs a
> new config key shows in no row, because the base refuses the key and an edited row config gives no result
> block. **Make such a change the default, or switch it on with a `HALO_` environment variable read through
> `halo/env.py`.** Set the variable for the whole `run` … Both sides inherit it, and the base ignores a
> variable it does not read."

This is the A/B mechanism the competition intends: the env var reaches both trees, the base ignores it (it
never reads that name), and the head honours it. **Our lever must therefore be a default or a `HALO_` env
knob in `halo/env.py` — never a config edit.**

**Verified:** the row config `scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml` sets
`use_liger_kernel: true`, `optim: adamw_torch_fused`, `gradient_checkpointing: false`,
`per_device_train_batch_size: ${REF_BATCH}`, `max_length: ${REF_SEQ}`, `seed: 42`, and **neither
`attn_implementation` nor `bf16`**. So:
- attention backend is **not** pinned by the row → we can change the runtime default freely;
- `bf16` is **not** pinned by the row either → it comes from `halo/configs/parser.py:22`, where
  `_TOOLKIT_DEFAULTS` sets `"bf16": (True, lambda values: not values.get("fp16"))` — i.e. **bf16 is on by
  default** unless the config explicitly sets `fp16`. The row sets neither, so **the run is bf16** (confirmed
  by the run's own `"dtype": "bfloat16"`).

That settles H4's precondition: `resolve_bf16_optimizer()` sees `training_args.bf16 == True` and
`optim_name(adamw_torch_fused) ∈ STOCK_ADAMW_OPTIMIZERS`, so it auto-enables **AdamWBF16**. The optimizer
path in the measured run is AdamWBF16, and on SM120 it falls back to one kernel launch per parameter tensor.

### 4c. The optimizer lever — the second real candidate

`_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})` in `halo/optimizers/adamw_bf16.py`.
On cc 12.0 that set does not contain `(12, 0)`, so `_tensors_per_launch()` returns **1**: the fused Triton
AdamWBF16 step launches **one kernel per parameter tensor** instead of grouping up to 256 tensors per
launch. A 4B model has ~1 000+ parameter tensors. On B200/B300 the same step groups 256 per launch.

Also: `resolve_bf16_optimizer()` auto-enables AdamWBF16 only when `optim_name(training_args.optim)` is in
`STOCK_ADAMW_OPTIMIZERS = ("adamw_torch_fused", "adamw_torch")` — and the row's config sets
`optim: adamw_torch_fused`. So the row *may* use AdamWBF16 via the bf16 auto-enable path. The real run
reports the model `"dtype": "bfloat16"`, so bf16 is in play; but `build_plain_accelerator` sets
`mixed_precision="bf16"` only `if args.bf16`, and the row's config does **not** set `bf16: true` — the
default is still to be confirmed from `halo/configs/script_arguments.py`. **If the row runs in fp32, the
optimizer lever is dead and the whole H4 branch collapses.**

The upstream comment shows the grouping was *measured* on B200/B300 only; extending it to SM120 requires
our own measurement, because SM120 has a different SM count and register file. **Do not assume it is
faster — measure it.**

**Evidence from the real run that AdamWBF16 *is* the path** (peak allocated 41.1 GiB, Qwen3-4B =
4.02e9 params):

| Hypothesis | Bytes/param | Predicted | vs 41.1 GiB |
|---|---:|---:|---|
| bf16 params + bf16 grads + **AdamWBF16** (6 B/param states) | 10 | 37.4 GiB | **+3.7 GiB activations/logits — fits** |
| bf16 params + bf16 grads + stock fused AdamW (8 B/param fp32) | 12 | 44.9 GiB | too big |
| fp32 params + fp32 grads + stock AdamW | 16 | 59.9 GiB | far too big |

The residual ~3.7 GiB is consistent with an **unfused** cross-entropy: bf16 logits `4096 × 151936 × 2 B
= 1.24 GiB` plus the fp32 upcast `= 2.49 GiB`, i.e. ~3.7 GiB with little else. That is the FLCE lever's
target (§4d) — and it also means **H4 is live**: the optimizer path exists and is the one falling back to
one kernel launch per parameter tensor on SM120. *Arithmetic, not a direct read of the optimizer object —
confirm from the run's own log before claiming it.*

### 4d. The Liger / FLCE lever

`LigerFamilySpec.flce_default` is `True` for `zaya`, `deepseek_v4`, `glm4_moe_lite`, `nemotron_h`, and
`False` by default. **Plain `qwen3` (dense) has no spec at all** in
`halo/model_loading/liger/family_specs.py` — it takes the default, so `flce_default=False` →
`cross_entropy=True`, `fused_linear_cross_entropy=False`. The row's config has `use_liger_kernel: true`,
so Liger *is* applied — but **not** the fused-linear-cross-entropy path, which avoids materializing the
full `[batch, seq, vocab]` logits tensor. Qwen3-4B's vocab is 151 936 → at 32 768 tokens the logits
tensor is `32768 × 151936 × 2 bytes = 9.9 GiB` per copy, and the backward keeps more. That is a large
real memory and bandwidth cost at the long points. Enabling FLCE for the dense qwen3 family is a
`halo/**` change — legal.

**This is the strongest candidate lever** — it attacks the lm_head, not attention, and it is exactly the
optimization Liger was written for. Must verify: (a) the row's model actually runs bf16 as assumed,
(b) numerics within the row's tolerance, (c) the speedup survives end-to-end.

## 5. Hypotheses to test (ranked)

**H2 — Length-dependent attention backend on cc 12.x.** *Alive, highest confidence.* Change
`halo/models/attention/selection.py` so that on compute capability 12.x the backend is chosen by
sequence length (SDPA for 4k–8k, FA2 for 16k–32k) instead of the unconditional FA4 that
`is_blackwell_gpu()` currently selects. Legal (no kit file), same workload for both sides. Must show up
as end-to-end step time, not just kernel time (H3).

**H5 — Fused linear cross-entropy for dense Qwen3.** *Alive, strongest candidate.* Enable Liger's FLCE
for the dense `qwen3` family so the lm_head never materializes `[batch, seq, 151936]` logits. `halo/**`
only. Must verify numerics against the row's tolerance and the row's `batch_digests` / `loss_band` /
`loss_mean` checks.

**H3 — Attention share of the step.** *Kill criterion.* If attention is only a small share of a Qwen3-4B
SFT step at batch 1, no backend change moves the end-to-end number and H2 is dropped. **The 4096x1 point
measured 9 384.8 base vs 9 386.1 head tokens/s/GPU — a 1.000 speedup on an identical-code run, so the
harness's noise floor at that point is ~0.01 %.** Any real lever must clear that.

**H4 — AdamWBF16 multi-tensor launch on SM120.** *Conditional on bf16.* Only live if the row runs in bf16
(§4c) and only if grouping 256 tensors per launch actually beats 1-per-launch on SM120's SM count.

**H6 — Other levers** (only if the above fail): host-side per-step syncs, dataloader worker count,
`train_on_completions_only` masking cost, `enable_efficiency_metrics` overhead.

## 6. Experiment plan

### Phase A — kernel-level (local 5090, cheap, minutes) ⚠️ **CONTAMINATED — re-run required**
1. Long-sequence attention sweep: seq 1024 → 32768, batch 1, FA4 vs FA2 vs SDPA, fwd and fwd+bwd, same
   `causal` flag, median of ≥5 iterations after warmup. → **Done, but CONTESTED** (see the warning box in
   §4): the run shared the GPU with the user's ZeroFLOPs platinum training, and it contradicts an earlier
   sweep of the identical shape by ~2.7×. **Re-run on exclusive hardware.**
2. Re-measure varlen fwd+bwd with a longer benchmark to remove the clock artifact. → **Open.**
3. Verify FA4 numerics vs an fp32 SDPA reference (upstream's tolerance ~2e-3, the bf16 floor). → **Open.**
4. Measure the logits-tensor memory/time cost at 16k/32k to size the FLCE win. → **Open.**

**Measurement protocol (added 2026-12-08 16:35) — non-negotiable for every local number:**

- **Never benchmark on the 5090 while platinum runs.** Check `nvidia-smi --query-gpu=utilization.gpu,memory.used`
  before *and* after; a run is only valid if utilization was ~0 % and memory free.
- Prefer **HF Jobs `rtx-pro-6000`** for anything that decides a lever: it is reportable hardware *and*
  never contended. `scripts/run_ref_bench_hf.sh` wraps it.
- **Cross-check against a second measurement of the same shape.** The two sweeps disagreeing by 2.7× is
  exactly the signal that catches contention. A number that has been measured once is not a number.
- Report **median of ≥5** with explicit warmup, and record the GPU's clock state — a throttled or
  boost-limited GPU shifts every kernel time.
- **Sanity anchor:** the RTX 6000 PRO control run measured **9 384.8 tokens/s/GPU at 4096×1** on
  *exclusive* hardware. A local 5090 number that does not land in a comparable range for the same
  workload is a red flag, not a result.

### Phase B — end-to-end on reportable hardware (HF Jobs, `rtx-pro-6000`)

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd \
  --repeats 3 --root <scratch>
```

- The harness interleaves base and head launches, ≥3 repeats per side, and alternates which side goes first.
- The verdict requires the head to be faster **and** to train the same rows to the same losses
  (`batch_digests`, `step1_loss`, `loss_band`, `loss_mean`).
- The required points for `sft-step-time` are **seq 1024, 2048, 4096, 8192, 16384, 32768, each at batch 1
  and at the largest batch that fits** (12 points). A submission that leaves one out is not judged.
- *Status: **control run DONE** — HF Jobs `rtx-pro-6000` job `6b1819c76c85904311514746`, 2026-12-08.*

```
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 4k, batch 1                    9,384.8             9,386.1    1.000      41.1      41.1  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok (within noise)
gain (geometric mean over 1 of 1 points): 1.000 (+0.0%, 0 points outside noise)
```

  **What this run does and does not prove.** It was launched with `--points 4096x1`, so it measured **1 of
  the row's 12 points**. `compare.py:390` sets `points_missing = [key for key in row_keys if key not in
  selected_keys]`, and `judging.py:748-749` turns a non-empty list into a problem:
  *"--points left out …; the result block reports every point of the row"*. So **this run produces NO result
  block and cannot be used as `result:` in the manifest** — it was a diagnostic, and `compare.py run` with
  `--points all` (the default) is what the submission needs.
  What it *does* prove, and this is worth keeping:
  - The harness runs end-to-end on the RTX 6000 PRO tier; base and head both train, and every loss-equivalence
    check passes.
  - **Identical code yields 1.000** (9 384.8 vs 9 386.1) → the noise floor at this point is ~0.01 %. Any
    real lever must clear that by orders of magnitude.
  - The model loads with `"dtype": "bfloat16"`.
  - Peak 41.1 GiB at 4096×1 — the §4c arithmetic holds (see below).
  **Open: the remaining 11 points, and the optimizer identity.**

### Phase B2 — the full 12-point run (the expensive one)

`compare.py run <row>` with `--points all` and `--repeats 3`:
12 points × 2 sides × 3 repeats = **72 measured launches** plus per-side warm-ups, plus the **max-batch
probe** (up to `max_batch_probe: 6` full 100-step launches per sequence length, on the **base** tree only —
`compare.py:178-194`). Rough estimate: **8–12 GPU-hours on one RTX PRO 6000.** Budget approval required
before launching (§11). `run.minutes` in the manifest is the cost of `run.command`, which per README:228 is
**one `measure` command at one point**, not the whole sweep — so the judges' 30-minute rerun stays cheap.

### Phase C — final measurement
Full 12-point sweep on `rtx-pro-6000`, base commit vs head, ≥3 repeats per side per point, then
`compare.py report` for the submission's `result` block.

## 7. What may and may not change (the constraint that shapes everything)

- **Kit files are every file under `scripts/benchmarks/reference/`** in either tree, **plus the row's
  config**, plus `tests/common/equivalence/revisions.py`, `tests/common/ports.py`, `tests/common/repo.py`,
  plus five `__init__.py` package files (`scripts/__init__.py`, `scripts/benchmarks/__init__.py`,
  `tests/__init__.py`, `tests/common/__init__.py`, `tests/common/equivalence/__init__.py`). A head that
  *adds* one of those counts as a changed kit file too. A run whose head changed any of them gets **no
  verdict block** — the result is void.
- **Everything else** — `halo/**`, `scripts/training/**`, `examples/**` — is fair game, subject to the
  equivalence checks (same rows, same losses).
- **New knobs must be a default or a `HALO_` env var** read through `halo/env.py` (README:231). A new
  *config key* shows in no row, because the base refuses a key no config declares.
- Budget: 30 minutes for the judges' rerun. The command must run at least twice per side.

### 7a. How the entry is actually scored — no points rubric exists

The task brief I was given said "points for end-to-end speedup, uniqueness, step time, code quality, and
the writeup". **That phrasing appears nowhere in the repo or the published Terms.** The scout verified
this by searching the whole tree (`git grep -i "end-to-end speedup"` → 0 hits; `"uniqueness"` → one
unrelated test file). What is verifiable:

| Signal | Source | What it means for us |
|---|---|---|
| **`compare.py` verdict `gain`** | `judging.py` — geometric mean of per-point speedups | The primary optimization metric |
| **Ranked per category and per GPU type** | README:130, manifest:90 | We are ranked against other `sft-step-time` submissions on the *same* GPU type — so the RTX 6000 PRO tier is a distinct leaderboard, and beating B300 entrants is not the game |
| **"how small and modular the change is"** | README:130, AGENTS:182 | Judges score the *diff size*. A one-function change in `halo/**` beats a sprawling one. **This argues for exactly one lever, not four.** |
| **Writeup quality** | AGENTS:193 — "the judges score a clean writeup and mark filler down" | The writeup is scored, not just required |
| **Only White Circle's measurements count** | Terms §7.1; manifest:66-69 | Our own numbers are advisory; if they diverge from the judges', they ask us to fix it |
| **Final standings include runs on hidden data** | Terms §7.2 | The rerun is not ours to see |

**There is no numeric points rubric in the repo**, and the per-Track "Track Rules" page (which would carry
it) is not published as a fetchable markdown URL — only `terms.md` and `competition.md` exist; the main
competition page is JS-rendered. *Ask in Discord if the exact rubric matters to the user's target.*

**Consequence for strategy:** the metric is the **geometric mean of per-point speedups across all 12
points**, so a lever that wins big at 16k/32k but loses at 1k/2k nets out. And because modularity is scored,
we should ship **one clean lever**, not a bundle.

## 8. Deliverables and submission checklist

| Deliverable | Where | Status |
|---|---|---|
| Code (head commit) | public fork `Ckal/halo` branch `competition` | not pushed yet — **only at the end** |
| Private work log | `Ckal/halo-private` branch `work` | ✅ pushed continuously (HEAD `ad83998e`) |
| `competition/submission.yaml` | both repos | template only — to fill at the end |
| `competition/SUBMISSION.md` | both repos | to write |
| Writeup (public, no sign-in) | HuggingFace Space or Lovable | to publish |
| X post | `x.com/<you>/status/<id>` | to post (required for `ft-*`; recommended for `opt-*`) |
| Trajectories | HF repo, `<10 MB` can be committed | from this session's agent logs |
| Platforms-used section | in the writeup | HF Jobs + local 5090 |

`final_review: true` is set only in the final commit on the judged branch. The judged submission is the
**last** commit on the branch `competition/SUBMISSION.md` names — an earlier, better-performing commit is
not judged.

## 9. Risks

| Risk | Mitigation |
|---|---|
| **Shared GPU contaminates local measurements** | The 5090 is busy with the user's ZeroFLOPs platinum run. All decision-grade measurement moves to HF Jobs `rtx-pro-6000` (exclusive + reportable). Local runs only for quick shape checks, with a before/after `nvidia-smi` guard and a second measurement of the same shape. |
| Kit-file change voids the verdict | Only touch `halo/**` and `scripts/training/**`; the row config is off limits |
| FA4 numerical drift breaks the loss checks | Verify against fp32 SDPA reference (≤2e-3) before submitting; FA4 is a documented beta |
| RTX 6000 PRO tier has no B300-comparable baselines | Judge ranks per GPU type; report our own base-vs-head deltas, not absolute numbers vs B300 |
| A partial `--points` run yields no result block | `points_missing` → no result block. The submission needs `--points all`. |
| HF Jobs quota/cost | A single-GPU 12-point sweep is minutes of GPU time; monitor and cap |
| GitHub App not installed → no push log → timing disputes | Install the App on both repos (page opened in the user's browser); verify before final push |
| Deadline slips | Keep the private branch always pushed; the public fork is a single push away |

## 10. Timeline (5.7 days to cutoff)

- **Dec 8 (today)** — kernel sweep ✅; first end-to-end `rtx-pro-6000` run ✅; confirm the App install.
- **Dec 9–10** — pick the backend per H2/H5; implement; full local verification.
- **Dec 11–12** — full 12-point measurement on `rtx-pro-6000`; write the writeup; publish to HF Space.
- **Dec 13** — fill `submission.yaml` / `SUBMISSION.md`; post on X; export trajectories.
- **Dec 13, 23:59 PT** — final push to the public fork with `final_review: true`.

## 11. Open questions for the user

1. **GitHub App installation** — needs one click in a logged-in GitHub session (page opened in your
   browser). Without it the competition cannot time-attribute our pushes.
2. **Track ID** — confirm `opt-hf` (HuggingFace track; rows `qwen3-*`) is the intended entry.
3. **Budget for HF Jobs** — the account is billed; approve a spend ceiling for the measurement runs.

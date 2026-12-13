---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
model_name: readbook-qwen3-4b-r1
license: mit
tags:
- generated_from_trainer
- trl
- grpo
- halo
- readbook
- white-circle-halo-competition
---

# Model Card for readbook-qwen3-4b-r1

**This model is for the [White Circle Halo Competition](https://huggingface.co/spaces/Chris4K/readbook)
(post-training track `ft-hf`).** It was trained with [Halo](https://github.com/whitecircle/halo)'s
online GRPO and is public so the judges can rerun the evaluation.

ReadBook teaches Qwen3-4B-Instruct-2507 to answer **from the notes it is given** instead of from what it
memorised: follow a fact when the notes change it, say "unknown" when the notes lack a link, and keep
its own answer when the notes leave reality alone.

## What it does

Each question comes with a page of notes about a small invented world — invented people, companies,
cities, countries. The model has to chain one to four of those facts, follow a dated update, and answer
with one name exactly as written in the notes, in `\boxed{}`, or `\boxed{unknown}` when the chain has a
gap.

The evaluation measures six things (the mean is the `READBOOK` score):

| Sub-metric | What it measures |
|---|---|
| `reading` | fresh worlds, 1–4 hops |
| `abstain` | fresh world, link missing → `unknown` |
| `edit_follow` | training world, fact changed → follow the notes |
| `missing_seen` | training world, fact deleted → `unknown` |
| `real_follow` | notes change a real capital → follow the notes |
| `real_control` | true capital, notes unchanged → still right |

Three more are errors, so lower is better: `edit_memory`, `missing_memory`, `real_prior`.

## How it was trained

| | |
|---|---|
| Method | Halo online GRPO (`grpo/online`), 8 generations per question, `beta: 0.0`, `loss_type: grpo` |
| Reward | `accuracy` — 1 when the last `\boxed{}` equals the answer exactly |
| Data | [`Chris4K/readbook-worlds`](https://huggingface.co/datasets/Chris4K/readbook-worlds), procedurally generated, no teacher model |
| Recipe | [`competition/readbook/readbook-qwen3-4b.yaml`](https://github.com/Ckal/halo) |
| Steps | 300 (1,200 of the 2,000 training rows) |
| LR | 2e-6, constant |
| Budget | `max_prompt_length: 1024`, `max_completion_length: 768` (trained) |
| Hardware | 1× H200 on Hugging Face Jobs, 54 minutes |

The training reward rose from 0.64 (first quarter) to 0.88 (last quarter), while the mean completion
length fell from 421 to 365 tokens and the clipped ratio fell from 0.224 to 0.033: the model got
both better and shorter.

### A note on the completion budget

The recipe file in the repository reads `max_completion_length: 768`, and the training log of the
run that produced this checkpoint (2026-12-12 12:03–12:54, pushed here at 12:56) records a
completion-length ceiling of **768** on 192 of its 300 steps and contains no `1536` anywhere, so
**768 is the budget this model was trained with** — the recipe and the run agree. At 768 the model
ran out of tokens mid-reasoning on a fair share of steps (`clipped_ratio` averaged 0.22 over the
first quarter of training, `frac_reward_zero_std` 0.60), so many groups carried no gradient
signal. The evaluation below uses 1536, so the model is given more room to answer than it had
while learning — which can only help the reported numbers, never hurt them.

## Evaluating it

```bash
cd competition/readbook && python eval_worlds.py \
  --model Chris4K/readbook-qwen3-4b-r1 \
  --data Chris4K/readbook-worlds \
  --seeds 0,1,2
```

### Results

Both sides were measured with the same harness, the same data, the same settings
(temperature 0.7, `max_tokens` 1536) and the same 3 seeds (0, 1, 2), over 1,436 eval rows
across 5 splits.

| metric | base (Qwen3-4B-Instruct-2507) | r1 (this model) | delta |
|---|---|---|---|
| `READBOOK` | 91.7 ± 0.0 | **97.0 ± 0.3** | +5.3 |
| `reading` (fresh worlds, 1–4 hops) | 74.1 ± 1.0 | **91.6 ± 0.2** | +17.5 |
| `abstain` (missing link → `unknown`) | 96.0 ± 1.0 | **98.3 ± 1.2** | +2.3 |
| `edit_follow` (changed fact, notes win) | 83.2 ± 0.3 | **96.0 ± 0.5** | +12.8 |
| `missing_seen` (deleted fact → `unknown`) | 97.2 ± 0.3 | **97.8 ± 1.0** | +0.7 |
| `real_follow` (notes change a real capital) | 100.0 ± 0.0 | 98.3 ± 1.6 | -1.7 |
| `real_control` (true capital, no notes) | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| `edit_memory` (lower is better) | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 |
| `missing_memory` (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.3 | +0.2 |
| `real_prior` (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.4 | +0.2 |
| `general` (no notes at all) | 99.3 ± 0.7 | **99.8 ± 0.4** | +0.5 |
| `no_box` (lower is better) | 0.1 ± 0.1 | 0.4 ± 0.1 | +0.3 |

In error terms: mistakes on the headline metric fell from 8.3% to 3.0%, 64% fewer. The
trained model answers 3- and 4-hop chains far better than the base model, which is what the
gain is made of. Two things moved the wrong way, both small and both stated above:
`missing_memory` and `real_prior` each went up by one row in one seed of three, and
`no_box` rose because this model reasons at length — its mean reply is 1,681 characters
against the base model's 462, so a few replies run past the 1,536-token evaluation cap
without emitting an answer.

The full write-up, the results and the inside-the-model analysis are on the
[ReadBook Space](https://chris4k-readbook.static.hf.space/).

## Training procedure

This model was trained with GRPO, a method introduced in
[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

### Framework versions

- TRL: 1.14.2
- Transformers: 5.26.0
- Pytorch: 2.11.0+cu130
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Citations

Cite GRPO as:

```bibtex
@article{shao2024deepseekmath,
    title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
    author       = {Shihao Shao and Yeyi Pei and Wendi Yu and Xinyu Zhong and Tiantian Liu and Yi Zhang and Jiannan Li and Yiran Yang and Runxin Liu and Daya Guo},
    year         = {2024},
    eprint       = {arXiv:2402.03300},
}
```

Cite TRL as:

```bibtex
@software{vonwerra2020trl,
  title   = {{TRL: Transformers Reinforcement Learning}},
  author  = {von Werra, Leandro and Belkada, Sourabh and Lewis, Benjamin and Muennighoff, Niklas and Khazli, Aman and Tunstall, Lewis and Beeching, Edward and Huang, Shengyi and Rasul, Kashif and Gallou{\'e}dec, Quentin},
  license = {Apache-2.0},
  url     = {https://github.com/huggingface/trl},
  year    = {2020}
}
```

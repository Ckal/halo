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
| Budget | `max_prompt_length: 1024`, `max_completion_length: 768` — see the note below |
| Hardware | 1× H200 on Hugging Face Jobs, 54 minutes |

The training reward rose from 0.67 (first quarter) to 0.89 (last quarter), while the mean completion
length fell from 478 to 372 tokens and the clipped ratio fell from 0.10 to 0.035: the model got both
better and shorter.

### A note on the completion budget

The recipe file in the repository now reads `max_completion_length: 1536`, but that line was
edited **after** this checkpoint was trained. The training log of the run that produced this
checkpoint (2026-12-12 12:03–12:54, pushed here at 12:56) records a completion-length ceiling of
**768** on every step and contains no `1536` anywhere, so **768 is the budget this model was
trained with**. At 768 the model ran out of tokens mid-reasoning on a large share of steps
(`clipped_ratio` 0.59, `frac_reward_zero_std` 0.5 in the early steps), so half of the groups
carried no gradient signal. 1536 is the setting for the next run, not for this checkpoint. The
evaluation below uses 1536, so the model is given more room to answer than it had while
learning — which can only help the reported numbers, never hurt them. A rerun of the config as
it stands on disk is **not** a rerun of the run that produced this checkpoint.

## Evaluating it

```bash
python competition/readbook/eval_worlds.py \
  --model Chris4K/readbook-qwen3-4b-r1 \
  --data Chris4K/readbook-worlds \
  --seeds 0,1,2
```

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

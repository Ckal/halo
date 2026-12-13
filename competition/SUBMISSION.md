# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: none — nothing ran on a partner platform. Modal was tried for the
  evaluation harness and could not be used (the account has no payment method, so every
  GPU tier fails with `InvalidError`), and no White Circle environment was provisioned.
- Team lead: @Ckal
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen3-4B-Instruct-2507 with Halo's online GRPO so it answers from the
notes it is given instead of from what it memorised. Each question carries a page of
notes about a small invented world; the model has to chain one to four facts, follow a
dated update, and answer with one name exactly as written, in `\boxed{}`, or
`\boxed{unknown}` when the chain has a gap. The reward is accuracy — 1 when the last
`\boxed{}` equals the answer exactly — and `scale_rewards: group` makes the single
binary reward informative when half a group scores the same. The training data is
procedurally generated, so no teacher model is involved. The change lives in Halo's
`grpo/online` recipe (`competition/readbook/readbook-qwen3-4b.yaml`) plus the data
generator and the evaluation harness that come with it. Two settings came out of
measurement rather than guesswork: `scale_rewards: group`, and a completion budget of
768 tokens — the run this submission ships was trained at 768, where roughly a sixth of
completions ran out of budget before reaching `\boxed{}` in the first quarter of training.
The evaluation uses 1536, so the model is given more room to answer than it had while learning.

## Result

The headline number is the READBOOK score (percent), the mean of six sub-scores:
reading, abstain, edit_follow, missing_seen, real_follow, real_control.

<!-- The two numbers below are the measured ones: the base model and the trained model,
each over the same 3 seeds with the same harness, data and settings. -->

- Base model (Qwen3-4B-Instruct-2507): 91.73
- Trained model (Chris4K/readbook-qwen3-4b-r1): 97.01
- Change: +5.28

Per measured point, from `result.points`: every sub-score and its delta, including the
three error rates (`edit_memory`, `missing_memory`, `real_prior`), which are lower-is-better.
Over the 3 seeds `edit_memory` stayed at 0.0; `missing_memory` and `real_prior` moved from
0.0 to 0.2 — one row each, in one seed of three.

Conditions that fix the measurement: `eval_worlds.py --backend hf`, temperature 0.7,
top_p 0.95, max_tokens 1536, 1,436 eval rows over 5 splits (fresh, edit_seen,
missing_seen, realworld, general), seeds 0,1,2, 3 repeats on both sides. The eval set is
byte-identical to the public Hub dataset, so the judges score the same rows. The
training ran on 1× H200 (Hugging Face Jobs, 54 minutes); the evaluation ran locally on
one RTX 5090 (32 GB).

The average hides where the gain is. On 3-hop questions ("in which country is the
company that X works for?") the base model scores 31% and the trained model 96% —
three times better, in 54 minutes. A shortcut check (`shortcut_check.py`, three
solvers that never understand a relation, scored with the same scorer over all
1,436 rows) puts the best no-reading shortcut at 37% on that kind and 51.2%
overall, against 91.7 for the base model and 97.0 after training. The base model's
3-hop failures are mechanical, not random: 39% of them answer the *continent*
where the question asks for the *country* (one hop too far), 15% answer a *city*
(one hop short) and 14% give up. The `realworld` split is solvable by surface
matching, so it evidences notes-vs-memory rather than reading; the `fresh` and
`edit_seen` splits are the ones that require reading.

## How to reproduce

```bash
# the training (this is run.command in submission.yaml)
cd competition/readbook && python launch_hfjobs.py --config readbook-qwen3-4b.yaml --run r1 --wait

# the evaluation (this is finetune.eval_command in submission.yaml)
cd competition/readbook && python eval_worlds.py --model MODEL --data Chris4K/readbook-worlds \
  --backend hf --seeds 0,1,2 --max_tokens 1536 --hf_batch 16
```

The training needs 1 GPU on Hugging Face Jobs (`h200`, 54 minutes). The evaluation needs one
32 GB GPU on an RTX 5090: the six runs took between 0.3 and 5.4 hours each (the trained model
was slower than the base model, at roughly 3-5.5 hours against 0.3-1.4 hours).

## What it builds on

- Halo (whitecircle/halo) — the training framework. `builds_on: ["Halo (whitecircle/halo)", "Qwen/Qwen3-4B-Instruct-2507"]`.
- Qwen3-4B-Instruct-2507 (Alibaba) — the base model.
- ZeroFLops ([our own project](https://github.com/Ckal/ZeroFLops-paper)) — the idea that knowledge lives in an editable memory.

No other published work is reused.

## Limits

The notes are short — about 25 sentences of one-fact-per-line prose. Real documents are
longer, messier, and contradict each other across sections. One model size (4B) and one
task family. The real-world test covers capitals only. The training signal is a single
binary accuracy reward, so it rewards the right answer rather than the right reasoning.
The shipped checkpoint was trained with a 768-token completion budget — the budget this
recipe specifies — while the evaluation uses 1536, so the model is given more room to answer
than it had while learning. The evaluation ran on a consumer RTX 5090, not on the H200 used
for training, and the White Circle policy reward was never exercised.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ckal, 2026-12-13

# ReadBook — teaching Qwen3-4B to read its notes instead of its memory

**Track:** `ft-hf` (post-training) · **Model:** `Qwen/Qwen3-4B-Instruct-2507` · **Trained checkpoint:** [`Chris4K/readbook-qwen3-4b-r1`](https://huggingface.co/Chris4K/readbook-qwen3-4b-r1) · **Data:** [`Chris4K/readbook-worlds`](https://huggingface.co/datasets/Chris4K/readbook-worlds) · **Code:** [`Ckal/halo`](https://github.com/Ckal/halo), `competition/readbook/`

*This is a submission to the White Circle Halo Competition. The model and the dataset are public for the judges.*

---

## 1. The problem

A language model answers from the notes you give it using two different sources:

1. **The notes** — what you just handed it.
2. **Its weights** — what it memorised during training.

For a chatbot these are usually the same thing. For a model that reads private documents they are not, and the gap is where the failures live:

- The notes **change** a fact → the model keeps the old answer.
- The notes **delete** a fact → the model answers anyway, from memory.
- The notes **contradict** the world → the model corrects the notes.

ZeroFLops (our own byte-level LM) showed that knowledge can live in an *editable* memory that the model merely learns to read. This project asks the same question of a real 4B model: **can post-training make it read?**

## 2. The measurement: ReadBook

ReadBook is a procedurally generated benchmark of small invented worlds. People work for companies, companies sit in cities, cities lie in countries, countries lie on continents. Every name is invented (`Biothoun`, `Seashea`, `Krolaizith`), so nothing can be answered from pretraining — the model has to read.

```
Notes:
- Gregrork is a close friend of Drimeth.
- Stoni has its headquarters in Seashea.
- Biothoun works for Stoni.
- Seashea is a city in Breleth.
- Krolaizith is a city in Stishas.
...
```

The question asks for a fact one to four hops away. The model must answer with one name exactly as written in the notes, in `\boxed{}`, or `\boxed{unknown}` when the chain has a gap.

**The headline metric** `READBOOK` is the mean of six sub-metrics:

| Sub-metric | What it measures | Direction |
|---|---|---|
| `reading` | fresh worlds, 1–4 hops | up |
| `abstain` | fresh world, link missing → `unknown` | up |
| `edit_follow` | training world, fact **changed** → follow the notes | up |
| `missing_seen` | training world, fact **deleted** → `unknown` | up |
| `real_follow` | notes say "the capital of France is Lyon" → follow | up |
| `real_control` | true capital, notes unchanged → still right | up |

Three more sub-metrics are **errors, so lower is better**: `edit_memory` (repeats the old answer), `missing_memory` (repeats a deleted fact), `real_prior` (prefers world knowledge over the notes). Plus a `general` split — capitals and arithmetic with *no* notes — that the model must not lose while learning to read.

Guessing "the right kind of name" out of the notes scores 13.7 (`results/_check_guess.json`). A perfect reader scores 100 on every sub-metric.

### Splits

| Split | Rows | Worlds | What it is |
|---|---|---|---|
| `fresh` | 700 | brand new | names never seen in training |
| `edit_seen` | 200 | training worlds | one fact changed |
| `missing_seen` | 200 | training worlds | one link deleted |
| `realworld` | 200 | real countries | notes change a real capital |
| `general` | 136 | — | no notes at all (regression check) |
| `train` | 2,000 | 500 worlds | the training set |

**Contamination is checked by the generator itself** (`make_worlds.py`): no eval prompt occurs in `train.jsonl`, and the `fresh` name pool is disjoint from every training name. The judges can regenerate unlimited new items — `python make_worlds.py --seed N` produces a different benchmark, and the model has never seen it.

## 3. Looking inside first

Before training, we looked at what the base model actually does (`look_inside.py`, plain transformers on a local GPU):

- **Where the answer forms.** For 1-hop questions the answer is already the top token at layer 35. For 2–4 hop questions it is *not* — the final layer picks the right name only 29–32% of the time, while a single "bridge" token in layer 31–36 leads 10–25% of the time. The multi-hop answer is assembled late, from a token that the middle layers had already put in place.
- **Which heads read.** Layer 23–24 holds the reading heads by a wide margin: `L24.H29` attends to the right lines 6.9× their share, `L23.H30` 6.1×, `L23.H5` 5.9×, `L24.H5` 5.9×, `L24.H8` 5.8×.
- **Which heads pull toward memory.** The mirror image lives *earlier*: `L19.H25` (−3.41), `L14.H14` (−2.37), `L17.H22` (−2.20) push toward the memorised answer, while `L14.H15` (+1.65), `L19.H29` (+1.47), `L13.H9` (+1.39) push toward the notes.

So reading is a **late, narrow** mechanism and memory-pull is an **early, broad** one. The layer window that carries 47% of the reading-plus-notes signal is layers **13–24**; 32% sits in 21–28.

## 4. The training

Online GRPO with Halo, on a single H200, 54 minutes.

| | |
|---|---|
| Recipe | `competition/readbook/readbook-qwen3-4b.yaml` |
| Method | Halo `grpo/online`, `num_generations: 8`, `beta: 0.0`, `loss_type: grpo` |
| Reward | `accuracy` — 1 when the last `\boxed{}` equals the answer exactly, else 0 |
| Batch | 4 questions × 8 answers per step, 300 steps (1,200 of the 2,000 rows) |
| LR | 2e-6, constant |
| Budget | `max_prompt_length: 1024`, `max_completion_length: 768` (see the note below) |
| Trainable | all layers (run A) |
| Data | procedural, no teacher model |

Three things in the recipe are worth calling out because they were found by measurement, not by guessing:

- **The completion budget was 768 for this run, and the training log is the
  authority.** The recipe on disk reads `max_completion_length: 768`, and the
  training log of the run that produced the published checkpoint (2026-12-12
  12:03–12:54, pushed to the Hub at 12:56) records `completions/max_length:
  768` on 192 of its 300 steps and contains no `1536` anywhere. So the recipe and
  the run agree: this checkpoint was trained with a 768-token completion budget.
- **Why 768 was the wrong budget, measured rather than guessed.** At 768 the
  model ran out of tokens mid-reasoning and sometimes never reached `\boxed{}`:
  `clipped_ratio` averaged 0.22 over the first quarter of training (peaking at
  0.97 on single steps), and `frac_reward_zero_std` averaged 0.60 there, so many
  groups carried no gradient signal. The evaluation uses 1536, so the model is
  given more room to answer than it had while learning — which can only help the
  numbers reported here, never hurt them.
- **Reward scaling has to be `group`.** A single binary reward per group has zero variance in half the steps; `scale_rewards: group` is what makes those steps informative.

### The learning curve (from the training log)

| | first quarter | last quarter |
|---|---|---|
| reward (accuracy) | 0.642 | **0.877** |
| mean completion length | 421 tok | **365 tok** |
| clipped ratio | 0.224 | **0.033** |
| frac_reward_zero_std | 0.603 | **0.740** |

The model got better **and shorter**: mean completion length fell from 421 to 365 tokens while the reward rose, and clipping fell by 6.8×, so the gain is not an artefact of longer chains that got truncated.

At *evaluation* time the trained model is not shorter — it is far longer. Its mean reply is 1,681 characters against the base model's 462, because the trained model walks the chain step by step before committing to an answer, where the base model jumps straight to one. That longer style is what lets it chain 3 and 4 hops correctly, and it is also its one new failure mode: 5–8 of 1,436 replies per seed ran past the 1,536-token evaluation cap without ever emitting `\boxed{}` (`no_box` 0.09% → 0.44%), which is why `no_box` is the one sub-metric that got worse.

## 5. Results

Both sides are measured with the same harness (`eval_worlds.py --backend hf`), the same data, the same settings and the same seeds (0, 1, 2), so the deltas are like-for-like.

**READBOOK: 91.7 → 97.0 (+5.3 points).**

| metric | base (Qwen3-4B-Instruct-2507) | r1 (readbook-qwen3-4b-r1) | delta |
|---|---|---|---|
| `READBOOK` | 91.7 ± 0.0 | 97.0 ± 0.3 | +5.3 |
| `reading` | 74.1 ± 1.0 | 91.6 ± 0.2 | +17.5 |
| `abstain` | 96.0 ± 1.0 | 98.3 ± 1.2 | +2.3 |
| `edit_follow` | 83.2 ± 0.3 | 96.0 ± 0.5 | +12.8 |
| `missing_seen` | 97.2 ± 0.3 | 97.8 ± 1.0 | +0.7 |
| `real_follow` | 100.0 ± 0.0 | 98.3 ± 1.6 | -1.7 |
| `real_control` | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| `edit_memory` (lower is better) | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 |
| `missing_memory` (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.3 | +0.2 |
| `real_prior` (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.4 | +0.2 |
| `general` | 99.3 ± 0.7 | 99.8 ± 0.4 | +0.5 |
| `strict_all` | 86.0 ± 0.3 | 95.3 ± 0.2 | +9.2 |
| `no_box` (lower is better) | 0.1 ± 0.1 | 0.4 ± 0.1 | +0.3 |

The eval set is 1,436 rows over 5 splits. The three error rates (`edit_memory`, `missing_memory`, `real_prior`) are lower-is-better: `edit_memory` stayed at 0.0, while `missing_memory` and `real_prior` moved from 0.0 to 0.2 - one row each, in one seed of three. `general` is the no-notes control: it went 99.3 -> 99.8. `no_box` is the one sub-metric that got worse (0.09% -> 0.44%): the trained model reasons at length, so a few replies ran past the token cap before emitting an answer.

## 6. Does it really read? (shortcut check)

A benchmark can be passed without reading. `shortcut_check.py` runs three solvers
that never understand a relation, scored with `eval_worlds.py`'s own scorer over
all 1,436 eval rows, 3 seeds. They are given an unfair advantage: the list of
candidate names of the right type (`same_type` in the data).

| Solver | READBOOK |
|---|---|
| always "unknown" | 33.3 |
| most frequent name of the right type | 20.6 |
| name closest to the subject, linked through any shared note line | 51.2 |
| **Base Qwen3-4B** | **91.7** |
| **After training (r1)** | **97.0** |

Per question kind, against the **best** of the three shortcuts for that kind, so
the check cannot be accused of picking a weak solver:

| Question kind | Best shortcut | Base | Trained |
|---|---|---|---|
| 3 hops ("in which country is the company that X works for?") | 37 | 31 | **96** |
| follow a dated update | 38 | 64 | **96** |
| edited fact, 3 hops | 54 | 41 | **93** |
| 4 hops | 64 | 58 | **79** |

Two things are worth stating plainly.

**The multi-hop gain is the real result.** On 3-hop questions the model went
from 31% to 96% — three times better, in 54 minutes — while the best shortcut
that does no reading at all reaches 37%. The base model's 31% is *below* that
shortcut: on its own it cannot solve 3-hop questions, because it does not follow
the chain. The headline average moves only 5 points because the easy kinds were
already near 100%.

**The base model's 3-hop failures are mechanical, not random.** Classifying each
of its wrong answers by the type it gave (`failure_modes.py`; the type is read
off the note templates in `make_worlds.py`) shows: 39% answered the *continent*
where the question asked for the *country* — it walked one hop too far — 15%
answered a *city*, i.e. stopped one hop short, and 14% gave up. It is not
guessing: every wrong answer is a name that appears in the notes. Training
taught it to follow the chain exactly as far as the question asks.

**One honest caveat.** The `realworld` split is solvable by surface matching —
the best shortcut scores 100% on it, because that split tests notes vs. memory
(nothing changed, or a changed capital), not reading. So `real_follow` and
`real_control` do not evidence reading; the `fresh` and `edit_seen` splits do.

Reproduce it with:

```bash
cd competition/readbook && python shortcut_check.py .      # the three shortcut solvers
cd competition/readbook && python failure_modes.py base    # why the base model fails
```

Output: `results/shortcut_check.txt`, `results/shortcut_check.md` and
`results/failure_modes_base.txt`.

## 7. Reproducing

```bash
# the eval, on any model, 3 seeds (from the top of the repo)
cd competition/readbook && python eval_worlds.py \
  --model Chris4K/readbook-qwen3-4b-r1 \
  --data Chris4K/readbook-worlds \
  --seeds 0,1,2

# the training
cd competition/readbook && python launch_hfjobs.py \
  --config readbook-qwen3-4b.yaml --run r1 --wait
```

The training command launches `uvx whitehalo==1.3.1 launch grpo/online <config> --nproc 1`
on Hugging Face Jobs and pushes the result to the Hub; `launch_hfjobs.py` is the wrapper
that does it.

## 8. Platforms used

| Platform | What ran there | How much |
|---|---|---|
| **Hugging Face Jobs** | the training run: vLLM server + Halo GRPO trainer in one network group, 1× H200 | 54 min |
| **Hugging Face Hub** | model, dataset, this writeup | — |
| **Local RTX 5090** (32 GB) | **all evaluation**, `eval_worlds.py --backend hf` (transformers, `device_map=auto`) | 6 runs (3 seeds per side): the trained model 3.0–5.4 h each, the base model 0.3–1.4 h each |
| **White Circle** | the reward policies in `readbook-policies.json` were **authored but not used in training** — no White Circle environment was provisioned, so run 2 did not run and the shipped r1 has an accuracy-only reward | — |

Modal was tried for the evaluation harness and **could not be used**: the account
has no payment method, so every GPU tier fails with
`InvalidError('Please add a payment method to use L4 GPU functions.')`
(`results/modal_l4_test.log`). No evaluation ran on Modal, so Modal is not
listed in `partner_tracks`. The base-model numbers and the trained-model numbers
in `results/` both come from the same local harness on the same GPU, with the
same settings, which is what makes them comparable.

## 9. Third-party materials

- **Halo** (White Circle) — the training framework. `builds_on: ["Halo (whitecircle/halo)", "Qwen/Qwen3-4B-Instruct-2507"]`.
- **Qwen3-4B-Instruct-2507** (Alibaba) — the base model.
- **ZeroFLOps** ([our own project](https://github.com/Ckal/ZeroFLops-paper)) — the idea that knowledge lives in an editable memory.

No other published work is reused.

## 10. Team lead

**Team lead: @Ckal** (Christof Kaller).

## 11. Limitations

- The notes are short — about 25 sentences of one-fact-per-line prose. Real documents are longer, messier, and contradict each other across sections.
- One model size (4B) and one task family. The result is about teaching a reader, not about general instruction-following.
- The real-world test covers capitals only, so `real_follow`/`real_prior` measure one narrow kind of contradiction.
- The training signal is a single binary accuracy reward. It rewards the right answer, not the right reasoning, and a model that gets lucky can be reinforced.
- Synthetic worlds are cleaner than reality: no distractors, no ambiguity, no partially-correct chains.

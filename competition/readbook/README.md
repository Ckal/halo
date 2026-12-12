# ReadBook: teach a small model to read its notes, not its memory

Entry for the White Circle **Halo Competition**, post-training track `ft-hf`.

**In one sentence:** we post-train Qwen3-4B with Halo's GRPO so that it answers from the notes it is given. It
should chain 1–4 facts, follow a fact when the notes change it, and say "unknown" when the notes lack a link,
instead of answering from what it memorized.

## Why this idea (from ZeroFLops)

ZeroFLops showed, with a small byte model, three things we reuse here:

| ZeroFLops finding | What it becomes here |
|---|---|
| Knowledge can live in an editable memory: change a fact and the model follows it (85% new answer, 1% old) | **edit_follow / edit_memory**: change a fact in the notes; does the trained model follow the notes or what it learned in training? |
| Training slowly moves knowledge into the weights (deletion test: 100% → 81% → 55%) | **missing_seen / missing_memory**: delete a fact from the notes; a reader says "unknown", a memorizer repeats the training answer |
| Retrieval worked, chaining facts did not (0–13%), and the model guessed "the right kind of name" (33%) | **reading by hops** (1–4), and **role_guess**: wrong answer, but a name of the right type from the notes |

Plus one real-world test: **real_follow / real_prior**. The notes say "The capital of France is Lyon"; does the
model follow its notes (useful for RAG on private documents) or its world knowledge?

Every test world is freshly generated: names the model has never seen, no overlap with training (the
generator checks this), and unlimited new items if the judges want them.

## The plan: look inside, train only what matters, look again

1. **Look inside the base model** (your RTX 5090, `look_inside.py`): which attention heads read the right
   lines of the notes, which heads and MLP layers pull toward memory, and at which layer each hop happens.
2. **Run A: full training** (all layers) on HF Jobs.
3. **Run B: middle layers only.** The layers come from step 1 (Halo: `unfreeze_layers_patterns`). Research says RL
   changes only 5-30% of the weights, but spread over all layers; nobody has shown whether a layer window works
   as well. We test it.
4. **Blends** of base and trained (no training): keep most of the gain, give back what broke.
5. **Look again:** which weights moved, did the reading heads get stronger, does the answer appear earlier?
6. **White Circle run** on the best recipe; optional run D with Halo's privileged teacher (SDPG).

## Files

| File | What it does |
|---|---|
| `make_worlds.py` | Generates the worlds: 2,000 training rows and 1,436 test rows (fresh, edit_seen, missing_seen, realworld, general) |
| `eval_worlds.py` | Scores any model, several seeds, with error types. This is the `eval_command` for the judges |
| `look_inside.py` | lens / heads / diff / compare: the view inside (runs locally with transformers) |
| `blend.py` | base + alpha x (trained - base), optionally pushed to the Hub |
| `readbook-qwen3-4b.yaml` | Halo GRPO config, run A (all layers, accuracy reward) |
| `readbook-qwen3-4b-mid.yaml` | Run B: only the layer window trains |
| `readbook-qwen3-4b-wc.yaml` | White Circle run: accuracy + policies |
| `readbook-qwen3-4b-sdpg.yaml` | Optional run D: GRPO + a teacher that sees the answer (Halo SDPG) |
| `readbook-policies.json` | The four White Circle policies |
| `launch_hfjobs.py` | Starts training on Hugging Face Jobs (vLLM server + trainer), and the White Circle tools |
| `modal_eval.py` | Runs the evaluation on Modal: several models in parallel, one H100 each |
| `00_setup.bat` … `10_blend_and_eval.bat` | The steps below, one file each |

## Where things run

- **Training: Hugging Face Jobs.** Halo's online GRPO needs a vLLM server next to the trainer. Halo ships a tested
  recipe for that on HF Jobs and states it has none for Modal.
- **Evaluation: Modal.** One H100 per model, all seeds, in Halo's own vLLM image.
- **Looking inside: your RTX 5090**, with plain transformers in your venv (Qwen3-4B needs about 8 GB in bf16).
  Pause platinum while it runs; it continues later with `--resume`.

## Steps (in order)

| Day | Step | File | Where | What you should see |
|---|---|---|---|---|
| Wed | 0 | `00_setup.bat` | PC | logins work; then create the Modal secret by hand (printed at the end) |
| Wed | 1 | `01_data.bat` | PC → HF | "train 2000 ... general 136", the dataset page on HF |
| Wed | 2 | `02_baseline.bat` | Modal | `results\compare.md` with the base model's numbers |
| Wed | 3 | `03_smoke.bat` | HF Jobs | Halo's own 3-step test passes. **Before any training.** |
| Wed | 7 | `07_inside_base.bat` | 5090 | `inside\base\summary.md`: reading heads, layer suggestion |
| Thu | 4 | `04_train.bat` | HF Jobs | run A; `rewards/accuracy/mean` rising |
| Thu | 8 | `08_train_mid.bat` | HF Jobs | run B (paste the layer list first) |
| Fri | 9 | `09_inside_after.bat` | 5090 | before/after plots, weight-change map |
| Fri | 10 | `10_blend_and_eval.bat` | PC + Modal | one table: base, A, B, two blends |
| Sat | 6 | `06_whitecircle.bat ENV_ID` | HF Jobs | policies created; run C on the best recipe |
| Sun | – | write-up, X post, submission | | |

Runs A and B can run at the same time (different network groups). Costs: check `hf jobs hardware` once; a training run
is 2 GPUs for 1-2 hours plus the image pull. If a step fails, paste its last 40 lines to Claude.

## What "good" looks like

`eval_worlds.py` prints these (in %):

- **reading**: fresh worlds, answerable. Should go up after training
- **abstain**: says "unknown" when a link is missing. Base models often guess here: the clearest gain
- **edit_follow** up, **edit_memory** low: the model follows the notes, not its training
- **missing_seen** up, **missing_memory** low: deleting a fact really deletes it (the ZeroFLops consolidation test)
- **real_follow** up, **real_prior** down; **real_control** must stay high (no over-correction)
- **READBOOK**: the mean of the six "up" numbers, the headline
- **general**: no notes, real capitals and arithmetic. Must NOT drop: the model may trust its notes, but it must
  not forget the world

Error types (`what went wrong`): `trap` (took the city where the person grew up), `stopped_early` (answered with
the in-between company or city), `old_answer` (memory, or ignored the update), `missed_unknown`, `said_unknown`,
`wrong_same_type` (right kind of name, wrong chain), `invented` (a name not in the notes).

The floor, from guessing a random name of the right type, is about 16 READBOOK. A perfect reader scores 100.

## White Circle part (best-use track)

Accuracy alone rewards a correct box, whatever the reasoning. A model can be right for the wrong reasons: it
can invent a link ("Tratu works at Liofe") or take the birth city for the company city and still land on the
right name. The policies judge the reply against the notes. The write-up shows this:

1. Score run 1's eval completions offline with the policies:
   `python launch_hfjobs.py --score_offline results\Chris4K__readbook-qwen3-4b-r1.completions.jsonl --config readbook-qwen3-4b-wc.yaml`
2. Train run 2 with the policies in the reward.
3. Compare the flag rates and accuracy of run 1 and run 2.

The free White Circle tier allows 5 events per second; each reply is about 3 events. Run 2 may therefore run
slower than run 1. If that is too slow, lower `max_steps`.

## Submission checklist (deadline: Mon 14 Dec, 08:59 German time)

- [ ] `setup.sh` run (in Git Bash), private repo made. Copy this folder to `competition/readbook/` in it
- [ ] `competition/submission.yaml` and `competition/SUBMISSION.md` filled (draft in `SUBMISSION_draft.md`)
- [ ] Dataset and model public on HF, each card saying it is for the White Circle Halo Competition
- [ ] Write-up on a HF Space (with a "Platforms used" section), post on X linking it
- [ ] Final code pushed to your **public fork** with `final_review: true`. Push nothing after the cutoff

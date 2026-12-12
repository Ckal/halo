# Draft for competition/submission.yaml (fill the [brackets] after the runs)

Paste these values into the fields of `competition/submission.yaml` in your private copy. Keep its comments and
structure. Numbers are numbers (no quotes); everything under `extra` is a quoted string.

```yaml
track: "ft-hf"
partner_tracks: [modal, white-circle]
title: "ReadBook: GRPO teaches Qwen3-4B to answer from its notes, follow edits and abstain, not recall"
description: "Online GRPO with Halo on procedurally generated fictional worlds. Each question comes with notes;
  the model must chain 1-4 facts, follow dated updates, and answer unknown when a link is missing. Eval on
  fresh worlds (new names), edited and deleted facts from training worlds (notes vs memory), and real
  countries whose capital the notes change. Idea from ZeroFLops, a byte LM whose knowledge lives in an
  editable memory."
base_commit: "[setup.sh fills this]"

run:
  command: "python competition/readbook/eval_worlds.py --model [Chris4K/readbook-qwen3-4b-r1] --data Chris4K/readbook-worlds --seeds 0,1,2"
  config: "competition/readbook/readbook-qwen3-4b.yaml"
  gpus: 1
  hardware: "H100"
  minutes: [15]

result:
  metric: "READBOOK score (mean of reading, abstain, edit_follow, missing_seen, real_follow, real_control)"
  unit: "percent"
  baseline: [base READBOOK]
  value: [trained READBOOK]
  repeats: 3
  seed: 0
  conditions: "vLLM, temperature 0.7, top_p 0.95, max 768 new tokens, 1,436 eval rows, seeds 0,1,2"
  points:
    - {label: "reading (fresh worlds, 1-4 hops)", baseline: [x], value: [y]}
    - {label: "abstain (missing link)", baseline: [x], value: [y]}
    - {label: "edit_follow (changed fact)", baseline: [x], value: [y]}
    - {label: "edit_memory (old answer, lower is better)", baseline: [x], value: [y]}
    - {label: "missing_seen (deleted fact)", baseline: [x], value: [y]}
    - {label: "real_follow (notes change a real capital)", baseline: [x], value: [y]}
    - {label: "real_control (true capital)", baseline: [x], value: [y]}
    - {label: "general: capitals without notes (must not drop)", baseline: [x], value: [y]}
    - {label: "general: arithmetic without notes (must not drop)", baseline: [x], value: [y]}

finetune:
  checkpoint: "Chris4K/readbook-qwen3-4b-r1"
  recipe: "competition/readbook/readbook-qwen3-4b.yaml"
  command: "python competition/readbook/launch_hfjobs.py --config competition/readbook/readbook-qwen3-4b.yaml --run r1 --wait"
  dataset: "Chris4K/readbook-worlds"
  dataset_code: "competition/readbook/make_worlds.py"
  generated_with: []          # no model generated the data: it is procedural
  eval_command: "python competition/readbook/eval_worlds.py --model MODEL --data Chris4K/readbook-worlds --seeds 0,1,2"
  eval_data: "Chris4K/readbook-worlds (config eval: fresh, edit_seen, missing_seen, realworld)"
  post: "[https://x.com/...]"

partner:
  used: "Modal: every evaluation (base and trained, 3 seeds, H100, Halo vLLM image). White Circle: four
    policies as a reward term in run 2 and to score run 1 offline. Hugging Face: training on HF Jobs,
    dataset, model, Space write-up."
  url: "[https://huggingface.co/spaces/Chris4K/readbook]"
  video: ""

final_review: false           # true only in the very last commit
builds_on: ["Halo (whitecircle/halo)", "Qwen/Qwen3-4B-Instruct-2507"]
writeup: "[https://huggingface.co/spaces/Chris4K/readbook]"
agents: [{name: "Claude", model: "Claude Opus 5.5"}]
limitations: "Synthetic worlds with short notes (about 25 sentences); real documents are longer and messier.
  One model size. The real-world test covers capitals only."
extra: {model: "Qwen/Qwen3-4B-Instruct-2507"}
```

Note: Hugging Face is not one of the partner best-use tracks (modal, baseten, nebius, openrouter, firecrawl,
lovable, white-circle), so it is listed under `used` but not in `partner_tracks`.

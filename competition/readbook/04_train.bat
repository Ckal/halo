@echo off
REM Run 1: GRPO on ReadBook, accuracy reward only (2x H200, roughly 1-2 hours).
REM Keep this window open: when the trainer ends, it stops the vLLM job so you do not pay for it.
python launch_hfjobs.py --config readbook-qwen3-4b.yaml --run r1 --wait

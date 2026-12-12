@echo off
REM Score the untrained Qwen3-4B on Modal (1 H100, 3 seeds, ~10-15 min). Writes results\compare.md
if not defined HF_USER set HF_USER=Chris4K
modal run modal_eval.py --models Qwen/Qwen3-4B-Instruct-2507 --data %HF_USER%/readbook-worlds

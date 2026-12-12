@echo off
REM Base vs trained on Modal, 3 seeds each, in parallel. Writes results\compare.md
if not defined HF_USER set HF_USER=Chris4K
modal run modal_eval.py --models Qwen/Qwen3-4B-Instruct-2507,%HF_USER%/readbook-qwen3-4b-r1 --data %HF_USER%/readbook-worlds

@echo off
REM After training: what changed inside? (RTX 5090; about 30-40 minutes for both runs)
if not defined HF_USER set HF_USER=Chris4K
python look_inside.py all --model %HF_USER%/readbook-qwen3-4b-r1 --data data\readbook --out inside\r1
python look_inside.py diff --model Qwen/Qwen3-4B-Instruct-2507 --trained %HF_USER%/readbook-qwen3-4b-r1 --out inside\diff_r1
python look_inside.py compare --a inside\base --b inside\r1 --out inside\base_vs_r1
python look_inside.py all --model %HF_USER%/readbook-qwen3-4b-mid --data data\readbook --out inside\mid
python look_inside.py compare --a inside\base --b inside\mid --out inside\base_vs_mid

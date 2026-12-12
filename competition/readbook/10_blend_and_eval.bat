@echo off
REM Blend base + trained (no training), then score everything on Modal side by side.
if not defined HF_USER set HF_USER=Chris4K
python blend.py --trained %HF_USER%/readbook-qwen3-4b-r1 --alpha 0.5 --out blends\r1-a50 --push %HF_USER%/readbook-qwen3-4b-r1-a50
python blend.py --trained %HF_USER%/readbook-qwen3-4b-r1 --alpha 0.75 --out blends\r1-a75 --push %HF_USER%/readbook-qwen3-4b-r1-a75
modal run modal_eval.py --models Qwen/Qwen3-4B-Instruct-2507,%HF_USER%/readbook-qwen3-4b-r1,%HF_USER%/readbook-qwen3-4b-mid,%HF_USER%/readbook-qwen3-4b-r1-a50,%HF_USER%/readbook-qwen3-4b-r1-a75 --data %HF_USER%/readbook-worlds

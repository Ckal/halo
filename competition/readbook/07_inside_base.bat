@echo off
REM Look inside the BASE model on your RTX 5090 (pause platinum first). About 10-20 minutes.
REM Writes inside\base\  : lens.png, heads.png, summary.md (with the suggested layers for the middle-layers run)
pip install -U "transformers>=4.51" matplotlib safetensors huggingface_hub
python look_inside.py all --model Qwen/Qwen3-4B-Instruct-2507 --data data\readbook --out inside\base

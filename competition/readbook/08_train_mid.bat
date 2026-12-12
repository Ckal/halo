@echo off
REM Run B: train ONLY the middle layers. First paste the layer list from inside\base\summary.md
REM into readbook-qwen3-4b-mid.yaml (unfreeze_layers_patterns).
python launch_hfjobs.py --config readbook-qwen3-4b-mid.yaml --run mid --wait

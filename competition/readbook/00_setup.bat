@echo off
REM ReadBook - one-time setup on Windows. Run in the readbook folder.
if not defined HF_USER set HF_USER=Chris4K
pip install -U "huggingface_hub>=1.8.0" modal pyyaml
echo.
echo === Hugging Face login: use a token with write + job.write rights
hf auth login
hf auth whoami
echo.
echo === Modal login (opens the browser)
modal setup
echo.
echo === Bucket for checkpoints (private)
hf buckets create readbook-runs --private --exist-ok
echo.
echo LAST STEP, by hand (paste your HF token):
echo    modal secret create huggingface-secret HF_TOKEN=hf_xxxxxxxx

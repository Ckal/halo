@echo off
REM Prove the HF Jobs setup with Halo's own 3-step GSM8K smoke test (2x H200, a few minutes + image pull).
REM Success = the trainer log ends with 3 training steps and "trainer finished: COMPLETED".
python launch_hfjobs.py --shipped_smoke --run smoke --wait

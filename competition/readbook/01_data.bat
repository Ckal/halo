@echo off
REM Make the worlds and put them on the Hub (private for now).
if not defined HF_USER set HF_USER=Chris4K
python make_worlds.py --out data\readbook || goto :err
hf repos create %HF_USER%/readbook-worlds --repo-type dataset --private --exist-ok || goto :err
hf upload %HF_USER%/readbook-worlds data\readbook . --repo-type dataset || goto :err
echo Done: https://huggingface.co/datasets/%HF_USER%/readbook-worlds
goto :eof
:err
echo FAILED - paste the lines above to Claude.

@echo off
REM White Circle: (a) create the 4 policies, (b) edit readbook-qwen3-4b-wc.yaml, (c) train run 2.
REM Needs: set WHITECIRCLE_API_KEY=wc...   and your environment id from us.whitecircle.com/environments
if not defined WHITECIRCLE_API_KEY ( echo set WHITECIRCLE_API_KEY=wc... first & goto :eof )
if "%1"=="" ( echo usage: 06_whitecircle.bat YOUR_ENVIRONMENT_ID & goto :eof )
python launch_hfjobs.py --create_policies %1 --dry_policies
echo.
echo Check the plan above. Press a key to CREATE the policies, or Ctrl+C to stop.
pause
python launch_hfjobs.py --create_policies %1
echo.
echo Now copy environment_id and the 4 policy ids from the log into readbook-qwen3-4b-wc.yaml,
echo then run:  python launch_hfjobs.py --config readbook-qwen3-4b-wc.yaml --run r2 --wait

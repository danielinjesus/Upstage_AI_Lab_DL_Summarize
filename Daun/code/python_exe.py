import os
import sys

print(os.getcwd())
print(sys.executable)

# # pandas가 설치된 모든 실행환경 확인
# #!/bin/bash

# # 모든 Python 경로 확인
# PYTHON_PATHS=$(which -a python python3)

# echo "Checking for pandas in all Python environments..."
# for PYTHON in $PYTHON_PATHS; do
#     echo "Checking: $PYTHON"
#     $PYTHON -m pip list | grep pandas && echo "Found pandas in $PYTHON" || echo "No pandas in $PYTHON"
#     echo "---------------------------------------"
# done

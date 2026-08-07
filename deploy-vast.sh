#!/usr/bin/env bash
# Set up a fresh Vast.ai box for llm65 training.
#   ssh -p <port> root@<ip> 'bash -s' < deploy-vast.sh
set -euo pipefail

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
python -c "import torch; torch.zeros(8, device='cuda') @ torch.zeros(8, 8, device='cuda'); print('kernel launch: OK')"

echo "=== deps ==="
pip install -q --no-input numpy pydantic
apt-get -qq update && apt-get -qq install -y tmux rsync >/dev/null 2>&1 || true

echo "=== ready ==="
echo "rsync the repo, then:  cd /root/llm65 && python -m training.train --tier 0"

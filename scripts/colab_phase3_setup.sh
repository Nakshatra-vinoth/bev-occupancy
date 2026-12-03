#!/usr/bin/env bash
# Build an isolated, pinned Phase 3 environment inside a fresh Colab runtime.
set -euo pipefail

PROJECT_ROOT="${1:-/content/bev-occupancy}"
VENV_ROOT="${BEVOCC_COLAB_VENV:-/content/bevocc-venv}"
ARTIFACT_ROOT="${BEVOCC_COLAB_ARTIFACTS:?Set BEVOCC_COLAB_ARTIFACTS to a Drive directory.}"

python3 - <<'PY'
import sys
if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(
        f"Unsupported Colab Python {sys.version.split()[0]}; BEV-Occ requires >=3.10,<3.13. "
        "Select Colab runtime version 2026.07 (Python 3.12), reconnect, and rerun."
    )
print("Host Python:", sys.version)
PY

command -v nvidia-smi >/dev/null || {
  echo "nvidia-smi is unavailable. Select a GPU runtime before continuing." >&2
  exit 1
}
nvidia-smi

test -f "${PROJECT_ROOT}/pyproject.toml" || {
  echo "Repository not found at ${PROJECT_ROOT}. Clone the required branch first." >&2
  exit 1
}
mkdir -p "${ARTIFACT_ROOT}/logs"

python3 -m venv --clear "${VENV_ROOT}"
PYTHON="${VENV_ROOT}/bin/python"
"${PYTHON}" -m pip install --upgrade \
  "pip==24.3.1" "setuptools==75.3.0" "wheel==0.44.0"

# Official PyTorch 2.5.1 CUDA 12.4 wheels. The wheel carries its CUDA runtime;
# the Colab NVIDIA driver must be new enough, which is checked below.
"${PYTHON}" -m pip install \
  "torch==2.5.1" "torchvision==0.20.1" \
  --index-url https://download.pytorch.org/whl/cu124

"${PYTHON}" -m pip install \
  "efficientnet-pytorch==0.7.1" "numpy==1.26.4" "Pillow==10.4.0"
"${PYTHON}" -m pip install -r "${PROJECT_ROOT}/requirements/nuscenes.txt"
"${PYTHON}" -m pip install -r "${PROJECT_ROOT}/requirements/training.txt"
"${PYTHON}" -m pip install --no-deps -e "${PROJECT_ROOT}"
"${PYTHON}" -m pip check

"${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path
import platform
import subprocess
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "Pinned PyTorch installed, but torch.cuda.is_available() is false. "
        "Do not continue or claim GPU compatibility."
    )
device = torch.cuda.current_device()
props = torch.cuda.get_device_properties(device)
nvidia = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
report = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torchvision": __import__("torchvision").__version__,
    "torch_cuda_runtime": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "cuda_available": True,
    "device": props.name,
    "compute_capability": [props.major, props.minor],
    "total_memory_bytes": props.total_memory,
    "nvidia_smi": nvidia,
}
output = Path(os.environ["BEVOCC_COLAB_ARTIFACTS"]) / "environment_preflight.json"
output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

"${PYTHON}" -m pip freeze > "${ARTIFACT_ROOT}/environment_pip_freeze.txt"
echo "Colab environment ready at ${VENV_ROOT}. This is setup verification, not model compatibility proof."

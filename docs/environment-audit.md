# Phase 0 environment audit

Audit date: 2026-12-01 UTC

The implementation work was performed on:

- Ubuntu 24.04.4 LTS under WSL2 (`6.6.87.2-microsoft-standard-WSL2`)
- Intel Core Ultra 9 185H, 8 logical CPUs exposed to WSL
- 23 GiB RAM, 8 GiB swap
- Approximately 920 GiB free workspace storage
- Python 3.12.3

No `nvidia-smi`, `/dev/dxg`, or `/dev/nvidia*` device was available. CUDA and
GPU execution could therefore not be verified during Phase 0. The reproducible
smoke-test path deliberately targets CPU and does not download pretrained
weights or nuScenes.

The dependency versions target Python 3.12 on Ubuntu 24.04. PyTorch and
torchvision are kept as a matched release pair. Dataset and training-only
packages are separated so the offline/synthetic path remains small.

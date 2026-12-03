# Phase 3 camera-only baseline workflow

Phase 3 uses the Phase 1 camera geometry and the Phase 2
`bevocc-observed-occupancy-v1` targets. LiDAR is used only to generate labels;
it is never a model input.

## Environment and data

Activate the repository-local environment and point the configuration at the
dataset and generated targets:

```bash
source .venv/bin/activate
export BEVOCC_NUSCENES_ROOT=/mnt/c/Users/Nakshatra/Downloads/v1.0-mini
export BEVOCC_GT_DIR=outputs/phase3/gt_v1_mini
```

Generate and strictly validate all mini targets before training:

```bash
python scripts/generate_gt.py \
  --dataroot "$BEVOCC_NUSCENES_ROOT" --version v1.0-mini \
  --output-dir "$BEVOCC_GT_DIR" --num-sweeps 1
python scripts/validate_gt_dataset.py \
  --dataroot "$BEVOCC_NUSCENES_ROOT" --version v1.0-mini \
  --gt-dir "$BEVOCC_GT_DIR" \
  --output outputs/phase3/gt_v1_mini/validation_report.json
```

## Gated experiments

Run the deterministic tiny-set diagnostic first. `--overfit` evaluates on the
exact stored training-token list. The compact configuration retains all six
cameras and the Lift-Splat/BEV encoder path, but reduces image and channel
sizes for CPU feasibility. It uses batch size two because the initial
batch-size-one run exposed a material train/eval BatchNorm statistics gap.
Its positive-class weight is the mini-train valid-cell FREE/OCCUPIED ratio
(3,214,542 / 421,260 = 7.630779), computed without using validation labels.
Training configs use the ImageNet EfficientNet-B4 checkpoint published by
EfficientNet-PyTorch and a 0.1 backbone learning-rate multiplier. Synthetic
tests and the default configuration remain offline (`backbone_pretrained=False`).
The downloaded file is 77,999,237 bytes with SHA-256
`6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959`;
the source URL is stored in both Phase 3 configurations.

```bash
python train.py --config configs/bevocc_phase3_tiny.py \
  --experiment-dir outputs/phase3/tiny_overfit --seed 2026 \
  --train-limit 8 --overfit --cpu-threads 4
python scripts/summarize_experiment.py outputs/phase3/tiny_overfit
```

Do not start mini training unless this test demonstrates convincing
memorization and checkpoint/resume has been verified. A GPU workflow is
prepared, but not executed by this document:

```bash
python train.py --config configs/bevocc_phase3_mini_gpu.py \
  --experiment-dir outputs/phase3/mini_gpu --seed 2026
```

Evaluate exactly the checkpoint's recorded tiny subset and create qualitative
artifacts with explicit FREE/OCCUPIED/UNKNOWN ground truth:

```bash
python evaluate.py --config configs/bevocc_phase3_tiny.py \
  --checkpoint outputs/phase3/tiny_overfit/checkpoints/best.pth \
  --split train --checkpoint-tokens train \
  --output outputs/phase3/tiny_overfit/evaluation.json
python inference.py --config configs/bevocc_phase3_tiny.py \
  --checkpoint outputs/phase3/tiny_overfit/checkpoints/best.pth \
  --split train --checkpoint-tokens train --num-samples 3 --seed 2026 \
  --output-dir outputs/phase3/tiny_overfit/qualitative
```

Every experiment directory records its configuration, command, token lists,
seed, package versions, hardware, Git HEAD, working-tree status, and diff hash.
Model-only latency excludes loading, preprocessing, and host-to-device copies;
the JSON output records this scope explicitly.

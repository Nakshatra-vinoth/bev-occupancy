# Phase 3 Google Colab GPU execution gate

This workflow completes the camera-only Phase 3 mini baseline. It does not add
LiDAR inference or begin Phase 4. It has been prepared but **has not been run on
Colab**, so GPU compatibility and memory fit remain unverified until every gate
below passes in an actual GPU runtime.

## Runtime selection and expected inputs

In Colab choose **Runtime > Change runtime type**:

- Hardware accelerator: NVIDIA GPU (T4 or better).
- Runtime version: `2026.07`, which provides Python 3.12.13.

Do not use the current Python 3.13 runtime: the project declares
`requires-python = ">=3.10,<3.13"`. The setup script fails instead of weakening
that constraint. Colab runtime versions change over time; if `2026.07` is no
longer offered, select another available Python 3.10–3.12 runtime and retain the
same pinned project environment.

Before starting, place a complete nuScenes mini checkout in Google Drive:

```text
MyDrive/bevocc-phase3/datasets/nuscenes-mini/
  maps/
  samples/
  sweeps/
  v1.0-mini/
```

The `sweeps/` directory is required for checkout validation even though labels
use one keyframe sweep. No checkpoint or generated target is required initially.
Allow at least 10 GiB of free Drive space for source data, repeated checkpoints,
logs, and visualizations, plus at least 6 GiB of `/content` disk for the runtime
environment and local dataset copy.

## Colab cells, in exact order

### 1. Mount Drive and define stable paths

```python
from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_ROOT = "/content/drive/MyDrive/bevocc-phase3"
EXPERIMENT = f"{DRIVE_ROOT}/experiments/mini_gpu_seed2026"
os.environ.update({
    "BEVOCC_DRIVE_ROOT": DRIVE_ROOT,
    "BEVOCC_COLAB_ARTIFACTS": EXPERIMENT,
    "BEVOCC_COLAB_VENV": "/content/bevocc-venv",
    "BEVOCC_NUSCENES_ROOT": "/content/nuscenes-mini",
    "BEVOCC_GT_DIR": f"{DRIVE_ROOT}/ground_truth/bevocc-observed-occupancy-v1",
    "TORCH_HOME": f"{DRIVE_ROOT}/cache/torch",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
})
```

### 2. Clone the required branch

```bash
%%bash
set -euo pipefail
REPO=/content/bev-occupancy
URL=https://github.com/Nakshatra-vinoth/bev-occupancy.git
BRANCH=feature/multisensor-perception
PIN="$BEVOCC_DRIVE_ROOT/source_commit.txt"
if [[ ! -d "$REPO/.git" ]]; then
  git clone --branch "$BRANCH" --single-branch "$URL" "$REPO"
else
  git -C "$REPO" remote get-url origin | grep -Fx "$URL"
  git -C "$REPO" fetch origin "$BRANCH"
fi
if [[ -f "$PIN" ]]; then
  COMMIT="$(tr -d '[:space:]' < "$PIN")"
  if ! git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
    git -C "$REPO" fetch origin "$COMMIT"
  fi
  git -C "$REPO" checkout --detach "$COMMIT"
  echo "Reusing pinned branch commit $COMMIT"
else
  git -C "$REPO" checkout "$BRANCH"
  git -C "$REPO" pull --ff-only origin "$BRANCH"
  git -C "$REPO" rev-parse HEAD > "$PIN"
  echo "Pinned first-run branch commit $(cat "$PIN")"
fi
git -C "$REPO" rev-parse HEAD
git -C "$REPO" status --short
```

The first run clones the requested branch and pins its exact commit to Drive.
Later runtimes use that commit even if the remote branch moves. The branch must
contain the Phase 3 files described by this document before first execution.

### 3. Build the isolated CUDA environment

```bash
%%bash
set -euo pipefail
mkdir -p "$BEVOCC_COLAB_ARTIFACTS/logs"
set -o pipefail
bash /content/bev-occupancy/scripts/colab_phase3_setup.sh \
  /content/bev-occupancy 2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/setup.log"
```

This creates a fresh `/content/bevocc-venv` on every runtime, installs official
PyTorch 2.5.1/torchvision 0.20.1 CUDA 12.4 wheels, installs pinned project
dependencies, verifies CUDA, and saves the environment report and `pip freeze`
to Drive. The CUDA wheel contains its runtime; `nvidia-smi` reports the driver's
maximum supported CUDA version and need not show exactly 12.4.

### 4. Copy the read-only dataset to Colab-local storage

```bash
%%bash
set -euo pipefail
SOURCE="$BEVOCC_DRIVE_ROOT/datasets/nuscenes-mini"
DEST="$BEVOCC_NUSCENES_ROOT"
test -d "$SOURCE/v1.0-mini" && test -d "$SOURCE/samples" && test -d "$SOURCE/sweeps"
mkdir -p "$DEST"
rsync -a --info=progress2 "$SOURCE/" "$DEST/"
df -h /content
```

Training reads images from local ephemeral storage for performance. Drive
remains the source of truth and is copied again after a runtime reset.

### 5. Run regression and synthetic gates

```bash
%%bash
set -euo pipefail
cd /content/bev-occupancy
PY=/content/bevocc-venv/bin/python
set -o pipefail
$PY -m unittest discover -s tests -v 2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/tests.log"
$PY scripts/smoke_test.py 2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/synthetic_smoke.log"
$PY -m pip check 2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/pip_check.log"
```

All commands must exit zero. These tests remain offline and do not prove CUDA
model compatibility.

### 6. Verify nuScenes, complete GT, and validate every target

```bash
%%bash
set -euo pipefail
cd /content/bev-occupancy
PY=/content/bevocc-venv/bin/python
mkdir -p "$BEVOCC_GT_DIR" "$BEVOCC_COLAB_ARTIFACTS/data_validation"
set -o pipefail
$PY scripts/verify_nuscenes_mini.py \
  --dataroot "$BEVOCC_NUSCENES_ROOT" \
  --output "$BEVOCC_COLAB_ARTIFACTS/data_validation/nuscenes_mini.json" \
  2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/dataset_verify.log"
$PY scripts/generate_gt.py \
  --dataroot "$BEVOCC_NUSCENES_ROOT" --version v1.0-mini \
  --output-dir "$BEVOCC_GT_DIR" --num-sweeps 1 \
  2>&1 | tee -a "$BEVOCC_COLAB_ARTIFACTS/logs/gt_generation.log"
$PY scripts/validate_gt_dataset.py \
  --dataroot "$BEVOCC_NUSCENES_ROOT" --version v1.0-mini \
  --gt-dir "$BEVOCC_GT_DIR" \
  --output "$BEVOCC_COLAB_ARTIFACTS/data_validation/gt_validation.json" \
  2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/gt_validation.log"
```

Generation is restart-safe: existing `.npz` files are skipped, missing files
are generated, and strict validation must report 404/404 valid targets with no
missing, unexpected, or failed targets.

### 7. Run the real-data GPU smoke test

```bash
%%bash
set -euo pipefail
cd /content/bev-occupancy
PY=/content/bevocc-venv/bin/python
set -o pipefail
$PY scripts/gpu_real_smoke_test.py \
  --config configs/bevocc_phase3_mini_gpu.py \
  --output "$BEVOCC_COLAB_ARTIFACTS/gpu_real_smoke.json" \
  2>&1 | tee "$BEVOCC_COLAB_ARTIFACTS/logs/gpu_real_smoke.log"
```

This performs one AMP forward/backward pass at the exact configured batch size
on two real mini-train samples and records peak allocated/reserved memory. Do
not launch training if it fails, produces a non-finite loss, or reports OOM.

### 8. Launch or resume official mini training

```bash
%%bash
set -euo pipefail
cd /content/bev-occupancy
PY=/content/bevocc-venv/bin/python
EXP="$BEVOCC_COLAB_ARTIFACTS"
RESUME=()
if [[ -f "$EXP/checkpoints/latest.pth" ]]; then
  RESUME=(--resume "$EXP/checkpoints/latest.pth")
  echo "Resuming from $EXP/checkpoints/latest.pth"
else
  echo "Starting a new official mini experiment"
fi
set -o pipefail
$PY train.py \
  --config configs/bevocc_phase3_mini_gpu.py \
  --experiment-dir "$EXP" --seed 2026 --gpu 0 \
  "${RESUME[@]}" 2>&1 | tee -a "$EXP/logs/training.log"
```

The experiment uses all 323 official mini-train samples and evaluates all 81
mini-val samples after every epoch. Temporal fusion remains disabled. The
nominal configuration is unchanged architecturally: six cameras, 256x704
images, 112 depth bins, 160 image features, and a 200x200 BEV. It runs 24
epochs with batch two, AMP, and accumulation two.

### 9. Evaluate, visualize, summarize, and close the gate

```bash
%%bash
set -euo pipefail
cd /content/bev-occupancy
PY=/content/bevocc-venv/bin/python
EXP="$BEVOCC_COLAB_ARTIFACTS"
BEST="$EXP/checkpoints/best.pth"
test -f "$BEST"
set -o pipefail
$PY evaluate.py \
  --config configs/bevocc_phase3_mini_gpu.py --checkpoint "$BEST" \
  --split val --batch-size 1 --gpu 0 \
  --output "$EXP/evaluation.json" \
  2>&1 | tee "$EXP/logs/evaluation.log"
$PY inference.py \
  --config configs/bevocc_phase3_mini_gpu.py --checkpoint "$BEST" \
  --split val --num-samples 10 --seed 2026 --gpu 0 \
  --output-dir "$EXP/qualitative" \
  2>&1 | tee "$EXP/logs/qualitative.log"
$PY scripts/summarize_experiment.py "$EXP" \
  2>&1 | tee "$EXP/logs/summary.log"
$PY scripts/check_phase3_completion.py \
  --experiment-dir "$EXP" \
  --gt-report "$EXP/data_validation/gt_validation.json" \
  --gpu-smoke-report "$EXP/gpu_real_smoke.json" \
  --output "$EXP/phase3_completion_gate.json" \
  2>&1 | tee "$EXP/logs/completion_gate.log"
```

## Resume after a runtime reset

1. Select the same Python 3.12 GPU runtime and mount the same Drive.
2. Repeat cells 1–7. Environment and local dataset storage are ephemeral;
   checkpoints and labels are not.
3. Run cell 8 unchanged. It detects `checkpoints/latest.pth` and restores model,
   optimizer, scheduler, AMP scaler, RNG, token lists, epoch, and global step.
4. After training reaches epoch 23, run cell 9.

Do not rename the Drive experiment or dataset roots between sessions: strict
resume validation compares the complete resolved configuration. Do not delete
`source_commit.txt`; it prevents a branch update from changing code mid-run.

## Drive layout

```text
MyDrive/bevocc-phase3/
  source_commit.txt                    # immutable source revision for resume
  cache/torch/                         # persistent EfficientNet weights
  datasets/nuscenes-mini/             # user-provided source dataset
  ground_truth/bevocc-observed-occupancy-v1/
    <404 sample-token>.npz
    generation_manifest.json
  experiments/mini_gpu_seed2026/
    checkpoints/{latest,best,epoch_*}.pth
    tensorboard/
    logs/
    qualitative/
    data_validation/
    config_snapshot.json
    reproducibility.json
    pip_freeze.txt
    environment_preflight.json
    environment_pip_freeze.txt
    gpu_real_smoke.json
    history.json
    evaluation.json
    training_summary.json
    training_curves.png
    phase3_completion_gate.json
```

## Memory-sensitive components and OOM policy

The dominant allocation is Lift-Splat's explicit six-camera depth/context
volume: batch 2 x 6 cameras x 112 depth bins x 160 context channels over the
16x44 stride-16 feature grid. That tensor alone is 151,388,160 elements
(approximately 289 MiB in FP16 or 578 MiB in FP32), and autograd retains
additional intermediates. EfficientNet activations, the 200x200 BEV encoder,
AdamW states, gradients, and three deep-supervision logits add to the peak.
AMP is already enabled, and `expandable_segments` reduces allocator
fragmentation.

The workflow does not silently reduce resolution, depth bins, cameras, or BEV
extent. If the exact batch-two smoke test OOMs on a particular T4:

1. Stop; preserve `gpu_real_smoke.log` and the allocator report.
2. Do not claim GPU compatibility and do not launch full training.
3. The first non-architectural fallback to review is batch one with accumulation
   four in a separately named experiment. It changes BatchNorm behavior and
   must be documented and revalidated; it is intentionally not selected
   automatically.
4. Any reduction in image resolution, feature width, depth bins, cameras, or
   BEV bounds is an architecture/scientific change and requires explicit
   approval before use.

## Phase 3 completion criteria

Phase 3 is complete only when:

- setup, all regression tests, synthetic smoke, dataset verification, strict GT
  validation, and real-data GPU smoke all pass;
- all 24 epochs finish on 323 mini-train samples, with resume tested if a reset
  occurs;
- `best.pth` evaluates on all 81 official mini-val samples with finite IoU,
  precision, recall, accuracy, distance-weighted error, class balance, and
  distance-bin metrics;
- qualitative validation outputs are manually inspected for orientation and
  UNKNOWN masking;
- CUDA memory, versions, Git revision, full configuration, seed, logs,
  checkpoints, history, environment, and results persist in Drive;
- `phase3_completion_gate.json` reports `"status": "pass"`;
- results are reported as measured mini results without comparison to the
  historical unverified numbers.

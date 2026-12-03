# BEV-Occ

BEV-Occ is a camera-based bird's-eye-view occupancy research framework. Its
current baseline preserves the original EfficientNet-B4, learned depth,
Lift-Splat, multi-scale BEV encoder, and binary occupancy-head design.

The repository is being validated incrementally. It is research software, not
a safety-certified autonomous-driving component.

## Current Phase 3 status

Phase 0 made the camera-only baseline importable and reproducible. Phase 1
standardizes BEV tensors as `[batch, channels, y, x]`, corrects camera-to-keyframe
transforms, verifies stride-16 backbone output, and repairs temporal warping and
ConvGRU channel handling. Geometry and temporal sequencing have also passed a
nuScenes mini real-data gate. Temporal fusion remains opt-in. No LiDAR input
branch, camera-LiDAR fusion, 3D detection, or tracking is implemented.

Phase 2 adds single-sweep LiDAR ray supervision with explicit FREE, OCCUPIED
and UNKNOWN semantics. The model remains camera-only and binary; a validity
mask excludes UNKNOWN cells from loss and metrics. See
[docs/occupancy-supervision.md](docs/occupancy-supervision.md).

Phase 3 adds reproducible experiment manifests, deterministic subsets,
checkpoint/resume state, class-balance metrics, traceable evaluation timing,
and qualitative prediction panels. All 404 nuScenes-mini occupancy targets were
strictly validated. An eight-sample, six-camera CPU diagnostic deliberately
overfit its training samples (best valid-cell IoU 0.9135); this is a pipeline
sanity result, **not** mini-validation performance or a benchmark. Official
mini-train/mini-val training was not run because the available machine has no
CUDA device and the measured CPU cost is impractical. See
[docs/phase3_baseline.md](docs/phase3_baseline.md).

The unexecuted, resumable Google Colab GPU workflow for completing official
mini-train/mini-val evaluation is documented in
[docs/phase3_colab_gpu.md](docs/phase3_colab_gpu.md). GPU compatibility remains
unverified until its real-data CUDA smoke and completion gates pass.

The historical README reported the following nuScenes validation values:

| Model | Occupancy IoU | Distance-weighted error | FPS |
|---|---:|---:|---:|
| IPM baseline | 28.3 | 0.412 | 45 |
| LSS (reproduced) | 38.7 | 0.298 | 22 |
| BEV-Occ | 42.1 | 0.251 | 18 |

**These values are unverified.** The repository contains no baseline
implementations, checkpoints, logs, hardware protocol, or experiment manifests
that reproduce them. They must not be treated as established benchmark results.

## Architecture

The active baseline is:

```text
six camera images
  -> EfficientNet-B4 endpoint features + FPN-style fusion (stride 16)
  -> categorical per-pixel depth and context features
  -> Lift-Splat scatter into a 2D BEV grid
  -> optional ego-motion-compensated ConvGRU temporal fusion
  -> residual multi-scale BEV encoder
  -> three binary occupancy logits for deep supervision
```

The current transform is a 2D pillar splat. It does not implement the formerly
claimed learned height-aware pooling. Coordinate mathematics are specified in
[docs/coordinate-conventions.md](docs/coordinate-conventions.md).

## Repository layout

```text
bevocc/                 importable Python package
  data/                 nuScenes dataset adapter
  models/               camera model components
configs/                validated experiment configurations
scripts/                GT generation, smoke and diagnostic scripts
tests/                  automated unit and CPU execution tests
notebooks/              legacy, unexecuted Colab prototype (reference only)
requirements/           pinned dependency groups
train.py                training entry point
evaluate.py             evaluation entry point
inference.py            visualization entry point
```

## Reproducible Ubuntu 24.04 / WSL environment

Python 3.12 is recommended. Never install the project into system Python.

### CPU-only verification environment

```bash
cd /path/to/bev-occupancy
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/lock-cpu.txt
python -m pip install --no-deps -e .
```

Run the offline checks:

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

The smoke test does not download nuScenes, checkpoints, or pretrained weights.

The legacy Colab notebook is retained for provenance, but it duplicates older
code, has no recorded executed outputs, and is not a supported entry point.

### Full nuScenes/training environment

For an exactly resolved CPU environment, create/activate `.venv` and run:

```bash
python -m pip install -r requirements/lock-full-cpu.txt
python -m pip install --no-deps -e .
```

The smaller `requirements/*.txt` groups pin direct dependencies and are useful
when building a CUDA-specific environment; the `lock-*-cpu.txt` files also pin
the transitive dependency graph used for CPU verification.

For NVIDIA WSL, first verify that `nvidia-smi` works inside WSL, then select the
PyTorch CUDA wheel index appropriate for the installed Windows driver from the
official PyTorch installation matrix. GPU execution was not available during
Phase 0 or Phase 1 and is not claimed as verified.

Pretrained EfficientNet weights are disabled by default. Set
`model.backbone_pretrained=True` only when weight download/cache access is
available.

## nuScenes data

Set `data.dataroot` and `data.gt_dir` in the selected configuration. The
expected basic layout is:

```text
data/nuscenes/
  maps/
  samples/
  sweeps/
  v1.0-trainval/  # or v1.0-mini/
  bev_gt/
```

Generate metadata-backed observed occupancy targets with:

```bash
python scripts/generate_gt.py --dataroot data/nuscenes --version v1.0-mini \
  --num-sweeps 1
```

Missing GT is a hard error; the loader never substitutes an all-free grid.
For mini experiments use the Phase 3 configurations documented above; train/val are mapped to the
official `mini_train`/`mini_val` scene lists.

## Entry points

```bash
python train.py --config configs/bevocc_mini.py
python evaluate.py --config configs/bevocc_mini.py \
  --checkpoint checkpoints/mini/best.pth --output outputs/mini_metrics.json
python inference.py --config configs/bevocc_mini.py \
  --checkpoint checkpoints/mini/best.pth --num-samples 5
```

These commands require a correctly installed nuScenes environment and generated
GT. No trained checkpoint is included.

## Known limitations after Phase 3

- Geometry and temporal behavior passed synthetic and nuScenes mini validation,
  but full trainval and CUDA execution remain unverified.
- Temporal training currently supports one ordered stream (`batch_size=1`) and
  detached hidden state between frames, not full backpropagation through time.
- Ground filtering assumes a locally planar road and requires QA on ramps,
  banks and uneven terrain.
- Multi-sweep supervision is disabled because dynamic compensation is not
  implemented.
- The Lift-Splat implementation explicitly materializes a large feature volume.
- Full nuScenes training, CUDA, throughput, and benchmark reproducibility are unverified.
- The reported 0.9135 IoU is memorization on eight training samples and says
  nothing about generalization. Official mini validation remains unmeasured.
- The sigmoid output is trained with class-weighted BCE and has not been
  calibrated as a probabilistic occupancy estimate.

## Attribution and license

Original team attribution is preserved in [AUTHORS.md](AUTHORS.md). The project
has historically declared the MIT license, but the original repository did not
include a standalone license text. Dataset users must separately comply with
nuScenes licensing terms.

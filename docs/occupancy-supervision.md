# Observed occupancy supervision

Phase 2 uses a binary model target plus an explicit validity mask. This keeps
the one-logit occupancy head while preventing unobserved cells from becoming
free negatives.

## Semantics

| Label | Value | Binary occupancy | Valid mask |
|---|---:|---:|---:|
| `UNKNOWN` | 0 | 0 (ignored) | 0 |
| `FREE` | 1 | 0 | 1 |
| `OCCUPIED` | 2 | 1 | 1 |

Loss and metrics require the validity mask. UNKNOWN cells contribute exactly
zero loss and are excluded from IoU, accuracy, precision, recall,
distance-weighted error and per-distance IoU.

The canonical geometry remains ego `x` forward, ego `y` left, tensor rows
equal to `y`, tensor columns equal to `x`, and spatial shape `(ny, nx)`.

## Single-sweep ray model

The calibrated `LIDAR_TOP` origin and returns are transformed into the LiDAR
keyframe ego frame. Returns are filtered by finite value, planar range and an
endpoint height interval. Exact 2D voxel traversal enumerates ray cells:

- cells before a non-ground endpoint receive free evidence;
- a non-ground endpoint inside the grid receives occupied evidence;
- a ground endpoint and all preceding cells receive free evidence;
- an endpoint outside the grid marks only the in-grid traversal free;
- cells with no sufficient evidence remain UNKNOWN;
- occupied evidence takes precedence when evidence conflicts.

`min_free_rays` and `min_occupied_points` configure evidence thresholds. The
baseline uses one for each. A 2D ray only establishes visibility along the
sampled beam and does not prove that every object height was observed.

## Ground filtering

The default `plane_ransac` filter uses low-height points within a configurable
near-range region as candidates. It fits deterministic seeded plane hypotheses,
rejects planes steeper than `max_slope_degrees`, selects the most supported
plane inside `distance_threshold`, and refines it by SVD. Generation fails
explicitly if no sufficiently supported low-slope plane is found.

This is a geometric approximation appropriate for one local road plane. It can
fail on banks, crests, ramps, multiple road levels and uneven terrain. Stored
metadata records all settings and fitted-plane statistics. Configurable
`height` and `none` modes exist for controlled ablations; `none` is not a claim
that every return is an obstacle.

## Multi-sweep policy

The supported baseline is one keyframe sweep. Phase 2 rejects
`num_sweeps != 1`. Ego-only aggregation aligns static geometry but leaves
moving actors at obsolete positions, creating artificial occupied trails and
contradictory free rays. Dynamic compensation is not implemented or claimed.

## File schema

Each `<sample_token>.npz` contains binary `occupancy`, binary `valid_mask`, the
three-state `labels` grid, JSON `metadata`, and JSON `statistics`. Metadata
includes schema version, source token, grid definition, sweep count, coordinate
convention, ground settings, ray settings and semantics. Legacy `.npy`
return-only targets are rejected because they cannot distinguish UNKNOWN from
FREE.

## Reproducible subset generation

```bash
python scripts/generate_gt.py \
  --dataroot /path/to/v1.0-mini \
  --version v1.0-mini \
  --output-dir outputs/phase2_occupancy/gt \
  --sample-token <token> \
  --num-sweeps 1
```

Use repeated `--sample-token` arguments or a small `--max-samples` value for
validation before considering larger generation jobs.

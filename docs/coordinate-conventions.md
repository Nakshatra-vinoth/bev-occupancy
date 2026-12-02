# Coordinate and temporal conventions

This document is normative for model, dataset, ground-truth, metrics and
visualization code.

## Ego and camera frames

Ego coordinates are right-handed: `x` points forward, `y` points left and `z`
points up. Points are column vectors when deriving transforms. `T_a_from_b`
maps a point from frame `b` into frame `a`:

```text
p_a = T_a_from_b @ p_b
```

nuScenes camera calibration supplies `T_camera_ego_from_camera` at the camera
timestamp. Camera points are projected into the LIDAR keyframe ego reference:

```text
T_reference_ego_from_camera
  = inverse(T_global_from_reference_ego)
    @ T_global_from_camera_ego
    @ T_camera_ego_from_camera
```

This extra pose chain matters because camera captures are not exactly at the
LIDAR keyframe timestamp.

## Image projection

Intrinsics refer to resized image pixels. Image resizing follows the half-pixel
center mapping, represented by `K_resized = A_resize @ K_original`, where:

```text
A_resize = [[sx, 0,  0.5*sx - 0.5],
            [0,  sy, 0.5*sy - 0.5],
            [0,  0,  1]]
```

Feature-cell centers are mapped to resized-image pixel centers as:

```text
u = (feature_x + 0.5) * image_width  / feature_width  - 0.5
v = (feature_y + 0.5) * image_height / feature_height - 0.5
```

For optical-axis depth `d`, unprojection solves:

```text
K @ p_camera = [u*d, v*d, d]
```

## BEV tensor convention

BEV tensors use image-style storage:

```text
[batch, channels, row_y, column_x]
spatial shape = (ny, nx)
```

Cell `(iy, ix)` represents:

```text
x = x_min + (ix + 0.5) * dx
y = y_min + (iy + 0.5) * dy
```

Metric-to-grid conversion is:

```text
ix = floor((x - x_min) / dx)
iy = floor((y - y_min) / dy)
```

Lift-Splat output, generated GT, losses, metrics and visualization all follow
this `[y,x]` convention. Asymmetric-grid regression tests prevent square grids
from hiding axis swaps.

## Temporal transform and inverse sampling

The dataset returns:

```text
T_current_ego_from_previous_ego
  = inverse(T_global_from_current_ego) @ T_global_from_previous_ego
```

Forward motion maps previous points into the current frame. Feature warping is
inverse sampling: each current output cell finds its previous-grid source using
the inverse transform.

For `grid_sample(..., align_corners=False)`, metric coordinates normalize as:

```text
normalized_x = 2 * (x - x_min) / (nx * dx) - 1
normalized_y = 2 * (y - y_min) / (ny * dy) - 1
```

This maps every metric cell center exactly to its tensor sample center, making
an identity ego transform an identity warp to floating-point tolerance.

Stateful temporal training/evaluation uses one ordered stream (`batch_size=1`).
Hidden state is detached between frames and reset when `is_first_frame` is true
or `scene_token` changes. This is one-step truncated recurrence, not full
backpropagation through time.

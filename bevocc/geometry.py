"""Canonical coordinate and grid geometry for BEV-Occ.

Coordinate convention
---------------------
Ego coordinates are right-handed: ``x`` points forward, ``y`` points left and
``z`` points up. A BEV tensor uses image-style storage ``[..., row_y, col_x]``;
therefore its spatial shape is ``(ny, nx)``. Cell ``(iy, ix)`` represents the
metric center ``(x_min + (ix + 0.5) * dx, y_min + (iy + 0.5) * dy)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BEVGrid:
    """Metric bounds and conversions for a ``[y, x]`` BEV tensor."""

    x_bound: tuple[float, float, float]
    y_bound: tuple[float, float, float]

    def __post_init__(self):
        for name, bound in (("x_bound", self.x_bound), ("y_bound", self.y_bound)):
            if len(bound) != 3 or bound[1] <= bound[0] or bound[2] <= 0:
                raise ValueError(f"Invalid {name}: {bound!r}")
            cells = (bound[1] - bound[0]) / bound[2]
            if abs(cells - round(cells)) > 1e-6:
                raise ValueError(f"{name} must be exactly divisible by its resolution.")

    @property
    def nx(self) -> int:
        return int(round((self.x_bound[1] - self.x_bound[0]) / self.x_bound[2]))

    @property
    def ny(self) -> int:
        return int(round((self.y_bound[1] - self.y_bound[0]) / self.y_bound[2]))

    @property
    def shape(self) -> tuple[int, int]:
        """Tensor spatial shape ``(ny, nx)``."""
        return self.ny, self.nx

    def centers(self, *, device=None, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(grid_y, grid_x)`` cell-center tensors with shape ``(ny, nx)``."""
        dtype = dtype or torch.get_default_dtype()
        xs = self.x_bound[0] + (torch.arange(self.nx, device=device, dtype=dtype) + 0.5) * self.x_bound[2]
        ys = self.y_bound[0] + (torch.arange(self.ny, device=device, dtype=dtype) + 0.5) * self.y_bound[2]
        return torch.meshgrid(ys, xs, indexing="ij")

    def metric_to_indices(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map metric points to integer tensor indices ``(iy, ix)``."""
        ix = torch.floor((x - self.x_bound[0]) / self.x_bound[2]).long()
        iy = torch.floor((y - self.y_bound[0]) / self.y_bound[2]).long()
        return iy, ix

    def indices_to_metric(self, iy: torch.Tensor, ix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map tensor indices to metric cell centers ``(x, y)``."""
        x = self.x_bound[0] + (ix.to(torch.get_default_dtype()) + 0.5) * self.x_bound[2]
        y = self.y_bound[0] + (iy.to(torch.get_default_dtype()) + 0.5) * self.y_bound[2]
        return x, y

    def normalize(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert metric coordinates for ``grid_sample(..., align_corners=False)``.

        With this convention, every BEV cell center maps exactly to its own
        sampling location: ``u = 2 * (ix + 0.5) / nx - 1``.
        """
        norm_x = 2.0 * (x - self.x_bound[0]) / (self.nx * self.x_bound[2]) - 1.0
        norm_y = 2.0 * (y - self.y_bound[0]) / (self.ny * self.y_bound[2]) - 1.0
        return norm_x, norm_y


def transform_points(transform: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Apply homogeneous transforms to points stored as row vectors."""
    ones = torch.ones_like(points[..., :1])
    homogeneous = torch.cat((points, ones), dim=-1)
    transformed = torch.matmul(homogeneous, transform.transpose(-1, -2))
    return transformed[..., :3]

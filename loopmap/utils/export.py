# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export reconstructions."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_ply(
    path: str | Path,
    points: np.ndarray,
    colors: np.ndarray,
    *,
    zero_normals: bool = False,
) -> None:
    """Write ``(N, 3)`` float points with ``(N, 3)`` uint8 RGB colors as a
    binary PLY. TSDF exports include zero normals for 3DGS readers."""
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points must be (N, 3)")
    if colors.shape != points.shape or colors.dtype != np.uint8:
        raise ValueError("colors must be (N, 3) uint8 and match the points")
    with np.errstate(over="ignore", invalid="ignore"):
        points = points.astype(np.float32, copy=False)
    if not np.isfinite(points).all():
        raise ValueError("points must be finite float32 coordinates")
    floats = ["x", "y", "z"]
    if zero_normals:
        floats.extend(("nx", "ny", "nz"))
    rgb = ("red", "green", "blue")
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(points)}",
        *(f"property float {name}" for name in floats),
        *(f"property uchar {name}" for name in rgb),
        "end_header",
    ]
    fields = [(name, "<f4") for name in floats]
    fields.extend((name, "u1") for name in rgb)
    vertex = np.zeros(len(points), dtype=fields)
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["red"], vertex["green"], vertex["blue"] = colors.T
    with open(path, "wb") as handle:
        handle.write(("\n".join(header) + "\n").encode())
        handle.write(vertex.tobytes())


def point_cloud(
    points: np.ndarray,
    images: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite points and uint8 RGB colors of exportable pixels.

    Points are (V, H, W, 3) and images are normalized RGB (V, 3, H, W). If no
    pixel has finite geometry and color, return two empty (0, 3) arrays.
    """
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points must be (V, H, W, 3)")
    views, height, width, _ = points.shape
    if images.shape != (views, 3, height, width):
        raise ValueError("images must be (V, 3, H, W) and match the points")
    with np.errstate(over="ignore", invalid="ignore"):
        xyz = points.reshape(-1, 3).astype(np.float32, copy=False)
    rgb = images.transpose(0, 2, 3, 1).reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
    if not valid.any():
        return xyz[:0], np.empty((0, 3), dtype=np.uint8)
    return xyz[valid], (np.clip(rgb[valid], 0, 1) * 255).round().astype(
        np.uint8
    )


def export_cloud(
    arrays: dict, images: np.ndarray, tsdf_points: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the arrays already copied to the CPU for NPZ export."""
    if tsdf_points is None:
        return point_cloud(arrays["points"], images)

    from .tsdf import tsdf_point_cloud

    return tsdf_point_cloud(
        images=images,
        depth=arrays["depth"],
        intrinsics=arrays["intrinsics"],
        camera_to_world=arrays["camera_to_world"],
        max_points=tsdf_points,
    )

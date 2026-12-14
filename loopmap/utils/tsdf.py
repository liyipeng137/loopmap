# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse LoopMap RGB-D predictions into a colored TSDF initialization PLY."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError as error:
    raise RuntimeError(
        "TSDF initialization requires Open3D 0.19.0. "
        "Install it with: python -m pip install open3d==0.19.0"
    ) from error
if o3d.__version__ != "0.19.0":
    raise RuntimeError(f"TSDF requires Open3D 0.19.0, found {o3d.__version__}.")


def write_tsdf_ply(
    path: str | Path,
    *,
    images: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    max_points: int,
) -> int:
    """Write exactly ``max_points`` colored points from the largest surfaces.

    Images are RGB in [0, 1], shaped (V, 3, H, W). Camera-Z depth (V, H, W)
    and intrinsics (V, 3, 3) use the same grid with integer pixel centers.
    Poses (V, 4, 4) map from camera coordinates to the output world frame.
    """
    if depth.ndim != 3 or not all(depth.shape):
        raise ValueError("depth must be a nonempty (V, H, W) array")
    views, height, width = depth.shape
    if images.shape != (views, 3, height, width):
        raise ValueError("images must be (V, 3, H, W) and match depth")
    if intrinsics.shape != (views, 3, 3):
        raise ValueError("intrinsics must be (V, 3, 3) and match depth")
    if camera_to_world.shape != (views, 4, 4):
        raise ValueError("camera_to_world must be (V, 4, 4) and match depth")

    world_to_camera = np.linalg.inv(camera_to_world.astype(np.float64))
    return write_tsdf_frames(
        path,
        zip(images, depth, intrinsics, world_to_camera, strict=True),
        max_points=max_points,
    )


def write_tsdf_frames(
    path: str | Path,
    frames: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_points: int,
) -> int:
    """Fuse CHW RGB, Z, integer-center K and world-to-camera per view."""
    if max_points < 1:
        raise ValueError("TSDF needs a positive point count")

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.02,
        sdf_trunc=0.06,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    integrated = views = 0
    for image, z, k, extrinsic in frames:
        views += 1
        height, width = z.shape
        valid = np.isfinite(z) & (z > 0.05) & (z < 50.0)
        if not valid.any():
            continue
        rgb = np.ascontiguousarray(
            np.rint(np.clip(image.transpose(1, 2, 0), 0, 1) * 255),
            dtype=np.uint8,
        )
        z = np.ascontiguousarray(np.where(valid, z, 0), dtype=np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(z),
            depth_scale=1.0,
            depth_trunc=50.0,
            convert_rgb_to_intensity=False,
        )
        camera = o3d.camera.PinholeCameraIntrinsic(
            width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        )
        volume.integrate(rgbd, camera, extrinsic)
        integrated += 1

    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise RuntimeError("TSDF fusion produced no colored surface")
    labels, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    # keep the largest 5 components
    keep = np.argsort(-counts, kind="stable")[:5]
    mesh.remove_triangles_by_mask(~np.isin(np.asarray(labels), keep))
    mesh.remove_unreferenced_vertices()
    vertex_count = len(mesh.vertices)
    print(
        f"TSDF fused {integrated}/{views} views and kept "
        f"{len(keep)}/{len(counts)} components with triangle counts "
        f"{counts[keep].tolist()} and {vertex_count:,} vertices"
    )

    if vertex_count >= max_points:
        indices = np.random.default_rng(0).choice(
            vertex_count, max_points, replace=False
        )
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertices)[indices]
        )
        cloud.colors = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertex_colors)[indices]
        )
    else:
        # Fill the requested initial point budget on the retained surfaces.
        o3d.utility.random.seed(0)
        cloud = mesh.sample_points_uniformly(number_of_points=max_points)
        # Interpolated colors can overshoot 1 by floating-point roundoff.
        colors = np.asarray(cloud.colors)
        np.clip(colors, 0, 1, out=colors)
    count = len(cloud.points)
    if count != max_points:
        raise RuntimeError(
            f"TSDF sampled {count} points, expected {max_points}"
        )
    cloud.normals = o3d.utility.Vector3dVector(np.zeros((count, 3)))
    if not o3d.io.write_point_cloud(
        str(path), cloud, format="ply", write_ascii=False
    ):
        raise RuntimeError(f"Failed to write TSDF initialization: {path}")
    return count

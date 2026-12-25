# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse LoopMap RGB and Z-depth into colored TSDF surface samples."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

try:
    import open3d as o3d
except ImportError as error:
    raise ImportError(
        "TSDF initialization requires Open3D. Install LoopMap with "
        "python -m pip install '.[tsdf]'."
    ) from error


def tsdf_point_cloud(
    *,
    images: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
    max_points: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, 3) float32 world XYZ and uint8 RGB for initialization.

    All views share the inference grid, with integer pixel centers. Images
    are (V, 3, H, W) RGB in [0, 1], depth is (V, H, W) camera Z, and poses
    are OpenCV camera-to-world. Distances use the reconstruction's scale.
    """
    if depth.ndim != 3 or not all(depth.shape):
        raise ValueError("depth must be a nonempty (V, H, W) array")
    views, height, width = depth.shape
    if images.shape != (views, 3, height, width):
        raise ValueError("images must be (V, 3, H, W) and match depth")
    if intrinsics.shape != (views, 3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("intrinsics must be finite (V, 3, 3) matrices")
    if (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("focal lengths must be positive")
    if (
        camera_to_world.shape != (views, 4, 4)
        or not np.isfinite(camera_to_world).all()
    ):
        raise ValueError("camera_to_world must be finite (V, 4, 4) matrices")
    world_to_camera = np.linalg.inv(camera_to_world.astype(np.float64))
    return tsdf_from_frames(
        zip(images, depth, intrinsics, world_to_camera, strict=True),
        max_points=max_points,
    )


def tsdf_from_frames(
    frames: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_points: int,
    keep_components: int = 5,
    voxel_size: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream CHW RGB, Z, integer-center K and world-to-camera into TSDF."""
    if max_points < 1:
        raise ValueError("TSDF needs a positive point count")
    if voxel_size is None:
        voxel_size = 0.02

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=3 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for image, z, k, extrinsic in frames:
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

    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise RuntimeError("TSDF fusion produced no colored surface")
    labels, counts, _ = mesh.cluster_connected_triangles()
    keep = np.argsort(-np.asarray(counts), kind="stable")[:keep_components]
    mesh.remove_triangles_by_mask(~np.isin(np.asarray(labels), keep))
    mesh.remove_unreferenced_vertices()

    if len(mesh.vertices) >= max_points:
        indices = np.random.default_rng(0).choice(
            len(mesh.vertices), max_points, replace=False
        )
        points = np.asarray(mesh.vertices)[indices]
        colors = np.asarray(mesh.vertex_colors)[indices]
    else:
        # Small meshes still provide a full initialization budget.
        o3d.utility.random.seed(0)
        cloud = mesh.sample_points_uniformly(number_of_points=max_points)
        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors)
    return points.astype(np.float32), np.rint(
        np.clip(colors, 0, 1) * 255
    ).astype(np.uint8)

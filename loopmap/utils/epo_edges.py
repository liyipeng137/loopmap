# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Select EPO edge samples to complement a fixed TSDF point cloud."""

from pathlib import Path
from typing import NamedTuple

import numpy as np


class EdgeFilter(NamedTuple):
    min_views: int
    min_hits: int
    min_directions: int
    depth_ratio: float
    edge_ratio: float
    rgb_depth_ratio: float
    tsdf_spacing: float
    voxel: float


# Distances use the same scene units as the 0.02 TSDF voxel.
EDGE_FILTERS = {
    "strict": EdgeFilter(10, 6, 3, 0.80, 0.35, 0.50, 0.005, 0.015),
    "balanced": EdgeFilter(5, 3, 2, 0.80, 0.20, 0.50, 0.005, 0.015),
    "loose": EdgeFilter(3, 2, 2, 0.70, 0.10, 0.35, 0.005, 0.015),
    "dense": EdgeFilter(3, 2, 2, 0.70, 0.10, 0.35, 0.0025, 0.0075),
}
EDGE_PRESETS = (*EDGE_FILTERS, "depth", "none")
DEFAULT_EDGE_FILTER = "depth"


def _add_directions(points, ids, center, counts, rays):
    """Count distinct support directions at least five degrees apart."""
    ids = ids[counts[ids] < len(rays) + 1]
    direction = center - points[ids]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    keep = np.ones(len(ids), dtype=bool)
    for previous in rays:
        cosine = np.sum(direction * previous[ids], axis=1)
        keep &= np.abs(cosine) <= np.cos(np.deg2rad(5))
    accepted = ids[keep]
    for i, previous in enumerate(rays):
        mask = counts[accepted] == i
        previous[accepted[mask]] = direction[keep][mask]
    counts[accepted] += 1


def _support(points, model, images, depths, min_directions):
    """Vote on rectified depth, EPO edges and full-resolution RGB edges."""
    import cv2

    counts = {
        key: np.zeros(len(points), dtype=np.int32)
        for key in (
            "visible",
            "depth",
            "edge",
            "tight",
            "rgb",
            "rgb_z",
            "directions",
            "rgb_dirs",
        )
    }
    if min_directions:
        shape = (min_directions - 1, *points.shape)
        edge_rays = np.zeros(shape, dtype=np.float32)
        rgb_rays = np.zeros_like(edge_rays)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for view in sorted(model.images.values(), key=lambda im: im.name):
        entry = depths[Path(view.name).with_suffix("").as_posix()]
        z = entry["depth"].numpy()
        if min_directions:
            edges = entry["edges"].numpy()
        h, w = z.shape
        cam = view.camera
        k = cam.calibration_matrix()
        k[0] *= w / cam.width
        k[1] *= h / cam.height
        pose = view.cam_from_world().matrix().astype(np.float32)
        x, y, distance = (points @ pose[:, :3].T + pose[:, 3]).T
        ids = np.flatnonzero((distance > 0.05) & (distance < 50))
        u = (k[0, 0] * x[ids] + k[0, 2] * distance[ids]) / distance[ids]
        v = (k[1, 1] * y[ids] + k[1, 2] * distance[ids]) / distance[ids]
        inside = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
        ids, u, v = ids[inside], u[inside], v[inside]
        if not len(ids):
            continue
        # COLMAP pixel centers are half-integers. Only count agreement with
        # an actual sample, never an interpolation across an occlusion.
        ix, iy = u.astype(int), v.astype(int)
        zp = distance[ids]
        lo = np.full_like(zp, np.inf)
        hi = np.zeros_like(zp)
        dz = lo.copy()
        if min_directions:
            edge_dz = lo.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                d = z[iy + dy, ix + dx]
                lo = np.minimum(lo, d)
                hi = np.maximum(hi, d)
                diff = np.abs(zp - d)
                dz = np.minimum(dz, diff)
                if min_directions:
                    hit = edges[iy + dy, ix + dx]
                    edge_dz = np.minimum(edge_dz, np.where(hit, diff, np.inf))
        visible = (lo > 0.05) & (hi < 50) & (zp <= hi + 0.02)
        matches = visible & (dz <= 0.02)
        counts["visible"][ids[visible]] += 1
        counts["depth"][ids[matches]] += 1
        if not min_directions:
            continue
        hits = visible & (edge_dz <= 0.02)
        counts["edge"][ids[hits]] += 1
        counts["tight"][ids[visible & (edge_dz <= 0.01)]] += 1
        center = view.projection_center().astype(np.float32)
        _add_directions(
            points, ids[hits], center, counts["directions"], edge_rays
        )

        gray = cv2.imread(str(images / view.name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read rectified RGB: {view.name}")
        lines = cv2.Canny(
            cv2.GaussianBlur(gray, (5, 5), 1.0), 30, 70, L2gradient=True
        )
        near = cv2.dilate(lines, kernel) > 0
        rgb = near[
            (v * cam.height / h).astype(int), (u * cam.width / w).astype(int)
        ]
        rgb_ids = ids[visible & rgb]
        counts["rgb"][rgb_ids] += 1
        counts["rgb_z"][ids[matches & rgb]] += 1
        _add_directions(points, rgb_ids, center, counts["rgb_dirs"], rgb_rays)
    return counts


def select_edges(points, surface, counts, rule):
    """Keep supported points and a separate layer for thin structures."""
    from scipy.spatial import cKDTree

    n = np.maximum(counts["visible"], 1)
    support = (
        (n >= rule.min_views)
        & (counts["edge"] >= rule.min_hits)
        & (counts["directions"] >= rule.min_directions)
        & (counts["rgb_dirs"] >= rule.min_directions)
    )
    core = (
        support
        & (counts["depth"] / n >= rule.depth_ratio)
        & (counts["edge"] / n >= rule.edge_ratio)
        & (counts["rgb_z"] / n >= rule.rgb_depth_ratio)
    )
    distance = cKDTree(surface).query(points)[0]
    thin = (
        support
        & ~core
        & (distance > 0.02)
        & (counts["rgb"] / n >= 0.80)
        & (counts["rgb_z"] / n >= 0.20)
    )
    score = (counts["rgb"] + counts["edge"] + counts["tight"]) / (3 * n + 8)

    def representatives(mask):
        ids = np.flatnonzero(mask & (distance >= rule.tsdf_spacing))
        ids = ids[np.argsort(-score[ids], kind="stable")]
        cells = np.floor(points[ids] / rule.voxel)
        return ids[np.unique(cells, axis=0, return_index=True)[1]]

    main = representatives(core)
    extra = representatives(thin)
    if len(main) and len(extra):
        sep = cKDTree(points[main]).query(points[extra])[0]
        extra = extra[sep >= rule.voxel]
    return np.concatenate((main, extra))


def filter_edges(points, surface, model, images, depths, preset):
    """Return indices into the original edge XYZ/RGB arrays."""
    if preset == "none":
        return np.arange(len(points))
    if preset == "depth":
        counts = _support(points, model, images, depths, min_directions=0)
        hits = counts["depth"]
        return np.flatnonzero((hits >= 2) & (hits >= 0.8 * counts["visible"]))
    rule = EDGE_FILTERS[preset]
    counts = _support(points, model, images, depths, rule.min_directions)
    return select_edges(points, surface, counts, rule)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Optional EPO-LM post-refinement for a high-resolution LoopMap scene."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from loopmap.utils.epo_edges import (
    DEFAULT_EDGE_FILTER,
    EDGE_PRESETS,
    filter_edges,
)
from loopmap.utils.export import write_ply

try:
    from epo import EPOLM
    from epo.helpers.training_scene import (
        export_training_scene,
        grid_intrinsics,
    )
except ImportError as error:
    raise RuntimeError(
        "EPO refinement requires the training export in the EPO fork. "
        "Install its codex/loopmap-epo-intrinsics checkout with "
        f"'python -m pip install -e /path/to/epo' ({error})"
    ) from error


def _load_depths(scene):
    return torch.load(
        scene / "sparse/0/depths.pth",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )


def _tsdf_frames(model, scene, depths=None):
    """Read rectified RGB at the refit depth resolution, using final poses."""
    if depths is None:
        depths = _load_depths(scene)
    for image in sorted(model.images.values(), key=lambda im: im.name):
        stem = Path(image.name).with_suffix("").as_posix()
        z = depths[stem]["depth"].numpy()
        size = z.shape[::-1]
        with Image.open(scene / "images" / image.name) as source:
            rgb = source.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            color = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        yield color, z, grid_intrinsics(image.camera, size), pose


def _initialize(
    model,
    scene,
    init,
    *,
    max_points,
    tsdf_max_points,
    tsdf_voxel_size,
    edge_filter,
):
    """Change only the initial cloud of an exported training scene."""
    sparse = scene / "sparse/0"
    ply = sparse / "points3D.ply"
    # EPO budgets per view, including when the global cap is below N.
    if model.num_points3D() > max_points:
        for point_id in list(model.points3D)[max_points:]:
            model.delete_point3D(point_id)
        if init == "epo":
            model.write_binary(str(sparse))
            model.export_PLY(str(ply))
    if init == "epo":
        return

    from loopmap.utils.tsdf import tsdf_from_frames

    depths = _load_depths(scene)
    points, colors = tsdf_from_frames(
        _tsdf_frames(model, scene, depths),
        max_points=tsdf_max_points,
        keep_components=1,
        voxel_size=tsdf_voxel_size,
    )
    if init == "merge" and model.num_points3D():
        candidates = list(model.points3D.values())
        xyz = np.asarray([p.xyz for p in candidates], dtype=np.float32)
        rgb = np.asarray([p.color for p in candidates], dtype=np.uint8)
        selected = filter_edges(
            xyz, points, model, scene / "images", depths, edge_filter
        )
        print(
            f"{len(points)} TSDF points + {len(selected)}/{len(xyz)} "
            f"EPO edges ({edge_filter})"
        )
        points = np.concatenate((points, xyz[selected]))
        colors = np.concatenate((colors, rgb[selected]))
    write_ply(ply, points, colors, zero_normals=True)
    model.import_PLY(str(ply))
    model.write_binary(str(sparse))


def refine_scene(
    initial: Path,
    scene: Path,
    *,
    images: Path,
    device: str,
    offload: bool = False,
    camera_model: str = "RADIAL",
    fov_mode: str = "shared",
    fine_size: int = 1024,
    depth_refit: str = "field",
    max_points: int = 100_000,
    init: str = "merge",
    edge_filter: str = DEFAULT_EDGE_FILTER,
    tsdf_max_points: int = 200_000,
    tsdf_voxel_size: float | None = None,
) -> None:
    """Export a single EPO-LM solve as a pinhole RGB-D training scene."""
    if init not in ("tsdf", "epo", "merge"):
        raise ValueError(f"Unknown EPO initialization: {init}")
    if init == "merge" and edge_filter not in EDGE_PRESETS:
        raise ValueError(f"Unknown EPO edge filter: {edge_filter}")
    print(f"EPO-LM: {camera_model}, {fov_mode} focal length, {fine_size} px")
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    solver = EPOLM(
        reconstruction_path=str(initial),
        images_path=str(images),
        depths_path=str(initial / "depths.pth"),
        device=device,
        camera_model=camera_model,
        fov_mode=fov_mode,
    )
    solver(fine_size=fine_size, offload=offload)
    with TemporaryDirectory(dir=scene.parent) as work:
        raw = Path(work) / "refined"
        solver.to_colmap(
            str(raw),
            save_points=init != "tsdf" and max_points > 0,
            max_points_per_image=max(1, max_points // len(solver.images)),
            save_depth=True,
            depth_refit=depth_refit,
        )
        del solver
        model = export_training_scene(raw, images, scene)

    _initialize(
        model,
        scene,
        init,
        max_points=max_points,
        tsdf_max_points=tsdf_max_points,
        tsdf_voxel_size=tsdf_voxel_size,
        edge_filter=edge_filter,
    )
    print(f"{model.num_reg_images()} views, {model.num_points3D()} points")

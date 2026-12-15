# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline EPO-LM refinement of a high-resolution LoopMap scene."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from epo import EPOLM
    from epo.helpers.training_scene import (
        grid_intrinsics,
        rectify_training_views,
    )
except ImportError as error:
    raise RuntimeError(
        "EPO-LM requires the pinned EPO submodule. From the LoopMap checkout, "
        "run git submodule update --init -- third_party/epo and then "
        f"python -m pip install -e ./third_party/epo ({error})"
    ) from error


def _tsdf_frames(model, images: Path, depths, cached_rgb):
    """Pair the exported (recentered) poses with RGB and refit Z by name."""
    for image in sorted(model.images.values(), key=lambda im: im.name):
        stem = Path(image.name).with_suffix("").as_posix()
        z = depths[stem]["depth"].numpy()
        height, width = z.shape
        k = grid_intrinsics(image.camera, (width, height))
        if cached_rgb is None:
            # Stream the rectified JPEGs instead of keeping a second RGB batch.
            with Image.open(images / image.name) as source:
                frame = source.resize((width, height), Image.Resampling.BICUBIC)
                color = (
                    np.asarray(frame, dtype=np.float32).transpose(2, 0, 1) / 255
                )
        else:
            color = cached_rgb[image.name]
        extrinsic = np.eye(4)
        extrinsic[:3] = image.cam_from_world().matrix()
        yield color, z, k, extrinsic


def refine_scene(
    initial: Path,
    scene: Path,
    *,
    images: Path,
    device: str,
    fine_size: int,
    anneal: int,
    depth_refit: str,
    max_points: int,
    tsdf_max_points: int | None,
    camera_model: str = "RADIAL",
    fov_mode: str = "per_frame",
    offload: bool = False,
) -> None:
    """Refine an unmodified LoopMap model into a separate sparse/0 folder."""
    sparse = scene / "sparse/0"
    print(f"EPO-LM: {camera_model}, FOV {fov_mode}, fine size {fine_size} px")
    solver = EPOLM(
        reconstruction_path=str(initial),
        images_path=str(images),
        depths_path=str(initial / "depths.pth"),
        device=device,
        camera_model=camera_model,
        fov_mode=fov_mode,
    )
    solver(fine_size=fine_size, anneal=anneal, offload=offload)
    model = solver.to_colmap(
        str(sparse),
        save_points=tsdf_max_points is None,
        max_points_per_image=max(1, max_points // len(solver.images)),
        save_depth=True,
        depth_refit=depth_refit,
    )
    radial = camera_model == "RADIAL"
    cached_rgb = None
    if tsdf_max_points is not None and not radial:
        cached_rgb = {
            name: data["image"].cpu().numpy()
            for name, data in solver.images.items()
        }
    del solver
    # Only the export has the dense refit. Release the solver before loading it.
    if radial or tsdf_max_points is not None:
        depth_path = sparse / "depths.pth"
        depths = torch.load(
            depth_path, map_location="cpu", weights_only=True, mmap=not radial
        )
    if radial:
        rectify_training_views(model, images, scene / "images", depths)
        torch.save(depths, depth_path)
        camera = next(iter(model.cameras.values()))
        height, width = next(iter(depths.values()))["depth"].shape
        print(
            "Exported cropped PINHOLE images at "
            f"{camera.width}x{camera.height} and depth at {width}x{height}"
        )

    ply = sparse / "points3D.ply"
    if tsdf_max_points is None:
        # EPO's budget is per image. Honor even a cap below the view count.
        capped = model.num_points3D() > max_points
        if capped:
            for point_id in list(model.points3D.keys())[max_points:]:
                model.delete_point3D(point_id)
        if radial or capped:
            model.write_binary(str(sparse))
        model.export_PLY(str(ply))
        print(f"{model.num_points3D():,} EPO edge points")
        return

    from loopmap.utils.tsdf import write_tsdf_frames

    count = write_tsdf_frames(
        ply,
        _tsdf_frames(model, scene / "images", depths, cached_rgb),
        max_points=tsdf_max_points,
    )
    model.import_PLY(str(ply))
    model.write_binary(str(sparse))
    print(f"{count:,} refined TSDF points")

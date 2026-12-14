# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline EPO-LM refinement of a high-resolution LoopMap scene."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from loopmap.utils.image import map_images, save_jpeg

try:
    import pycolmap
    from epo import EPOLM
except ImportError as error:
    raise RuntimeError(
        "EPO-LM requires the EPO submodule. From the LoopMap checkout, "
        "run git submodule update --init -- third_party/epo and then "
        f"python -m pip install -e ./third_party/epo ({error})"
    ) from error


class _SharedCameraEPOLM(EPOLM):
    def _camera_groups(self, per_image):
        # EPO otherwise splits a flat folder by EXIF or predicted focal length.
        return dict.fromkeys(per_image, "shared")


def _grid_intrinsics(camera, size_hw):
    """Scale in COLMAP coordinates, then shift to integer pixel centers."""
    height, width = size_hw
    k = camera.calibration_matrix().copy()
    k[0] *= width / camera.width
    k[1] *= height / camera.height
    k[:2, 2] -= 0.5
    return k


def _undistort(model, images: Path, output: Path, depths):
    """Rectify RGB and fine-grid Z to COLMAP's shared pinhole field of view."""
    camera = next(iter(model.cameras.values()))
    options = pycolmap.UndistortCameraOptions()
    pinhole = pycolmap.undistort_camera(options, camera)
    k1, k2 = camera.params[3:5]

    def remap_grid(source_hw):
        # Apply the same crop at each resolution, rounding each axis once.
        height = max(1, round(source_hw[0] * pinhole.height / camera.height))
        width = max(1, round(source_hw[1] * pinhole.width / camera.width))
        return cv2.initUndistortRectifyMap(
            _grid_intrinsics(camera, source_hw),
            np.array([k1, k2, 0.0, 0.0]),
            None,
            _grid_intrinsics(pinhole, (height, width)),
            (width, height),
            cv2.CV_32FC1,
        )

    full_hw = (camera.height, camera.width)
    fine_hw = tuple(next(iter(depths.values()))["depth"].shape)
    full = remap_grid(full_hw)
    fine = full if fine_hw == full_hw else remap_grid(fine_hw)
    output.mkdir()

    def rectify(name: str) -> None:
        with Image.open(images / name) as source:
            color = cv2.remap(np.asarray(source), *full, cv2.INTER_LINEAR)
            image = Image.fromarray(color)
            image.info["icc_profile"] = source.info.get("icc_profile")
            save_jpeg(image, output / name)
        # The optical axis stays fixed. Resample Z without mixing surfaces.
        entry = depths[Path(name).stem]
        z = cv2.remap(entry["depth"].numpy(), *fine, cv2.INTER_NEAREST)
        entry["depth"] = torch.from_numpy(z)
        if "edges" in entry:
            edges = entry["edges"].numpy().astype(np.uint8)
            mask = cv2.remap(edges, *fine, cv2.INTER_NEAREST)
            entry["edges"] = torch.from_numpy(mask.astype(bool))

    map_images(rectify, [image.name for image in model.images.values()])
    # Preserve the registered camera ID, rig, poses and world points.
    camera.model = pinhole.model
    camera.width = pinhole.width
    camera.height = pinhole.height
    camera.params = pinhole.params


def _tsdf_frames(model, images: Path, depths, cached_rgb):
    """Pair the exported (recentered) poses with RGB and refit Z by name."""
    camera = next(iter(model.cameras.values()))
    height, width = next(iter(depths.values()))["depth"].shape
    k = _grid_intrinsics(camera, (height, width))
    for image in sorted(model.images.values(), key=lambda im: im.name):
        if cached_rgb is None:
            # Stream the rectified JPEGs instead of keeping a second RGB batch.
            with Image.open(images / image.name) as source:
                frame = source.resize((width, height), Image.Resampling.BICUBIC)
                color = (
                    np.asarray(frame, dtype=np.float32).transpose(2, 0, 1) / 255
                )
        else:
            color = cached_rgb[image.name]
        z = depths[Path(image.name).stem]["depth"].numpy()
        extrinsic = np.eye(4)
        extrinsic[:3] = image.cam_from_world().matrix()
        yield color, z, k, extrinsic


def refine_scene(
    initial: Path,
    scene: Path,
    *,
    images: Path,
    device: str,
    camera_model: str,
    fine_size: int,
    anneal: int,
    depth_refit: str,
    max_points: int,
    tsdf_max_points: int | None,
) -> None:
    """Refine an unmodified LoopMap model into a separate sparse/0 folder."""
    sparse = scene / "sparse/0"
    print(f"EPO-LM: shared {camera_model}, fine long side {fine_size} px")
    solver = _SharedCameraEPOLM(
        reconstruction_path=str(initial),
        images_path=str(images),
        depths_path=str(initial / "depths.pth"),
        device=device,
        camera_model=camera_model,
        single_camera_per_folder=True,
    )
    solver(fine_size=fine_size, anneal=anneal)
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
        _undistort(model, images, scene / "images", depths)
        torch.save(depths, depth_path)
        camera = next(iter(model.cameras.values()))
        height, width = next(iter(depths.values()))["depth"].shape
        print(
            "Exported undistorted PINHOLE images at "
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

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export a high-resolution COLMAP scene, optionally refined with EPO-LM."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch

from loopmap.cli._arguments import (
    empty_output_directory,
    image_paths,
    nonnegative_finite,
    positive_int,
    resolve_tsdf_points,
    validate_device,
    validate_num_gpus,
)
from loopmap.cli.infer import add_inference_arguments, run_inference
from loopmap.inference import load_image_sequence
from loopmap.models._device import device_synchronize
from loopmap.utils.colmap import write_colmap_zip
from loopmap.utils.epo_edges import DEFAULT_EDGE_FILTER, EDGE_PRESETS
from loopmap.utils.image import HEIF_SUFFIXES


def _log_total(stage: str, started: float, device: str) -> None:
    """Include outstanding accelerator work in the stage that launched it."""
    if device != "mlx":
        device_synchronize(torch.device(device))
    elapsed = perf_counter() - started
    print(f"[{stage}] Total: {elapsed:.2f}s", flush=True)


def _infer(args, root: Path, tsdf_points: int | None) -> None:
    """Materialize the oriented views and release LoopMap before refinement."""
    paths = image_paths(args.images.expanduser(), extra_suffixes=HEIF_SUFFIXES)
    if len({path.stem.casefold() for path in paths}) != len(paths):
        raise ValueError("image stems must be unique for COLMAP and depth maps")
    with TemporaryDirectory(dir=root.parent) as temporary:
        staging = Path(temporary)
        # EPO reads JPEG and PNG. Convert HEIF while its pixels are in memory.
        pngs = [
            None
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            else staging / p.with_suffix(".png").name
            for p in paths
        ]
        sequence = load_image_sequence(
            paths,
            long_side=args.long_side,
            resize_policy=args.resize_policy,
            source_pngs=pngs,
        )
        if (
            args.epo_refine
            and len({t.source_hw for t in sequence.transforms}) > 1
        ):
            raise ValueError("EPO requires one common oriented image size")
        images = sequence.images
        print(f"{len(paths)} views at {images.shape[-1]}x{images.shape[-2]}")
        result = run_inference(args, images)
        archive = staging / "scene.zip"
        # EPO builds its own points after optimizing the cameras and depth.
        cap = 0 if args.epo_refine else tsdf_points or args.max_points
        write_colmap_zip(
            archive,
            images=images.numpy(),
            source_images=[
                png or path for png, path in zip(pngs, paths, strict=True)
            ],
            preserve_source_names=True,
            camera_to_world=result.camera_to_world.cpu().numpy(),
            intrinsics=result.intrinsics.cpu().numpy(),
            points=result.points.cpu().numpy()
            if cap and not tsdf_points
            else None,
            tsdf_depth=result.depth.cpu().numpy()
            if tsdf_points and not args.epo_refine
            else None,
            max_points=cap,
        )
        with ZipFile(archive) as bundle:
            bundle.extractall(root)
    if args.epo_refine or args.keep_initial:
        initial = root / "initial"
        if args.epo_refine:
            (root / "sparse/0").rename(initial)
        else:
            shutil.copytree(root / "sparse/0", initial)
        # File extensions can change the sort order after HEIF conversion.
        depths = {
            path.stem: {"depth": z}
            for path, z in zip(paths, result.depth.cpu(), strict=True)
        }
        torch.save(depths, initial / "depths.pth")
    print(f"{result.refinement_steps} refinement passes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path)
    source.add_argument(
        "--from-loopmap",
        type=Path,
        help="refine an existing scene or initial/ saved with --keep-initial",
    )
    parser.add_argument(
        "--keep-initial",
        action="store_true",
        help="save LoopMap cameras and depth for reuse in initial/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new or empty scene directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="local weights (default: facebook/loopmap)",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=100_000,
        help="pixel or EPO edge point cap",
    )
    add_inference_arguments(parser)
    parser.add_argument(
        "--offload",
        action="store_const",
        dest="memory_efficient",
        const="offload",
        help="offload LoopMap and, when enabled, EPO annealing buffers to CPU",
    )
    epo = parser.add_argument_group("EPO-LM refinement")
    epo.add_argument(
        "--epo-refine",
        action="store_true",
        help="refine once and export pinhole RGB, depth and COLMAP",
    )
    epo.add_argument(
        "--epo-init",
        choices=("tsdf", "epo", "merge"),
        help="enable EPO and seed from TSDF, EPO edges, or both (default)",
    )
    epo.add_argument(
        "--epo-edge-filter",
        choices=EDGE_PRESETS,
        help=f"edge selection in merge mode (default: {DEFAULT_EDGE_FILTER})",
    )
    epo.add_argument(
        "--epo-fov-mode",
        choices=("shared", "per_frame"),
        help="share focal length (default) or fit one per image",
    )
    epo.add_argument(
        "--epo-camera-model",
        choices=("RADIAL", "SIMPLE_PINHOLE"),
        help="fit RADIAL and undistort (default) or skip distortion",
    )
    epo.add_argument(
        "--epo-fine-size",
        type=positive_int,
        help="EPO fine long side in pixels (default: 1024)",
    )
    epo.add_argument(
        "--tsdf-voxel-size",
        type=nonnegative_finite,
        help="TSDF voxel length after EPO in scene units (default: 0.02)",
    )
    epo.add_argument(
        "--epo-depth-refit",
        choices=("field", "lstsq"),
        help="dense depth correction (default: field)",
    )
    args = parser.parse_args()
    if args.steps is not None and args.camera_early_stop:
        parser.error("--camera-early-stop cannot be combined with --steps")
    if args.max_points < 0:
        parser.error("--max-points must be nonnegative")
    if args.from_loopmap:
        if (
            args.checkpoint
            or args.steps
            or args.max_steps
            or args.camera_early_stop
        ):
            parser.error("--from-loopmap cannot use checkpoint or step options")
        args.epo_refine = True
    if args.epo_init:
        args.epo_refine = True
    if args.epo_refine:
        # Preserve the original explicit --epo-refine --tsdf-init request.
        if args.tsdf_init and args.epo_init == "epo":
            parser.error("--epo-init epo cannot be combined with --tsdf-init")
        args.epo_init = args.epo_init or ("tsdf" if args.tsdf_init else "merge")
        args.tsdf_init = args.epo_init != "epo"
    if args.epo_edge_filter and args.epo_init != "merge":
        parser.error("--epo-edge-filter requires EPO merge mode")
    if args.tsdf_voxel_size is not None:
        if args.tsdf_voxel_size == 0:
            parser.error("--tsdf-voxel-size must be positive")
        if args.epo_init not in ("tsdf", "merge"):
            parser.error("--tsdf-voxel-size requires EPO tsdf or merge mode")
    if not args.epo_refine and (
        args.epo_camera_model
        or args.epo_fov_mode
        or args.epo_fine_size
        or args.epo_depth_refit
    ):
        parser.error("EPO options require --epo-refine or --from-loopmap")

    output = args.output.expanduser()
    try:
        device = validate_device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        if output.is_symlink():
            raise ValueError(f"output must be a real directory: {output}")
        empty_output_directory(output)
        tsdf_points = resolve_tsdf_points(args)
        if args.epo_refine:
            from loopmap.utils.epo_refine import refine_scene

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary)
            scene = staging / "scene"
            if args.from_loopmap:
                initial = args.from_loopmap.expanduser()
                if (initial / "initial").is_dir():
                    initial = initial / "initial"
                if not (initial / "depths.pth").is_file():
                    raise ValueError(
                        "missing depths.pth, use --keep-initial with LoopMap"
                    )
                images = initial / "images"
                if not images.is_dir():
                    images = initial.parent / "images"
            else:
                root = staging / "raw" if args.epo_refine else scene
                started = perf_counter()
                _infer(args, root, tsdf_points)
                _log_total("LoopMap", started, device)
                initial, images = root / "initial", root / "images"
            if args.epo_refine:
                started = perf_counter()
                refine_scene(
                    initial,
                    scene,
                    images=images,
                    device=args.device,
                    offload=args.memory_efficient == "offload",
                    camera_model=args.epo_camera_model or "RADIAL",
                    fov_mode=args.epo_fov_mode or "shared",
                    fine_size=args.epo_fine_size or 1024,
                    depth_refit=args.epo_depth_refit or "field",
                    max_points=args.max_points,
                    init=args.epo_init,
                    edge_filter=args.epo_edge_filter or DEFAULT_EDGE_FILTER,
                    tsdf_max_points=tsdf_points,
                    tsdf_voxel_size=args.tsdf_voxel_size,
                )
                _log_total("EPO", started, device)
                if args.keep_initial:
                    saved = scene / "initial"
                    if args.from_loopmap:
                        shutil.copytree(
                            initial,
                            saved,
                            ignore=shutil.ignore_patterns("images"),
                        )
                        shutil.copytree(images, saved / "images")
                    else:
                        initial.rename(saved)
                        images.rename(saved / "images")
            empty_output_directory(output)
            scene.replace(output)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"Scene written to {output}")


if __name__ == "__main__":
    main()

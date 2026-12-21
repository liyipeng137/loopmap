# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Infer on low-resolution images and export a full-resolution COLMAP scene."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from loopmap.cli._arguments import (
    empty_output_directory,
    image_paths,
    patch_multiple,
    positive_int,
    validate_device,
)
from loopmap.inference import LoopMapper, load_image_sequence
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from loopmap.utils.colmap import write_colmap_zip

_HEIF_SUFFIXES = {".heic", ".heif"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--images",
        type=Path,
        help="image directory (HEIC supported)",
    )
    source.add_argument(
        "--from-loopmap",
        type=Path,
        help="refine a saved scene/initial or scene, skipping inference",
    )
    parser.add_argument(
        "--keep-initial",
        action="store_true",
        help="keep unrefined COLMAP cameras and depth in initial/ for reuse",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new or empty scene directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="local .safetensors weights (default: facebook/loopmap)",
    )
    parser.add_argument(
        "--long-side",
        type=patch_multiple,
        help="inference long side (default: 512)",
    )
    passes = parser.add_mutually_exclusive_group()
    passes.add_argument(
        "--steps", type=positive_int, help="fixed passes (default: adaptive)"
    )
    passes.add_argument(
        "--max-steps",
        type=positive_int,
        help="maximum passes with adaptive stopping",
    )
    parser.add_argument(
        "--camera-early-stop",
        action="store_true",
        help="also stop one pass after camera predictions stabilize",
    )
    parser.add_argument(
        "--max-points",
        type=positive_int,
        default=100_000,
        help="point cloud cap",
    )
    parser.add_argument(
        "--tsdf-init",
        action="store_true",
        help="export TSDF initialization to sparse/0/points3D.ply",
    )
    parser.add_argument(
        "--tsdf-max-points",
        type=positive_int,
        default=200_000,
        help="TSDF point cloud cap with --tsdf-init (default: 200000)",
    )
    epo = parser.add_argument_group("EPO-LM refinement")
    epo.add_argument(
        "--epo-refine",
        action="store_true",
        help="refine with EPO-LM using per-frame focal lengths and RADIAL "
        "by default (implied by --from-loopmap)",
    )
    epo.add_argument(
        "--epo-fine-size",
        type=positive_int,
        help="fine long side (default: 1024)",
    )
    epo.add_argument(
        "--epo-fov-mode",
        choices=("per_frame", "shared"),
        help="fit one focal length per frame (default) or one for the scene, "
        "with shared principal point and distortion",
    )
    epo.add_argument(
        "--epo-camera-model",
        choices=("RADIAL", "SIMPLE_PINHOLE"),
        help="fit RADIAL (default) and export uniformly cropped PINHOLE RGB "
        "and depth, or fit SIMPLE_PINHOLE and keep the original images",
    )
    epo.add_argument(
        "--epo-anneal", type=int, help="annealing stages (default: 2)"
    )
    epo.add_argument(
        "--epo-depth-refit",
        choices=("field", "lstsq", "none"),
        help="dense depth fit or edge-only 'none' (default: field)",
    )
    parser.add_argument(
        "--memory-efficient",
        action="store_true",
        help="chunk inference and keep cached tensors on the device",
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="chunk LoopMap CUDA inference and reduce EPO-LM GPU memory "
        "with CPU offload (also works with --from-loopmap)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    if args.camera_early_stop and args.steps is not None:
        parser.error("--camera-early-stop cannot be combined with --steps")
    refine = args.epo_refine or args.from_loopmap is not None
    if args.from_loopmap and (
        args.checkpoint
        or args.steps
        or args.max_steps
        or args.camera_early_stop
        or args.long_side
        or args.memory_efficient
    ):
        parser.error("--from-loopmap cannot be combined with inference options")
    if not refine and (
        args.epo_camera_model
        or args.epo_fov_mode
        or args.epo_depth_refit
        or args.epo_fine_size
        or args.epo_anneal is not None
    ):
        parser.error("EPO options require --epo-refine or --from-loopmap")
    if args.epo_anneal is not None and args.epo_anneal < 0:
        parser.error("--epo-anneal must be nonnegative")
    if args.tsdf_init and args.epo_depth_refit == "none":
        parser.error("--tsdf-init requires dense depth (field or lstsq)")

    output = args.output.expanduser()
    try:
        validate_device(args.device)
        if args.offload and args.memory_efficient:
            raise ValueError(
                "choose only one of --memory-efficient and --offload"
            )
        if args.offload and torch.device(args.device).type != "cuda":
            raise ValueError("--offload requires a CUDA device")
        if output.is_symlink():
            raise ValueError(f"output must be a real directory: {output}")
        empty_output_directory(output)
        if args.tsdf_init:
            # Check the optional Open3D dependency before inference.
            from loopmap.utils import tsdf  # noqa: F401
        if refine:
            from loopmap.utils.epo_refine import refine_scene

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary)
            scene = staging / "scene"
            initial = (scene if args.keep_initial else staging) / "initial"
            camera_model = args.epo_camera_model or "RADIAL"
            radial = refine and camera_model == "RADIAL"
            if args.from_loopmap:
                saved = args.from_loopmap.expanduser()
                if (saved / "initial").is_dir():
                    saved = saved / "initial"
                if not (saved / "depths.pth").is_file():
                    raise ValueError(
                        f"missing {saved / 'depths.pth'}, use --keep-initial "
                        "when running LoopMap"
                    )
                # A RADIAL export keeps the original views with its raw K.
                images = saved / "images"
                if not images.is_dir():
                    images = saved.parent / "images"
                if args.keep_initial:
                    shutil.copytree(
                        saved, initial, ignore=shutil.ignore_patterns("images")
                    )
                else:
                    initial = saved
                if not radial or args.keep_initial:
                    images = shutil.copytree(
                        images, (initial if radial else scene) / "images"
                    )
                print(f"Reusing LoopMap result from {saved}")
            else:
                _infer(args, scene, initial)
                images = scene / "images"
                if radial:
                    images = images.rename(initial / "images")
                if refine and torch.device(args.device).type == "cuda":
                    torch.cuda.empty_cache()
            if refine:
                refine_scene(
                    initial,
                    scene,
                    images=images,
                    device=args.device,
                    offload=args.offload,
                    camera_model=camera_model,
                    fov_mode=args.epo_fov_mode or "per_frame",
                    fine_size=args.epo_fine_size or 1024,
                    anneal=2 if args.epo_anneal is None else args.epo_anneal,
                    depth_refit=args.epo_depth_refit or "field",
                    max_points=args.max_points,
                    tsdf_max_points=args.tsdf_max_points
                    if args.tsdf_init
                    else None,
                )
            empty_output_directory(output)
            if output.exists():
                output.rmdir()
            scene.rename(output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Scene written to {output}")


def _infer(args: argparse.Namespace, scene: Path, initial: Path) -> None:
    """Export LoopMap inputs and release all inference tensors before EPO."""
    checkpoint = args.checkpoint
    if checkpoint is not None:
        checkpoint = checkpoint.expanduser()
        if not checkpoint.is_file():
            raise ValueError(f"checkpoint is not a regular file: {checkpoint}")

    paths = image_paths(args.images.expanduser(), extra_suffixes=_HEIF_SUFFIXES)
    source_jpegs = [
        scene.parent / f"source_{index:06d}.jpg"
        if path.suffix.lower() in _HEIF_SUFFIXES
        else None
        for index, path in enumerate(paths)
    ]
    if any(source_jpegs):
        try:
            from pillow_heif import register_heif_opener
        except ImportError as error:
            raise RuntimeError(
                "HEIC/HEIF requires pillow-heif. "
                'Run python -m pip install "pillow-heif>=1.8"'
            ) from error
        register_heif_opener(decode_threads=1)
    sequence = load_image_sequence(
        paths, long_side=args.long_side or 512, source_jpegs=source_jpegs
    )
    source_h, source_w = sequence.transforms[0].source_hw
    low_h, low_w = sequence.transforms[0].inference_hw
    if any(t.source_hw != (source_h, source_w) for t in sequence.transforms):
        raise ValueError("all images must have the same EXIF-oriented size")
    if source_h * low_w != source_w * low_h:
        raise ValueError(
            f"{source_w}x{source_h} images cannot map to the patch-aligned "
            f"{low_w}x{low_h} inference grid by an exact uniform resize"
        )
    if source_h < low_h or source_w < low_w:
        raise ValueError(
            "source images must be at least as large as the inference grid"
        )

    print(
        f"{len(paths)} images: {low_w}x{low_h} inference, "
        f"{source_w}x{source_h} source"
    )
    if checkpoint is None:
        mapper = LoopMapper.from_pretrained(device=args.device)
    else:
        mapper = LoopMapper.from_checkpoint(checkpoint, device=args.device)
    if args.offload or args.memory_efficient:
        mapper.model.memory_efficient_inference = MemoryEfficientInference(
            chunk_tokens=32768,
            host_offload_above_patches=0 if args.offload else None,
        )
    if args.steps is None:
        stopping = (
            {"camera_early_stop": True} if args.camera_early_stop else None
        )
        reconstruction = mapper.loop(
            sequence.images,
            max_steps=args.max_steps,
            adaptive_stopping=stopping,
        ).primary
    else:
        reconstruction = mapper.loop(
            sequence.images, max_steps=args.steps, adaptive_stopping=False
        ).primary
    if reconstruction is None:
        raise RuntimeError("LoopMap did not decode a reconstruction")

    camera_to_world = reconstruction.camera_to_world.cpu().numpy()
    intrinsics = reconstruction.intrinsics.cpu().numpy()
    inference_images = sequence.images.numpy()
    save_points = args.keep_initial if args.epo_refine else not args.tsdf_init
    points = reconstruction.points.cpu().numpy() if save_points else None
    archive = scene.parent / "scene.zip"
    write_colmap_zip(
        archive,
        camera_to_world=camera_to_world,
        intrinsics=intrinsics,
        points=points,
        images=inference_images,
        source_images=[
            jpeg or path for jpeg, path in zip(source_jpegs, paths, strict=True)
        ],
        max_points=args.max_points if save_points else 0,
    )
    with ZipFile(archive) as bundle:
        bundle.extractall(scene)
    sparse = scene / "sparse/0"
    if args.epo_refine or args.keep_initial:
        if args.epo_refine:
            sparse.rename(initial)
        else:
            shutil.copytree(sparse, initial)
        # LoopMap has no confidence head. EPO masks low-confidence depths.
        depths = {
            path.stem: {"depth": depth}
            for path, depth in zip(
                image_paths(scene / "images"),
                reconstruction.depth.cpu(),
                strict=True,
            )
        }
        torch.save(depths, initial / "depths.pth")
    if args.tsdf_init and not args.epo_refine:
        from loopmap.utils.tsdf import write_tsdf_ply

        count = write_tsdf_ply(
            sparse / "points3D.ply",
            images=inference_images,
            depth=reconstruction.depth.cpu().numpy(),
            intrinsics=intrinsics,
            camera_to_world=camera_to_world,
            max_points=args.tsdf_max_points,
        )
        print(f"{count:,} TSDF points")
    print(f"{reconstruction.refinement_steps} refinement passes")


if __name__ == "__main__":
    main()

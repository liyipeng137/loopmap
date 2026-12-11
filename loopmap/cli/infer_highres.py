# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Infer on low-resolution images and export a full-resolution COLMAP scene."""

import argparse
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
    parser.add_argument(
        "--images",
        required=True,
        type=Path,
        help="image directory (HEIC supported)",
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
        default=512,
        help="inference long side",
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
    parser.add_argument(
        "--memory-efficient",
        action="store_true",
        help="chunk inference and keep cached tensors on the device",
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="chunk CUDA inference and offload cached tensors to host memory",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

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
            from loopmap.utils.tsdf import write_tsdf_ply

        checkpoint = args.checkpoint
        if checkpoint is not None:
            checkpoint = checkpoint.expanduser()
            if not checkpoint.is_file():
                raise ValueError(
                    f"checkpoint is not a regular file: {checkpoint}"
                )

        paths = image_paths(
            args.images.expanduser(), extra_suffixes=_HEIF_SUFFIXES
        )
        if any(path.suffix.lower() in _HEIF_SUFFIXES for path in paths):
            try:
                from pillow_heif import register_heif_opener
            except ImportError as error:
                raise RuntimeError(
                    "HEIC/HEIF requires pillow-heif. "
                    "Run: python -m pip install pillow-heif"
                ) from error
            register_heif_opener()
        sequence = load_image_sequence(paths, long_side=args.long_side)
        source_h, source_w = sequence.transforms[0].source_hw
        low_h, low_w = sequence.transforms[0].inference_hw
        if any(
            t.source_hw != (source_h, source_w) for t in sequence.transforms
        ):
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
            f"{source_w}x{source_h} output"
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
            reconstruction = mapper.loop(
                sequence.images, max_steps=args.max_steps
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
        points = None if args.tsdf_init else reconstruction.points.cpu().numpy()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary)
            archive = staging / "scene.zip"
            write_colmap_zip(
                archive,
                camera_to_world=camera_to_world,
                intrinsics=intrinsics,
                points=points,
                images=inference_images,
                source_images=paths,
                max_points=0 if args.tsdf_init else args.max_points,
            )
            scene = staging / "scene"
            with ZipFile(archive) as bundle:
                bundle.extractall(scene)
            if args.tsdf_init:
                tsdf_count = write_tsdf_ply(
                    scene / "sparse/0/points3D.ply",
                    images=inference_images,
                    depth=reconstruction.depth.cpu().numpy(),
                    intrinsics=intrinsics,
                    camera_to_world=camera_to_world,
                    max_points=args.tsdf_max_points,
                )
            empty_output_directory(output)
            if output.exists():
                output.rmdir()
            scene.rename(output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"{reconstruction.refinement_steps} refinement passes -> {output}")
    if args.tsdf_init:
        print(
            f"{tsdf_count:,} TSDF points -> {output / 'sparse/0/points3D.ply'}"
        )


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Infer on resized images and export an original-resolution COLMAP scene."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from loopmap.cli._arguments import (
    empty_output_directory,
    image_paths,
    resolve_tsdf_points,
    validate_device,
    validate_num_gpus,
)
from loopmap.cli.infer import add_inference_arguments, run_inference
from loopmap.inference import load_image_sequence
from loopmap.utils.colmap import write_colmap_zip
from loopmap.utils.image import HEIF_SUFFIXES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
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
        "--max-points", type=int, default=100_000, help="pixel sample cap"
    )
    add_inference_arguments(parser)
    parser.add_argument(
        "--offload",
        action="store_const",
        dest="memory_efficient",
        const="offload",
        help="alias for --memory-efficient offload",
    )
    args = parser.parse_args()
    if args.steps is not None and args.camera_early_stop:
        parser.error("--camera-early-stop cannot be combined with --steps")
    if args.max_points < 0:
        parser.error("--max-points must be nonnegative")

    output = args.output.expanduser()
    try:
        validate_device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        if output.is_symlink():
            raise ValueError(f"output must be a real directory: {output}")
        empty_output_directory(output)
        tsdf_points = resolve_tsdf_points(args)
        paths = image_paths(
            args.images.expanduser(), extra_suffixes=HEIF_SUFFIXES
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary)
            # Encode non-JPEG sources while the original pixels are in memory.
            jpegs = [
                None
                if p.suffix.lower() in {".jpg", ".jpeg"}
                else staging / f"source_{i:06d}.jpg"
                for i, p in enumerate(paths)
            ]
            sequence = load_image_sequence(
                paths,
                long_side=args.long_side,
                resize_policy=args.resize_policy,
                source_jpegs=jpegs,
            )
            images = sequence.images
            print(
                f"{len(paths)} views at {images.shape[-1]}x{images.shape[-2]}"
            )
            result = run_inference(args, images)
            archive = staging / "scene.zip"
            write_colmap_zip(
                archive,
                images=images.numpy(),
                source_images=[
                    jpeg or path
                    for jpeg, path in zip(jpegs, paths, strict=True)
                ],
                camera_to_world=result.camera_to_world.cpu().numpy(),
                intrinsics=result.intrinsics.cpu().numpy(),
                points=result.points.cpu().numpy()
                if not tsdf_points and args.max_points
                else None,
                tsdf_depth=result.depth.cpu().numpy() if tsdf_points else None,
                max_points=tsdf_points or args.max_points,
            )
            scene = staging / "scene"
            with ZipFile(archive) as bundle:
                bundle.extractall(scene)
            empty_output_directory(output)
            scene.replace(output)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"{result.refinement_steps} refinement passes -> {output}")


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruct a folder of images or a video and save cameras, depth and points.

    loopmap-infer --checkpoint loopmap.safetensors \
        --images frames/ --output scene.npz [--steps 8] [--ply scene.ply]

Without ``--steps`` the refinement stops adaptively. Use ``--camera-early-stop``
for an additional camera stability check.
"""

import argparse
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from loopmap.cli._arguments import (
    RESIZE_POLICIES,
    add_reconstruction_arguments,
    add_schedule_arguments,
    image_paths,
    output_file,
    patch_multiple,
    positive_int,
    resolve_cli_memory_option,
    resolve_tsdf_points,
    validate_device,
    validate_num_gpus,
)
from loopmap.inference import LoopMapper, Reconstruction, load_images
from loopmap.models._device import default_device
from loopmap.sequence_parallel import ParallelLoopMapper
from loopmap.utils.export import export_cloud, write_ply


def video_frames(video: Path, every: int, directory: Path) -> list[Path]:
    import cv2

    if every < 1:
        raise ValueError("video sampling interval must be positive")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {video}")
        paths, index = [], 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                path = directory / f"{index:06d}.png"
                try:
                    written = cv2.imwrite(str(path), frame)
                except cv2.error as error:
                    raise OSError(
                        f"could not write video frame {path}"
                    ) from error
                if not written:
                    raise OSError(f"could not write video frame {path}")
                paths.append(path)
            index += 1
        if not paths:
            raise ValueError(f"video has no decodable frames: {video}")
        return paths
    finally:
        capture.release()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--images",
        required=True,
        type=Path,
        help="image directory or video file",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="output .npz"
    )
    parser.add_argument(
        "--video-every",
        type=positive_int,
        default=10,
        help="keep every n-th frame",
    )
    parser.add_argument(
        "--ply", type=Path, help="also write a colored point cloud"
    )
    add_inference_arguments(parser)
    return parser


def add_inference_arguments(parser: argparse.ArgumentParser) -> None:
    passes = parser.add_mutually_exclusive_group()
    passes.add_argument(
        "--steps", type=positive_int, help="fixed passes (default: adaptive)"
    )
    passes.add_argument(
        "--max-steps",
        type=positive_int,
        help="adaptive pass limit (default: 32)",
    )
    parser.add_argument(
        "--long-side",
        type=patch_multiple,
        default=512,
        help="input long side (positive multiple of 16)",
    )
    parser.add_argument(
        "--resize-policy",
        choices=RESIZE_POLICIES,
        default="strict",
        help="strict rejects mixed aspect ratios; stretch resizes to view 0",
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel GPUs on this host (default: 1)",
    )
    add_schedule_arguments(parser)
    add_reconstruction_arguments(parser)


def _output_paths(
    args: argparse.Namespace,
) -> tuple[Path, set[Path], int | None]:
    source = args.images
    output = args.output
    if not output.name or output.is_dir():
        raise ValueError(f"output is not a regular file: {output}")
    if not output.suffix:
        output = output.with_suffix(".npz")
    elif output.suffix.lower() != ".npz":
        raise ValueError("--output must end in .npz (or omit the extension)")
    if not source.is_dir() and not source.is_file():
        raise ValueError(f"image directory or video file not found: {source}")
    output_file(output)
    tsdf_points = resolve_tsdf_points(args)
    if tsdf_points and args.ply is None:
        args.ply = output.with_suffix(".ply")
    if args.ply:
        output_file(args.ply)
    destinations = [output, *([args.ply] if args.ply else [])]
    resolved = {path.resolve() for path in destinations}
    if len(resolved) != len(destinations):
        raise ValueError("--output and --ply must be different files")
    if resolved & {source.resolve(), args.checkpoint.resolve()}:
        raise ValueError("outputs must not overwrite the input or checkpoint")
    return output, resolved, tsdf_points


def run_inference(
    args: argparse.Namespace, images: torch.Tensor
) -> Reconstruction:
    """Run the same model and stopping schedule for both export formats."""
    options = {
        "accelerate": args.accelerate,
        "memory_efficient": resolve_cli_memory_option(args),
    }
    with ExitStack() as stack:
        if args.num_gpus > 1:
            mapper = ParallelLoopMapper
            options.update(
                num_gpus=args.num_gpus,
                device_type=torch.device(args.device).type,
            )
        else:
            mapper = LoopMapper
            options["device"] = args.device
        if args.checkpoint is None:
            model = mapper.from_pretrained(**options)
        else:
            model = mapper.from_checkpoint(args.checkpoint, **options)
        if args.num_gpus > 1:
            model = stack.enter_context(model)
        if args.steps is None:
            result = model.loop(
                images,
                max_steps=args.max_steps,
                adaptive_stopping={"camera_early_stop": args.camera_early_stop},
            )
        else:
            result = model.loop(
                images, max_steps=args.steps, adaptive_stopping=False
            )
        if result.primary is None:
            raise RuntimeError("LoopMap did not decode a reconstruction")
        return result.primary


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.steps is not None and args.camera_early_stop:
        parser.error("--camera-early-stop cannot be combined with --steps")

    source = args.images
    try:
        validate_device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        output, resolved, tsdf_points = _output_paths(args)
        with tempfile.TemporaryDirectory() as temporary:
            paths = (
                image_paths(source)
                if source.is_dir()
                else video_frames(source, args.video_every, Path(temporary))
            )
            if source.is_dir() and resolved & {p.resolve() for p in paths}:
                raise ValueError("outputs must not overwrite input images")
            images = load_images(
                paths,
                long_side=args.long_side,
                resize_policy=args.resize_policy,
            )
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))

    try:
        result = run_inference(args, images)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    arrays = result.to_numpy()
    image_array = images.numpy()
    try:
        if args.ply:
            points, colors = export_cloud(arrays, image_array, tsdf_points)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "scene.npz"
            np.savez_compressed(
                staging,
                images=image_array,
                frames=np.array([path.name for path in paths]),
                **arrays,
            )
            staging.replace(output)
        if args.ply:
            args.ply.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.ply.parent) as temporary:
                staging = Path(temporary) / "scene.ply"
                write_ply(
                    staging,
                    points,
                    colors,
                    zero_normals=tsdf_points is not None,
                )
                staging.replace(args.ply)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(
        f"{len(paths)} views, {result.refinement_steps} refinement passes "
        f"-> {output}"
    )
    if args.ply:
        print(f"{len(points)} points -> {args.ply}")


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert a saved LoopMap NPZ pass to a COLMAP reconstruction archive."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from loopmap.cli._arguments import image_paths, output_file
from loopmap.utils.colmap import write_colmap_zip
from loopmap.utils.image import HEIF_SUFFIXES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="LoopMap reconstruction .npz")
    parser.add_argument("output", type=Path, help="destination .zip archive")
    parser.add_argument(
        "--source-images",
        type=Path,
        help="export original-resolution JPEGs using the saved frame names",
    )
    parser.add_argument(
        "--tsdf-init",
        action="store_true",
        help="fuse depth into matching points3D.bin and points3D.ply",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        help="pixel sample cap (100000) or TSDF point count (200000)",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("output must end in .zip")
    if args.max_points is not None and args.max_points < 0:
        parser.error("--max-points must be nonnegative")
    if args.tsdf_init and args.max_points == 0:
        parser.error("--tsdf-init requires a positive point count")
    try:
        output_file(args.output)
        if args.input.resolve() == args.output.resolve():
            raise ValueError("input and output must be different files")
        data = np.load(args.input, allow_pickle=False)
        if not isinstance(data, NpzFile):
            raise ValueError("input must be a LoopMap .npz archive")
        with data:
            geometry = "depth" if args.tsdf_init else "points"
            required = ("camera_to_world", "intrinsics", geometry, "images")
            if args.source_images is not None:
                required += ("frames",)
            missing = [key for key in required if key not in data.files]
            if missing:
                raise ValueError(
                    f"NPZ is missing required arrays: {', '.join(missing)}"
                )
            sources = None
            if args.source_images is not None:
                paths = image_paths(
                    args.source_images, extra_suffixes=HEIF_SUFFIXES
                )
                by_name = {path.name: path for path in paths}
                sources = []
                for name in data["frames"]:
                    if name not in by_name:
                        raise ValueError(f"missing source image: {name}")
                    sources.append(by_name[name])
            write_colmap_zip(
                args.output,
                max_points=args.max_points,
                images=data["images"],
                source_images=sources,
                camera_to_world=data["camera_to_world"],
                intrinsics=data["intrinsics"],
                points=None if args.tsdf_init else data["points"],
                tsdf_depth=data["depth"] if args.tsdf_init else None,
            )
    except (
        BadZipFile,
        EOFError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        parser.error(str(error))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

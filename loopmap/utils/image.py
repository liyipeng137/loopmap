# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Image processing shared by inference and COLMAP export."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

HEIF_SUFFIXES = {".heic", ".heif"}


def register_heif_if_needed(paths) -> None:
    if not any(Path(path).suffix.lower() in HEIF_SUFFIXES for path in paths):
        return
    try:
        from pillow_heif import register_heif_opener
    except ImportError as error:
        raise ImportError(
            'HEIC/HEIF input requires python -m pip install "loopmap[heic]"'
        ) from error
    register_heif_opener(decode_threads=1)


def map_images(process, items):
    """Preserve view order and bound the number of full-resolution decodes."""
    workers = min(8, os.cpu_count() or 1, len(items))
    if workers <= 1:
        return list(map(process, items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(process, items))


def save_jpeg(image: Image.Image, destination) -> None:
    """Encode the oriented pixels without reattaching EXIF rotation."""
    image.save(
        destination,
        format="JPEG",
        quality=95,
        subsampling=0,
        icc_profile=image.info.get("icc_profile"),
    )


def oriented_rgb(source: Image.Image) -> tuple[Image.Image, int]:
    """Return upright RGB pixels and the source EXIF orientation."""
    exif = source.getexif()
    orientation = exif.get(274, 1)
    if source.format == "HEIF" and source.info.get("original_orientation"):
        # pillow-heif resets EXIF on open. libheif handles irot/imir, but
        # some cameras only write EXIF. Inspect the frame before load()
        # releases the HEIF handle. A crop (clap) alone does not orient it.
        orientation = source.info["original_orientation"]
        try:
            frame = source._heif_file[source.tell()]
            transforms = frame._c_image.transformations
        except AttributeError as error:
            raise RuntimeError(
                "Cannot read HEIF container orientation. "
                'Run python -m pip install "pillow-heif>=1.8"'
            ) from error
        if not any(op[0] in ("irot", "imir") for op in transforms):
            exif[274] = orientation
    return ImageOps.exif_transpose(source).convert("RGB"), orientation

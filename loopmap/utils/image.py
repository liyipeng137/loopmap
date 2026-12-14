# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Apply the same image orientation for inference and COLMAP export."""

from PIL import Image, ImageOps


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

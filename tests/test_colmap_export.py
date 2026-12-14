# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- Binary export includes matching images, poses and bounded source tracks.
- COLMAP reads the model and projects the exported observations correctly.
- Source-resolution export writes oriented JPEGs and lifts cameras and tracks.
- HEIC orientation is applied once to the inference grid and exported JPEG.
- The point cap redistributes spare quotas and allows camera-only export.
- Non-rigid transforms and unsupported intrinsics are rejected.
- Extreme coordinates that overflow reprojection error are skipped.
- EPO uses COLMAP's crop for RGB, depth, edge masks and TSDF intrinsics.
"""

import io
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from loopmap.utils.colmap import write_colmap_zip


@pytest.fixture
def colmap_data() -> dict:
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    poses[1, :3, 3] = [1, 2, 3]
    k = np.repeat(np.array([[[4, 0, 1], [0, 5, 0.5], [0, 0, 1]]]), 2, axis=0)
    y, x = np.indices((2, 3))
    camera = np.stack([(x - 1) / 2, (y - 0.5) / 2.5, x * 0 + 2], axis=-1)
    points = camera @ poses[:, None, :3, :3].transpose(0, 1, 3, 2)
    points = points + poses[:, None, None, :3, 3]
    points[0, 0, 0] = np.nan
    images = np.full((2, 3, 2, 3), 0.5)
    images[0, :, 1, 1] = 0
    keep = np.ones((2, 2, 3), dtype=bool)
    keep[1, 0, :] = False
    return dict(
        camera_to_world=poses,
        intrinsics=k,
        points=points,
        images=images,
        keep_mask=keep,
        filter_black=True,
        max_points=6,
    )


def test_colmap_binary_bundle(tmp_path: Path, colmap_data: dict) -> None:
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **colmap_data)
    with ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "sparse/0/rigs.bin",
            "sparse/0/frames.bin",
            "sparse/0/cameras.bin",
            "sparse/0/images.bin",
            "sparse/0/points3D.bin",
            "images/frame_000001.png",
            "images/frame_000002.png",
        }
        with archive.open("images/frame_000001.png") as image:
            assert Image.open(image).size == (3, 2)
        rigs = archive.read("sparse/0/rigs.bin")
        frames = archive.read("sparse/0/frames.bin")
        assert struct.unpack_from("<Q", rigs) == (2,)
        assert list(struct.iter_unpack("<IIiI", rigs[8:])) == [
            (1, 1, 0, 1),
            (2, 1, 0, 2),
        ]
        assert struct.unpack_from("<Q", frames) == (2,)
        for image_id, frame in enumerate(
            struct.iter_unpack("<II7dIiIQ", frames[8:]), start=1
        ):
            assert frame[:2] == (image_id, image_id)
            assert frame[-4:] == (1, 0, image_id, image_id)
        cameras = archive.read("sparse/0/cameras.bin")
        assert struct.unpack_from("<Q", cameras) == (2,)
        assert struct.unpack_from("<iiQQ4d", cameras, 8) == (
            1,
            1,
            3,
            2,
            4,
            5,
            1.5,
            1.0,
        )
        points = archive.read("sparse/0/points3D.bin")
        assert struct.unpack_from("<Q", points) == (6,)
        for index, record in enumerate(
            struct.iter_unpack("<Q3d3BdQii", points[8:])
        ):
            point_id, _, _, _, r, g, b, error, track, image_id, pixel = record
            assert point_id == index + 1 and (r, g, b) == (128, 128, 128)
            assert error < 1e-8 and track == 1
            assert (image_id, pixel) == (1 + index // 3, index % 3)


def test_colmap_reads_binary_bundle(tmp_path: Path, colmap_data: dict) -> None:
    pycolmap = pytest.importorskip("pycolmap")
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **colmap_data)
    with ZipFile(output) as archive:
        archive.extractall(tmp_path)
    model = pycolmap.Reconstruction(tmp_path / "sparse" / "0")
    if hasattr(model, "is_valid"):
        assert model.is_valid()
    assert model.num_reg_images() == 2 and model.num_points3D() == 6
    for image_id, image in model.images.items():
        assert (tmp_path / "images" / image.name).is_file()
        expected = colmap_data["camera_to_world"][image_id - 1]
        assert np.allclose(image.projection_center(), expected[:3, 3])
        pose = image.cam_from_world
        if callable(pose):
            pose = pose()
        fx, fy, cx, cy = model.cameras[image.camera_id].params
        for observation in image.points2D:
            point = model.points3D[observation.point3D_id]
            assert len(point.track.elements) == 1
            xyz = pose.rotation.matrix() @ point.xyz + pose.translation
            xy = xyz[:2] / xyz[2] * [fx, fy] + [cx, cy]
            assert np.allclose(xy, observation.xy)


def test_colmap_source_resolution(tmp_path, colmap_data):
    pycolmap = pytest.importorskip("pycolmap")
    jpeg = tmp_path / "oriented.jpg"
    Image.new("RGB", (30, 15), "red").save(jpeg)
    rotated = tmp_path / "rotated.jpg"
    rgb = Image.fromarray(
        np.arange(15 * 30 * 3, dtype=np.uint8).reshape(30, 15, 3)
    )
    exif = Image.Exif()
    exif[274] = 6
    rgb.save(rotated, exif=exif)

    poses = colmap_data["camera_to_world"]
    k = np.repeat(np.array([[[8, 0, 4], [0, 8, 2], [0, 0, 1]]]), 2, axis=0)
    y, x = np.indices((4, 8))
    camera_points = np.stack([(x - 4) / 4, (y - 2) / 4, x * 0 + 2], axis=-1)
    points = camera_points @ poses[:, None, :3, :3].transpose(0, 1, 3, 2)
    points += poses[:, None, None, :3, 3]
    archive_path = tmp_path / "high.zip"
    write_colmap_zip(
        archive_path,
        camera_to_world=poses,
        intrinsics=k,
        points=points,
        images=np.full((2, 3, 4, 8), 0.5),
        source_images=[jpeg, rotated],
    )
    with ZipFile(archive_path) as archive:
        assert archive.read("images/frame_000001.jpg") == jpeg.read_bytes()
        archive.extractall(tmp_path)
    with (
        Image.open(rotated) as stored,
        Image.open(tmp_path / "images/frame_000002.jpg") as reoriented,
        io.BytesIO() as expected,
    ):
        assert reoriented.format == "JPEG" and reoriented.size == (30, 15)
        assert reoriented.getexif().get(274, 1) == 1
        stored.transpose(Image.Transpose.ROTATE_270).save(
            expected, format="JPEG", quality=95, subsampling=0
        )
        with Image.open(expected) as expected_rgb:
            np.testing.assert_array_equal(reoriented, expected_rgb)

    model = pycolmap.Reconstruction(tmp_path / "sparse" / "0")
    expected_xy = np.column_stack([x.ravel() + 0.5, y.ravel() + 0.5]) * 3.75
    assert model.num_reg_images() == 2 and model.num_points3D() == 64
    for image_id, image in model.images.items():
        index = image_id - 1
        camera = model.cameras[image.camera_id]
        assert (camera.width, camera.height) == (30, 15)
        np.testing.assert_allclose(camera.params, [30, 30, 16.875, 9.375])
        np.testing.assert_allclose(
            image.projection_center(), poses[index, :3, 3]
        )
        for pixel_index, observation in enumerate(image.points2D):
            point = model.points3D[observation.point3D_id]
            np.testing.assert_allclose(observation.xy, expected_xy[pixel_index])
            np.testing.assert_allclose(
                point.xyz, points[index].reshape(-1, 3)[pixel_index]
            )
            assert point.error < 1e-8


@pytest.mark.parametrize("container_rotation", [False, True])
def test_heic_orientation(tmp_path, monkeypatch, container_rotation):
    heif = pytest.importorskip("pillow_heif", minversion="1.8")
    from loopmap import load_image_sequence

    heif.register_heif_opener()
    if not container_rotation:
        # Write an EXIF-only capture by disabling the encoder's irot tag.
        monkeypatch.setattr(
            "pillow_heif.as_plugin._get_orientation_for_encoder", lambda _: 1
        )
    source = tmp_path / "portrait.heic"
    image = Image.new("RGB", (96, 64), "black")
    image.paste("white", (0, 0, 48, 64))
    exif = image.getexif()
    exif[274] = 6
    image.save(source, format="HEIF", exif=exif.tobytes())

    sequence = load_image_sequence([source], long_side=48)
    assert sequence.transforms[0].exif_orientation == 6
    assert sequence.transforms[0].source_hw == (96, 64)
    assert sequence.images.shape == (1, 3, 48, 32)
    assert sequence.images[0, 0, 4, 16] > 0.9
    assert sequence.images[0, 0, 44, 16] < 0.1

    archive = tmp_path / "scene.zip"
    write_colmap_zip(
        archive,
        camera_to_world=np.eye(4)[None],
        intrinsics=np.eye(3)[None],
        points=None,
        max_points=0,
        images=sequence.images.numpy(),
        source_images=[source],
    )
    with ZipFile(archive) as bundle:
        with Image.open(
            io.BytesIO(bundle.read("images/frame_000001.jpg"))
        ) as im:
            assert im.size == (64, 96)
            assert im.getexif().get(274, 1) == 1
            assert im.getpixel((32, 8))[0] > 240
            assert im.getpixel((32, 88))[0] < 15


@pytest.mark.parametrize(("cap", "expected"), [(0, 0), (6, 4), (2, 2)])
def test_colmap_redistributes_unused_budget(
    tmp_path, colmap_data, cap, expected
):
    colmap_data["keep_mask"][1] = False
    if cap == 0:
        colmap_data["points"] = None
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **{**colmap_data, "max_points": cap})
    with ZipFile(output) as archive:
        assert struct.unpack_from(
            "<Q", archive.read("sparse/0/points3D.bin")
        ) == (expected,)
        assert (
            len(
                [
                    name
                    for name in archive.namelist()
                    if name.startswith("images/")
                ]
            )
            == 2
        )


@pytest.mark.parametrize(
    ("key", "index", "value", "message"),
    [
        ("camera_to_world", (0, 0, 0), 2, "rigid SE"),
        ("camera_to_world", (0, 0, 0), -1, "rigid SE"),
        ("camera_to_world", (0, 3, 0), 1, "rigid SE"),
        ("intrinsics", (0, 0, 1), 1, "zero-skew pinhole"),
    ],
)
def test_colmap_rejects_unsupported_geometry(
    tmp_path, colmap_data, key, index, value, message
):
    colmap_data[key][index] = value
    with pytest.raises(ValueError, match=message):
        write_colmap_zip(tmp_path / "scene.zip", **colmap_data)
    assert not list(tmp_path.iterdir())


def test_colmap_skips_overflowing_reprojection(tmp_path, colmap_data):
    colmap_data["points"] = colmap_data["points"].astype(np.float64)
    colmap_data["points"][0, 0, 0] = [1e200, 1e200, 1e-200]
    colmap_data["max_points"] = 100
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **colmap_data)
    with ZipFile(output) as archive:
        raw = archive.read("sparse/0/points3D.bin")
        (count,) = struct.unpack_from("<Q", raw)
        assert count == 7  # extreme point [0, 0, 0] skipped; 4 + 3 remain
        records = np.frombuffer(
            raw[8:],
            dtype=np.dtype(
                [
                    ("id", "<u8"),
                    ("xyz", "<f8", 3),
                    ("rgb", "u1", 3),
                    ("error", "<f8"),
                    ("track_length", "<u8"),
                    ("image_id", "<i4"),
                    ("point2d_idx", "<i4"),
                ]
            ),
        )
        assert np.isfinite(records["error"]).all()


def test_epo_undistort_fine_grid(tmp_path):
    pycolmap = pytest.importorskip("pycolmap", minversion="4.0")
    pytest.importorskip("epo")
    import torch

    from loopmap.utils.epo_refine import _tsdf_frames, _undistort

    raw = pycolmap.Camera(
        camera_id=7,
        model="RADIAL",
        width=80,
        height=60,
        params=[54.0, 39.7, 30.2, 0.33, 0.02],
    )
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(raw)
    image = pycolmap.Image(name="a.jpg", image_id=1, camera_id=7)
    model.add_image_with_trivial_frame(image, pycolmap.Rigid3d())
    Image.new("RGB", (80, 60), "white").save(tmp_path / "a.jpg")
    # The short side is rounded. Each source depth identifies its pixel.
    h, w = 23, 31
    z = np.arange(1, h * w + 1, dtype=np.float32).reshape(h, w)
    depths = {
        "a": {
            "depth": torch.from_numpy(z),
            "edges": torch.from_numpy(z % 3 == 0),
        }
    }
    target = pycolmap.undistort_camera(pycolmap.UndistortCameraOptions(), raw)
    _undistort(model, tmp_path, tmp_path / "out", depths)
    pinhole = model.cameras[7]
    assert pinhole.model.name == "PINHOLE"
    assert (pinhole.width, pinhole.height) == (target.width, target.height)
    np.testing.assert_allclose(pinhole.params, target.params)
    with Image.open(tmp_path / "out/a.jpg") as result:
        assert result.size == (target.width, target.height)
        assert np.asarray(result).min() > 240

    # Check the remap independently by projecting the output rays into RADIAL.
    out_h = round(h * target.height / raw.height)
    out_w = round(w * target.width / raw.width)
    source_scale = np.array([raw.width / w, raw.height / h])
    target_scale = np.array([target.width / out_w, target.height / out_h])
    y, x = np.indices((out_h, out_w))
    pixels = np.column_stack((x.ravel(), y.ravel())) + 0.5
    rays = target.cam_from_img(pixels * target_scale)
    uv = raw.img_from_cam(np.column_stack((rays, np.ones(len(rays)))))
    uv /= source_scale
    u, v = np.floor(uv).astype(int).T
    assert ((u >= 0) & (u < w) & (v >= 0) & (v < h)).all()
    expected = z[v, u].reshape(out_h, out_w)
    np.testing.assert_array_equal(depths["a"]["depth"].numpy(), expected)
    assert depths["a"]["edges"].dtype == torch.bool
    np.testing.assert_array_equal(
        depths["a"]["edges"].numpy(), expected % 3 == 0
    )

    rgb, depth, k, _ = next(_tsdf_frames(model, tmp_path / "out", depths, None))
    assert rgb.shape[1:] == depth.shape == (out_h, out_w)
    expected_k = target.calibration_matrix()
    expected_k[:2] /= target_scale[:, None]
    expected_k[:2, 2] -= 0.5
    np.testing.assert_allclose(k, expected_k)

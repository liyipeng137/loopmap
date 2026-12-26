# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- Invalid CLI inputs fail before inference, decoder work, or output writes.
- Video capture is released on decoder and frame-write errors.
- Tiny CPU inference writes usable NPZ/PLY and converts to a COLMAP bundle.
- High-resolution export preserves source stems, rejects depth key collisions,
  decodes HEIC once, preserves TSDF geometry and
  matches original images by frame name when reusing a saved NPZ.
- Direct and cached EPO refinement use the same original images, poses
  and depth, without a second inference pass or synthetic confidence.
- High-resolution runs report totals only for stages that ran.
- EPO seeds default to TSDF plus edges, with explicit single-source modes.
- Edge filtering preserves supported thin structures and suppresses points
  near existing samples or with insufficient baseline.
- TSDF initialization keeps the NPZ dense and gives PLY and COLMAP the same
  fused world points, with zero PLY normals and no synthetic observations.
- PLY filtering skips nonfinite samples and handles an empty result.
- Sky segmentation handles constant/invalid responses and local model paths.
- Mixed-aspect CLI policy, broken symlinks, bad devices, and directory outputs
  are checked before inference.
"""

import json
import struct
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from PIL import Image

from loopmap.cli import (
    benchmark_memory,
    demo,
    export_colmap,
    infer,
    infer_highres,
)
from loopmap.inference import LoopMapper
from loopmap.utils.export import point_cloud, write_ply
from loopmap.utils.sky import (
    non_sky_mask_from_response,
    resolve_sky_model,
    run_skyseg,
)


def _run(command, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [command.__name__, *map(str, args)])
    command.main()


@pytest.mark.parametrize(
    ("command", "extra", "message"),
    [
        (infer, ["--steps", "0"], "positive integer"),
        (infer, ["--steps", "8", "--camera-early-stop"], "cannot be combined"),
        (infer, ["--video-every", "0"], "positive integer"),
        (infer, [], "video file not found"),
        (
            demo,
            ["--decode-steps", "1,oops"],
            "comma-separated positive integers",
        ),
        (demo, ["--decode-steps", "9"], "must not exceed --max-steps"),
        (demo, ["--long-side", "31"], "positive multiple of 16"),
        (demo, ["--cutoff", "inf"], "finite and nonnegative"),
        (demo, [], "not an image directory"),
    ],
)
def test_cli_preflight(command, extra, message, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("loaded a checkpoint before validating input")

    monkeypatch.setattr(LoopMapper, "from_checkpoint", forbidden)
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match="2"):
        _run(
            command,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            tmp_path / "missing",
            "--output",
            output,
            *extra,
            "--device",
            "cpu",
        )
    assert message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_output_alias_and_stale_directory(tmp_path, monkeypatch, capsys):
    images = tmp_path / "images"
    images.mkdir()
    output = tmp_path / "scene"
    npz = output.with_suffix(".npz")
    npz.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="2"):
        _run(
            infer,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            images,
            "--output",
            output,
            "--ply",
            npz,
            "--device",
            "cpu",
        )
    assert "different files" in capsys.readouterr().err
    assert npz.read_bytes() == b"existing"
    output.mkdir()
    stale = output / "K1.npz"
    stale.write_bytes(b"previous run")
    with pytest.raises(SystemExit, match="2"):
        _run(
            demo,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            images,
            "--output",
            output,
            "--no-ply",
            "--device",
            "cpu",
        )
    assert "new or empty directory" in capsys.readouterr().err
    assert stale.read_bytes() == b"previous run"


def test_benchmark_arguments_before_cuda(monkeypatch, capsys):
    def forbidden():
        pytest.fail("touched CUDA before validating arguments")

    monkeypatch.setattr(benchmark_memory.torch.cuda, "init", forbidden)
    with pytest.raises(SystemExit, match="2"):
        _run(
            benchmark_memory,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--frames",
            "1",
            "--height",
            "417",
        )
    assert "positive multiple of 16" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("opened", "read", "message"),
    [
        (False, False, "could not open video"),
        (True, False, "no decodable frames"),
        (True, True, "could not write video frame"),
    ],
)
def test_video_releases_capture(tmp_path, monkeypatch, opened, read, message):
    captured = Namespace(
        released=False, isOpened=lambda: opened, read=lambda: (read, None)
    )
    captured.release = lambda: setattr(captured, "released", True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: captured)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    with pytest.raises((ValueError, OSError), match=message):
        infer.video_frames(Path("input.avi"), 1, tmp_path)
    assert captured.released


def test_inference_and_export(tmp_path, tiny_model, monkeypatch, capsys):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (16, 16), (125, 125, 125)).save(images / "frame.png")
    (images / "ignore.png").mkdir()
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        lambda *args, **kwargs: LoopMapper(tiny_model, "cpu"),
    )
    npz = tmp_path / "nested" / "scene.npz"
    ply = tmp_path / "nested" / "scene.ply"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        npz.with_suffix(""),
        "--ply",
        ply,
        "--steps",
        1,
        "--device",
        "cpu",
    )
    assert str(npz) in capsys.readouterr().out
    with np.load(npz, allow_pickle=False) as result:
        assert list(result["frames"]) == ["frame.png"]
        assert result["points"].shape == (1, 512, 512, 3)
    header, vertices = ply.read_bytes().split(b"end_header\n", 1)
    assert b"binary_little_endian" in header and len(vertices) % 15 == 0
    assert b"property float nx" not in header
    archive = tmp_path / "scene.zip"
    _run(export_colmap, monkeypatch, npz, archive, "--max-points", "1")
    with ZipFile(archive) as scene:
        assert "images/frame_000001.png" in scene.namelist()
    output = tmp_path / "demo"
    _run(
        demo,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        output,
        "--long-side",
        16,
        "--max-steps",
        1,
        "--no-ply",
        "--device",
        "cpu",
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["files"] == ["K_stop.npz"]


def test_highres_heic_single_decode(tmp_path, monkeypatch, tiny_model, capsys):
    heif = pytest.importorskip("pillow_heif", minversion="1.8")
    heif.register_heif_opener()
    images = tmp_path / "frames"
    images.mkdir()
    for name, value in (("c", 210), ("a", 30), ("b", 120)):
        source = Image.new("RGB", (64, 32), (value,) * 3)
        exif = source.getexif()
        exif[274] = 6
        source.save(images / f"{name}.heic", exif=exif.tobytes())

    opened = []
    original_open = Image.open

    def track_open(path, *args, **kwargs):
        if isinstance(path, Path) and path.suffix == ".heic":
            opened.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", track_open)
    mapper = LoopMapper(tiny_model, "cpu")
    monkeypatch.setattr(LoopMapper, "from_pretrained", lambda **kw: mapper)
    loop = Mock(wraps=mapper.loop)
    monkeypatch.setattr(mapper, "loop", loop)
    output = tmp_path / "scene"
    _run(
        infer_highres,
        monkeypatch,
        "--images",
        images,
        "--output",
        output,
        "--long-side",
        32,
        "--steps",
        1,
        "--device",
        "cpu",
    )
    log = capsys.readouterr().out
    assert log.count("[LoopMap] Total:") == 1
    assert "[EPO] Total:" not in log
    assert sorted(opened) == ["a.heic", "b.heic", "c.heic"]
    inputs = loop.call_args.args[0]
    assert inputs.shape == (3, 3, 32, 16)
    for i, (name, value) in enumerate([("a", 30), ("b", 120), ("c", 210)]):
        assert abs(inputs[i].mean().item() * 255 - value) < 5
        with Image.open(output / "images" / f"{name}.png") as view:
            assert view.format == "PNG"
            assert view.size == (32, 64)
            assert abs(view.getpixel((0, 0))[0] - value) < 5


def test_highres_rejects_duplicate_stems(tmp_path, monkeypatch, capsys):
    for name in ("view.png", "view.HEIC"):
        (tmp_path / name).touch()
    with pytest.raises(SystemExit, match="2"):
        _run(
            infer_highres,
            monkeypatch,
            "--images",
            tmp_path,
            "--output",
            tmp_path / "scene",
        )
    assert "image stems must be unique" in capsys.readouterr().err


def test_export_colmap_matches_source_frames(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "unused.jpg"):
        color = "red" if name == "a.jpg" else "blue"
        Image.new("RGB", (60, 30), color).save(images / name)
    saved = tmp_path / "scene.npz"
    np.savez(
        saved,
        images=np.zeros((2, 3, 16, 32)),
        frames=["b.jpg", "a.jpg"],
        camera_to_world=np.stack([np.eye(4)] * 2),
        intrinsics=np.stack([np.eye(3)] * 2),
        points=np.zeros((2, 16, 32, 3)),
    )
    output = tmp_path / "high.zip"
    _run(export_colmap, monkeypatch, saved, output, "--source-images", images)
    with ZipFile(output) as archive:
        for i, name in enumerate(("b.jpg", "a.jpg"), 1):
            assert (
                archive.read(f"images/frame_{i:06d}.jpg")
                == (images / name).read_bytes()
            )


def test_highres_epo_and_reuse(tmp_path, monkeypatch, tiny_model, capsys):
    import torch

    clock = Mock(side_effect=[0.0, 1.25, 2.0, 5.5, 6.0, 7.75])
    monkeypatch.setattr(infer_highres, "perf_counter", clock)
    monkeypatch.setattr("loopmap.utils.tsdf", Namespace(), raising=False)
    images = tmp_path / "images"
    images.mkdir()
    names = ["cam.012.PNG", "IMG_0082.JPG", "视角 3.jpeg"]
    for i, name in enumerate(names):
        Image.new("RGB", (32, 32), (i * 50, 0, 0)).save(images / name)
    load = Mock(return_value=LoopMapper(tiny_model, "cpu"))
    monkeypatch.setattr(LoopMapper, "from_pretrained", load)

    def export(initial, scene, *, images, **options):
        assert (initial / "cameras.bin").is_file()
        data = torch.load(initial / "depths.pth", weights_only=True)
        assert {p.name for p in images.iterdir()} == set(names)
        assert set(data) == {Path(name).stem for name in names}
        records = (initial / "images.bin").read_bytes()
        for path in images.iterdir():
            assert path.name.encode("utf-8") + b"\0" in records
            assert set(data[path.stem]) == {"depth"}
            assert data[path.stem]["depth"].shape == (16, 16)
            with Image.open(path) as rgb:
                assert rgb.size == (32, 32)
        # The next call must see the original RGB, not this training image.
        (scene / "images").mkdir(parents=True)
        Image.new("RGB", (30, 30)).save(scene / "images" / names[0])

    refine = Mock(side_effect=export)
    monkeypatch.setitem(
        sys.modules, "loopmap.utils.epo_refine", Namespace(refine_scene=refine)
    )
    first = tmp_path / "first"
    _run(
        infer_highres,
        monkeypatch,
        "--images",
        images,
        "--output",
        first,
        "--long-side",
        16,
        "--steps",
        1,
        "--device",
        "cpu",
        "--epo-refine",
        "--keep-initial",
    )
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "Total:" in line] == [
        "[LoopMap] Total: 1.25s",
        "[EPO] Total: 3.50s",
    ]
    assert refine.call_args.kwargs["fov_mode"] == "shared"
    assert refine.call_args.kwargs["camera_model"] == "RADIAL"
    assert refine.call_args.kwargs["init"] == "merge"
    assert refine.call_args.kwargs["edge_filter"] == "depth"
    assert refine.call_args.kwargs["tsdf_max_points"] == 200_000
    assert refine.call_args.kwargs["fine_size"] == 1024
    assert refine.call_args.kwargs["tsdf_voxel_size"] is None
    assert not refine.call_args.kwargs["offload"]
    _run(
        infer_highres,
        monkeypatch,
        "--from-loopmap",
        first,
        "--output",
        tmp_path / "second",
        "--epo-fov-mode",
        "per_frame",
        "--epo-fine-size",
        960,
        "--tsdf-voxel-size",
        0.04,
        "--offload",
        "--device",
        "cuda",
    )
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "Total:" in line] == [
        "[EPO] Total: 1.75s"
    ]
    load.assert_called_once()
    assert refine.call_count == 2
    assert refine.call_args.args[0] == first / "initial"
    assert refine.call_args.kwargs["images"] == first / "initial/images"
    assert refine.call_args.kwargs["fov_mode"] == "per_frame"
    assert refine.call_args.kwargs["fine_size"] == 960
    assert refine.call_args.kwargs["tsdf_voxel_size"] == 0.04
    assert refine.call_args.kwargs["offload"]


@pytest.mark.parametrize(
    ("flags", "init", "count"),
    [
        (["--epo-init", "epo"], "epo", None),
        (["--epo-init", "tsdf"], "tsdf", 200_000),
        (["--tsdf-init"], "tsdf", 200_000),
        (["--epo-init", "merge", "--tsdf-max-points", "42"], "merge", 42),
    ],
)
def test_epo_initialization_modes(tmp_path, monkeypatch, flags, init, count):
    monkeypatch.setattr("loopmap.utils.tsdf", Namespace(), raising=False)
    (tmp_path / "depths.pth").touch()

    def export(initial, scene, **options):
        assert options["init"] == init
        assert options["tsdf_max_points"] == count
        scene.mkdir()

    monkeypatch.setitem(
        sys.modules, "loopmap.utils.epo_refine", Namespace(refine_scene=export)
    )
    _run(
        infer_highres,
        monkeypatch,
        "--from-loopmap",
        tmp_path,
        "--output",
        tmp_path / "output",
        *flags,
    )


def test_epo_edge_filter():
    from loopmap.utils.epo_edges import EDGE_FILTERS, select_edges

    xyz = np.array(
        [[0.001, 0, 0], [1, 0, 0], [1.001, 0, 0], [2, 0, 0], [3, 0, 0]]
    )
    counts = {
        "visible": np.full(5, 5),
        "depth": np.array([5, 5, 4, 5, 2]),
        "edge": np.array([4, 4, 3, 4, 2]),
        "tight": np.array([4, 4, 2, 4, 2]),
        "directions": np.array([3, 3, 2, 1, 2]),
        "rgb_dirs": np.full(5, 3),
        "rgb": np.full(5, 5),
        "rgb_z": np.array([5, 5, 4, 5, 2]),
    }
    tsdf = np.zeros((1, 3))
    # Reject a TSDF duplicate, the lower-scored point in the same cell and
    # the one-direction track. Keep the distant RGB-supported thin point.
    assert select_edges(xyz, tsdf, counts, EDGE_FILTERS["loose"]).tolist() == [
        1,
        4,
    ]
    assert not select_edges(xyz, tsdf, counts, EDGE_FILTERS["strict"]).size


def test_epo_depth_filter_preserves_low_support_edges():
    """Keep two depth agreements without requiring a repeated edge label."""
    import torch

    from loopmap.utils.epo_edges import filter_edges

    pose = Namespace(matrix=lambda: np.eye(4)[:3])
    camera = Namespace(
        width=7,
        height=7,
        calibration_matrix=lambda: np.array(
            [[1.0, 0.0, 3.5], [0.0, 1.0, 3.5], [0.0, 0.0, 1.0]]
        ),
    )
    model = Namespace(images={})
    depths = {}
    for i in range(5):
        model.images[i] = Namespace(
            name=f"lens/{i}.jpg",
            camera=camera,
            cam_from_world=lambda: pose,
        )
        # Four of five agree on the first point. The second has only one hit.
        z = torch.full((7, 7), 3.0)
        if i < 4:
            z[3, 3] = 2.0
        if i == 0:
            z[3, 1] = 2.0
        depths[f"lens/{i}"] = {"depth": z}
    points = np.array([[0.0, 0.0, 2.0], [-4.0, 0.0, 2.0]], dtype=np.float32)
    args = points, None, model, None, depths
    assert filter_edges(*args, "depth").tolist() == [0]
    assert filter_edges(*args, "none").tolist() == [0, 1]


def test_tsdf_inference_and_colmap(tmp_path, monkeypatch):
    pytest.importorskip("open3d")
    import torch

    from loopmap import Reconstruction

    # Six separate planes. The last one has fewer triangles than the rest.
    images = tmp_path / "frames"
    images.mkdir()
    for i in range(6):
        Image.new("RGB", (240, 240), "red").save(images / f"{i}.png")
    poses = torch.eye(4).repeat(6, 1, 1)
    poses[:, 0, 3] = 2 * torch.arange(6)
    k = torch.tensor([[70.0, 0, 31.5], [0, 70, 31.5], [0, 0, 1]])
    depth = torch.ones(6, 64, 64)
    depth[-1, 24:, :] = 0
    result = Reconstruction(
        poses, k.repeat(6, 1, 1), depth, torch.zeros(6, 64, 64, 3), 6
    )

    def loop(images, *, max_steps, adaptive_stopping):
        assert max_steps == 12 and adaptive_stopping["camera_early_stop"]
        return Namespace(primary=result)

    monkeypatch.setattr(
        LoopMapper, "from_checkpoint", lambda *a, **kw: Namespace(loop=loop)
    )
    npz = tmp_path / "scene.npz"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        npz,
        "--device",
        "cpu",
        "--long-side",
        64,
        "--camera-early-stop",
        "--max-steps",
        12,
        "--tsdf-init",
        "--tsdf-max-points",
        1000,
    )
    with np.load(npz) as saved:
        assert not saved["points"].any()
        np.testing.assert_array_equal(saved["depth"], depth.numpy())
    archive = tmp_path / "scene.zip"
    _run(
        export_colmap,
        monkeypatch,
        npz,
        archive,
        "--tsdf-init",
        "--max-points",
        1000,
    )
    with ZipFile(archive) as bundle:
        bundle.extractall(tmp_path)
    sparse = tmp_path / "sparse/0"
    raw = (sparse / "points3D.bin").read_bytes()
    assert struct.unpack_from("<Q", raw) == (1000,)
    records = list(struct.iter_unpack("<Q3d3BdQ", raw[8:]))
    assert len(records) == 1000 and all(r[-1] == 0 for r in records)
    xyz = np.array([r[1:4] for r in records])
    assert set(np.rint(xyz[:, 0] / 2)) == {0, 1, 2, 3, 4}
    np.testing.assert_allclose(xyz[:, 2], 1.0, atol=0.02)
    ply = (sparse / "points3D.ply").read_bytes()
    assert ply == npz.with_suffix(".ply").read_bytes()
    header, data = ply.split(b"end_header\n", 1)
    assert header.splitlines()[3:] == [
        b"property float x",
        b"property float y",
        b"property float z",
        b"property float nx",
        b"property float ny",
        b"property float nz",
        b"property uchar red",
        b"property uchar green",
        b"property uchar blue",
    ]
    vertices = list(struct.iter_unpack("<6f3B", data))
    assert vertices == [r[1:4] + (0.0, 0.0, 0.0) + r[4:7] for r in records]
    assert vertices[0][6:] == (255, 0, 0)

    high = tmp_path / "high"
    _run(
        infer_highres,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        high,
        "--long-side",
        64,
        "--camera-early-stop",
        "--max-steps",
        12,
        "--tsdf-init",
        "--tsdf-max-points",
        1000,
        "--device",
        "cpu",
    )
    with Image.open(high / "images/0.png") as image:
        assert image.size == (240, 240)
    cameras = (high / "sparse/0/cameras.bin").read_bytes()
    assert struct.unpack_from("<iiQQ4d", cameras, 8) == (
        1,
        1,
        240,
        240,
        262.5,
        262.5,
        120,
        120,
    )
    assert (high / "sparse/0/points3D.ply").read_bytes() == ply
    assert (high / "sparse/0/points3D.bin").read_bytes() == raw


def test_colmap_cli_reports_missing_keys(tmp_path, monkeypatch, capsys):
    source = tmp_path / "bad.npz"
    np.savez(source, points=np.zeros(0))
    output = tmp_path / "scene.zip"
    with pytest.raises(SystemExit, match="2"):
        _run(export_colmap, monkeypatch, source, output)
    assert "camera_to_world, intrinsics, images" in capsys.readouterr().err
    assert not output.exists()


def test_finite_point_cloud_and_ply(tmp_path):
    points = np.array([[[[1, 2, 3], [np.nan, 2, 3], [4, 5, 6]]]])
    images = np.full((1, 3, 1, 3), 0.5)
    xyz, rgb = point_cloud(points, images)
    np.testing.assert_array_equal(xyz, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(rgb, [[128, 128, 128], [128, 128, 128]])
    points[:] = np.nan
    xyz, rgb = point_cloud(points, images)
    assert xyz.shape == rgb.shape == (0, 3)
    output = tmp_path / "empty.ply"
    write_ply(output, xyz, rgb)
    assert b"element vertex 0\n" in output.read_bytes()
    with pytest.raises(ValueError, match="match the points"):
        write_ply(output, np.ones((2, 3)), np.zeros((1, 3), dtype=np.uint8))


def test_sky_constant_invalid_and_local_model(tmp_path, monkeypatch):
    model = tmp_path / "skyseg.onnx"
    model.touch()
    monkeypatch.setenv("LOOPMAP_SKYSEG_MODEL", str(model))
    assert resolve_sky_model() == model
    with pytest.raises(FileNotFoundError, match="regular file"):
        resolve_sky_model(tmp_path)
    response = np.full((1, 1, 320, 320), 0.5, dtype=np.float32)
    session = Namespace(
        get_inputs=lambda: [Namespace(name="x")],
        get_outputs=lambda: [Namespace(name="y")],
        run=lambda *_: [response],
    )
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    with np.errstate(all="raise"):
        assert non_sky_mask_from_response(
            run_skyseg(session, image), (8, 12)
        ).all()
    response[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        run_skyseg(session, image)


def test_cli_resize_policy_and_preflight_edge_cases(
    tmp_path, monkeypatch, capsys
):
    from loopmap.utils.visualization import reconstruction_scene, select_points

    mixed = tmp_path / "mixed"
    mixed.mkdir()
    Image.new("RGB", (64, 32)).save(mixed / "00.png")
    Image.new("RGB", (32, 64)).save(mixed / "01.png")
    checkpoint = tmp_path / "unused.safetensors"
    checkpoint.write_bytes(b"")
    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("checkpoint loader should not run")

    monkeypatch.setattr(LoopMapper, "from_checkpoint", classmethod(fail))
    # Broken symlink, "." output, directory, and invalid device fail fast.
    broken = tmp_path / "broken_out"
    broken.symlink_to(tmp_path / "missing_target")
    for argv in (
        ["--checkpoint", checkpoint, "--images", mixed, "--output", broken],
        ["--checkpoint", checkpoint, "--images", mixed, "--output", "."],
        ["--checkpoint", checkpoint, "--images", mixed, "--output", mixed],
        [
            "--checkpoint",
            checkpoint,
            "--images",
            mixed,
            "--output",
            tmp_path / "scene.npz",
            "--device",
            "bogus:0",
        ],
    ):
        with pytest.raises(SystemExit, match="2"):
            _run(infer, monkeypatch, *argv)
    with pytest.raises(SystemExit, match="2"):
        _run(
            demo,
            monkeypatch,
            "--checkpoint",
            checkpoint,
            "--images",
            mixed,
            "--output",
            broken,
        )
    assert not called
    capsys.readouterr()

    # --resize-policy stretch allows mixed-aspect images in loopmap-infer.
    from tests.conftest import make_tiny_model

    mapper = LoopMapper(make_tiny_model(), "cpu")
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        classmethod(lambda cls, *_a, **_k: mapper),
    )
    out_npz = tmp_path / "stretched.npz"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        checkpoint,
        "--images",
        mixed,
        "--output",
        out_npz,
        "--long-side",
        "32",
        "--resize-policy",
        "stretch",
        "--steps",
        "1",
        "--device",
        "cpu",
    )
    assert out_npz.is_file()

    # select_points drops float64 coordinates that overflow float32.
    huge = np.array([[[[1e39, 0.0, 1.0], [1.0, 2.0, 3.0]]]], dtype=np.float64)
    rgb = np.full((1, 3, 1, 2), 0.5, dtype=np.float32)
    xyz, colors = select_points(huge, rgb, max_points=10)
    assert xyz.shape == (1, 3) and np.isfinite(xyz).all()
    reconstruction_scene(xyz, colors)

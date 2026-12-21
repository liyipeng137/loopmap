# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- Invalid CLI inputs fail before inference, decoder work, or output writes.
- Video capture is released on decoder and frame-write errors.
- Tiny CPU inference writes usable NPZ/PLY and converts to a COLMAP bundle.
- High-resolution inference passes through camera stopping and step limits.
- Parallel HEIC export decodes each file once and keeps RGB and view order.
- EPO reuse skips the network and forwards the camera, FOV and offload settings.
- PLY filtering skips nonfinite samples and handles an empty result.
- Sky segmentation handles constant/invalid responses and local model paths.
- Mixed-aspect CLI policy, broken symlinks, bad devices, and directory outputs
  are checked before inference.
"""

import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
import torch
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
        (infer, ["--steps", "8", "--camera-early-stop"], "not allowed"),
        (infer, ["--video-every", "0"], "positive integer"),
        (infer, [], "video file not found"),
        (infer_highres, ["--max-steps", "0"], "positive integer"),
        (
            infer_highres,
            ["--steps", "8", "--camera-early-stop"],
            "cannot be combined with --steps",
        ),
        (infer_highres, ["--epo-fov-mode", "shared"], "EPO options require"),
        (
            infer_highres,
            ["--epo-refine", "--tsdf-init", "--epo-depth-refit", "none"],
            "requires dense depth",
        ),
        (
            infer_highres,
            ["--steps", "2", "--max-steps", "4"],
            "not allowed with argument --steps",
        ),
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


@pytest.mark.parametrize(
    ("options", "loop_kwargs"),
    [
        (["--max-steps", 2], {"max_steps": 2, "adaptive_stopping": None}),
        (["--steps", 2], {"max_steps": 2, "adaptive_stopping": False}),
        (
            ["--max-steps", 8, "--camera-early-stop"],
            {"max_steps": 8, "adaptive_stopping": {"camera_early_stop": True}},
        ),
    ],
)
def test_highres_loop_limits(
    tmp_path, tiny_model, monkeypatch, options, loop_kwargs
):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (32, 32), (125, 125, 125)).save(images / "frame.png")
    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.touch()
    mapper = LoopMapper(tiny_model, "cpu")
    loop = Mock(wraps=mapper.loop)
    monkeypatch.setattr(mapper, "loop", loop)
    monkeypatch.setattr(LoopMapper, "from_checkpoint", lambda *a, **kw: mapper)

    output = tmp_path / "scene"
    _run(
        infer_highres,
        monkeypatch,
        "--checkpoint",
        checkpoint,
        "--images",
        images,
        "--output",
        output,
        "--long-side",
        16,
        *options,
        "--device",
        "cpu",
    )

    assert loop.call_count == 1
    assert loop.call_args.kwargs == loop_kwargs
    assert (output / "sparse/0/cameras.bin").is_file()


def test_highres_heic_single_decode(tmp_path, monkeypatch, tiny_model):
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
    assert sorted(opened) == ["a.heic", "b.heic", "c.heic"]
    inputs = loop.call_args.args[0]
    assert inputs.shape == (3, 3, 32, 16)
    for i, value in enumerate([30, 120, 210]):
        assert abs(inputs[i].mean().item() * 255 - value) < 5
        with Image.open(output / f"images/frame_{i + 1:06d}.jpg") as view:
            assert view.size == (32, 64)
            assert abs(view.getpixel((0, 0))[0] - value) < 5


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize(
    ("options", "camera", "fov"),
    [
        ([], "RADIAL", "per_frame"),
        (
            [
                "--epo-camera-model",
                "SIMPLE_PINHOLE",
                "--epo-fov-mode",
                "shared",
            ],
            "SIMPLE_PINHOLE",
            "shared",
        ),
    ],
)
def test_highres_reuse(
    tmp_path, monkeypatch, tiny_model, offload, options, camera, fov
):
    images = tmp_path / "images"
    images.mkdir()
    for i in range(3):
        Image.new("RGB", (32, 32), (i * 50, 0, 0)).save(images / f"{i}.png")
    mapper = LoopMapper(tiny_model, "cpu")
    load = Mock(return_value=mapper)
    monkeypatch.setattr(LoopMapper, "from_pretrained", load)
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
        "--keep-initial",
        "--device",
        "cpu",
    )
    initial = first / "initial"
    assert (initial / "cameras.bin").is_file()
    depths = torch.load(initial / "depths.pth", weights_only=True)
    assert set(depths) == {f"frame_{i:06d}" for i in range(1, 4)}
    for entry in depths.values():
        assert set(entry) == {"depth"}  # dummy confidence masks the whole map
        assert entry["depth"].shape == (16, 16)

    def export(initial, scene, *, images, **kwargs):
        assert {p.stem for p in images.iterdir()} == set(depths)
        if camera == "RADIAL":
            assert images == first / "images"
            assert not (scene / "images").exists()
            (scene / "images").mkdir(parents=True)
        else:
            assert images == scene / "images"

    refine = Mock(side_effect=export)
    monkeypatch.setitem(
        sys.modules, "loopmap.utils.epo_refine", Namespace(refine_scene=refine)
    )
    second = tmp_path / "second"
    _run(
        infer_highres,
        monkeypatch,
        "--from-loopmap",
        initial,
        "--output",
        second,
        "--epo-fine-size",
        1920,
        *options,
        "--device",
        "cuda" if offload else "cpu",
        *(["--offload"] if offload else []),
    )
    load.assert_called_once()
    refine.assert_called_once()
    assert refine.call_args.args[0] == initial
    assert refine.call_args.kwargs["offload"] is offload
    assert refine.call_args.kwargs["fine_size"] == 1920
    assert refine.call_args.kwargs["camera_model"] == camera
    assert refine.call_args.kwargs["fov_mode"] == fov
    assert (second / "images").is_dir()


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

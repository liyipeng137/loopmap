# LoopMap Demos and CLI Tools

Detailed usage for the interactive Gradio demo, command-line inference tools, COLMAP binary export, and offline keyframe SLAM. All commands assume LoopMap is installed in your environment (see the [root README](../README.md#installation)).

## Interactive demo (Gradio)

Drop images or a video in the browser, run the refinement loop, and explore the point cloud and cameras of every decoded pass: tick *Decode all passes* and step through them with the viewer's **K** slider (or **Play**). The *SLAM (keyframes)* mode reconstructs a long sequence from its keyframes and overlays the interpolated camera trajectory.

```bash
python -m pip install -e ".[demo]"
python demo/demo_gradio.py --checkpoint loopmap.safetensors --port 7860
```

On a remote GPU machine, forward the port (`ssh -L 7860:localhost:7860 <machine>`) and open http://localhost:7860.

- **Viewer point budget & HTTP compression:** The viewer shares a 4-million-point budget across decoded passes by default (`--max-points`), with a floor of 200,000 points per pass unless the requested cap is lower. GLB responses use lossless HTTP gzip when the client supports it; saved GLBs and full-resolution NPZ exports are unchanged.
- **Sky filtering & offline use:** Pass `--sky-model /path/to/skyseg.onnx` (or set `LOOPMAP_SKYSEG_MODEL`) to use a local sky-segmentation model instead of downloading from Hugging Face. Note that the browser 3D viewer still loads Three.js from jsDelivr.
- **Mixed aspect ratios:** Images default to strict aspect-ratio matching against the first view; enable *Stretch mixed aspect ratios* in Settings to resize differing ratios to the first view's grid.

## Command-line demos (`loopmap-demo` and `loopmap-infer`)

```bash
# K_stop (NPZ + PLY) and summary.json. The output directory must be new or empty.
loopmap-demo --checkpoint loopmap.safetensors --images frames/ --output out/

# At most 16 iterations, also decoding iterations 1, 4 and 16 of the same loop:
loopmap-demo --checkpoint loopmap.safetensors --images frames/ --output out-passes/ \
    --max-steps 16 --decode-steps 1,4,16

# Cameras, depth and points of a folder of images or a video, as one .npz (and a PLY):
loopmap-infer --checkpoint loopmap.safetensors --images frames/ --output scene.npz --ply scene.ply

# Keep every 10th video frame (including the first), run exactly eight passes, and use the CPU:
loopmap-infer --checkpoint loopmap.safetensors --images clip.mp4 --video-every 10 \
    --steps 8 --device cpu --output video.npz
```

- `loopmap-demo` stops after at most 8 passes by default; `loopmap-infer` uses the API's default cap of 32 unless `--steps` is set.
- Both commands support `--long-side`, `--resize-policy {strict,stretch}`, and `--num-gpus P` (sequence-parallel CUDA inference on one host).
- The `python demo/demo.py` and `python scripts/infer.py` compatibility wrappers remain available from a checkout or extracted source distribution.

### NPZ and PLY output format

Load the NPZ with `numpy.load(path, allow_pickle=False)`. Every array shares the same view order:

- `images`: float32 RGB `(V, 3, H, W)` in `[0, 1]` at inference resolution
- `camera_to_world`: `(V, 4, 4)` OpenCV camera-to-world poses relative to view 0 (up to global scale)
- `intrinsics`: `(V, 3, 3)` pinhole intrinsics at inference resolution, integer pixel centers
- `depth`: `(V, H, W)` (z-depth in the same scale)
- `points`: `(V, H, W, 3)` world coordinates
- `refinement_steps`: scalar pass index `K`
- `frames`: Unicode string array of image basenames or generated video frame labels such as `000010.png` (zero-based source frame index, not a permanent file)

PLY exports use binary little-endian XYZ + RGB and keep all finite points.

## COLMAP binary export

In the Gradio demo, select a pass in **Pass**, choose **COLMAP (.zip)** under **Export format**, and click **Export** (the same control exports NumPy, GLB, SLAM `trajectory.npz`, and per-pass TUM trajectories). The export honors the active sky and background filters and includes all reconstructed views (keyframes in SLAM mode).

To export a saved pass from the command line:

```bash
loopmap-export-colmap out/K_stop.npz scene.zip --max-points 100000
```

Extract the archive and open `sparse/0` in COLMAP with `images/` as the image directory:

- Contains modern COLMAP binary files: `rigs.bin`, `frames.bin`, `cameras.bin`, `images.bin`, and `points3D.bin`.
- Generated PNG names (`frame_000001.png`, …) follow the NPZ view order at inference resolution, with intrinsics and 2D observations shifted by `+0.5` pixels to COLMAP's convention.
- `--max-points` is a global cap distributed as evenly across views as available observations allow (`--max-points 0` keeps only cameras and images).
- Each sampled 3D point has one source-pixel observation, not a multi-view track for bundle adjustment.

### Full-resolution COLMAP scene

```bash
loopmap-infer-highres --images frames/ --checkpoint loopmap.safetensors \
    --output scene-high/ --offload
```

For example, the command runs inference at `512×384` for `1920×1440` photos and writes full-resolution JPEGs to `scene-high/images/`. Already oriented RGB JPEGs are copied directly. The cameras, observations and up to 100,000 low-resolution point samples are in `scene-high/sparse/0/`. Intrinsics and 2D observations are mapped to the exported image grid. Source images must have the same EXIF-oriented size and admit an exact uniform resize to the patch-aligned inference grid.

For HEIC or HEIF input, install the optional decoder with `python -m pip install ".[heic]"` from the repository root, then pass the original photo directory to the same command. Both inference and JPEG export use the orientation applied by the HEIF container, falling back to EXIF when the container has no rotation or mirror. For example, a 1920×1440 EXIF-only image with orientation 6 gives a 384×512 inference grid and a 1440×1920 JPEG. If an earlier export is sideways, rerun from the originals with `--images` to rebuild matching cameras and depth.

The high-resolution CLI decodes each HEIC once. Up to eight workers resize the oriented pixels for inference and save full-size JPEGs in the temporary directory for export. RADIAL refinement also processes views in parallel during undistortion. Frame order is preserved. [SageAttention2++](../docs/installation.md#sageattention2) runs automatically on supported CUDA configurations.

`--checkpoint` loads local weights without contacting Hugging Face. Omit it to use `facebook/loopmap` from the Hub. `--offload` is optional for CUDA inference, and the default stopping rule is adaptive. In a checkout, the same command is available as `python -m loopmap.cli.infer_highres`. For PERF-GS, select the output directory as `--scene` and pass `--downsample 1` to train at the exported resolution.

To try [camera stability early stopping](../docs/api.md#camera-stability-early-stopping) with a 12-pass limit, run

```bash
loopmap-infer-highres --images frames/ --checkpoint loopmap.safetensors \
    --output scene-early/ --offload --max-steps 12 --camera-early-stop
```

Both `loopmap-infer` and `loopmap-infer-highres` support `--camera-early-stop`. It is off by default and affects only LoopMap inference. It works with `--epo-refine` and `--tsdf-init` on the high-resolution CLI. Omit it for fixed `--steps` or when reusing predictions with `--from-loopmap`.

For Kiri-GS, install the TSDF extra with `python -m pip install ".[tsdf]"` and add `--tsdf-init --tsdf-max-points 200000`. This fuses the in-memory inference depth and RGB with Open3D 0.19.0, keeps the three largest mesh components by triangle count, and writes pure TSDF seeds to `sparse/0/points3D.ply`. The PLY and exported cameras share a world frame. If a downstream stage applies Manhattan alignment or another scene transform, apply the same transform to the PLY before training.

#### Optional EPO-LM refinement

Install the [EPO submodule](https://github.com/liyipeng137/epo.git) from the LoopMap repository root in the same environment. Only the refinement path imports EPO. It uses the local LoopMap inference above and needs no other model weights. See [Triton cache warm-up](../docs/installation.md#warm-the-triton-cache) to run compilation ahead of a timed job.

```bash
git submodule update --init -- third_party/epo
python -m pip install -e ./third_party/epo

# Default refinement: per-frame focal lengths, RADIAL, cropped pinhole output.
loopmap-infer-highres --images frames/ --checkpoint loopmap.safetensors \
    --output scene-edges/ --offload --epo-refine --keep-initial

# Reuse the original LoopMap result with a larger fine grid and TSDF seeds.
loopmap-infer-highres --from-loopmap scene-edges/initial/ \
    --output scene-tsdf/ --epo-fine-size 1920 --tsdf-init

# Fit a single pinhole camera and keep the original images.
loopmap-infer-highres --from-loopmap scene-edges/initial/ \
    --output scene-shared/ --epo-fov-mode shared --epo-camera-model SIMPLE_PINHOLE
```

With `--images`, refinement runs only when you pass `--epo-refine`. With `--from-loopmap`, refinement is automatic. Both use `--epo-fov-mode per_frame --epo-camera-model RADIAL` by default. The output directory itself is the training scene. Pass it to PERF-GS with `--scene scene-edges/ --downsample 1`.

`--offload` requires CUDA. With `--images` it chunks LoopMap inference and moves cached tensors to the CPU. When EPO-LM runs, including with `--from-loopmap`, it also moves idle depths and distance fields to the CPU during annealing and rebuilds the photometric cache per stage. This reduces peak GPU memory without changing the requested refinement size or dropping frames. `--memory-efficient` applies only to LoopMap inference and cannot be combined with `--offload`.

`--keep-initial` also works without `--epo-refine`. It saves the original COLMAP model and per-frame LoopMap Z-depth in `initial/`. For a `RADIAL` run it keeps the original views in `initial/images/`. Other runs reuse the scene's `images/`. Keep the model and its images together. `--from-loopmap` accepts the scene or its `initial/` directory, skips model loading and runs EPO into a new scene. Only use trusted local results. A regular COLMAP export without `depths.pth` lacks the required depth maps.

Use overlapping images from one lens with the same dimensions and crop. EPO assumes square pixels and jointly estimates one principal point and one set of radial coefficients across all frames. `per_frame` fits a separate focal length per view. Use `--epo-fov-mode shared` to fit a single focal length. Either mode supports `--epo-camera-model SIMPLE_PINHOLE` to skip distortion fitting, undistortion and cropping.

For `RADIAL`, EPO undistorts the images and removes a fixed margin of about 1/120 per side, preserving the aspect ratio when possible. Each output `PINHOLE` camera keeps its refined focal length and shifts its principal point by the crop offset. A 1920×1080 JPEG becomes 1888×1062, and its 1024×576 depth and edge masks become 1008×567 with the same field of view. The output size stays uniform across focal lengths. Strong distortion may leave some black border pixels. Poses and world points stay in the refined world frame.

- `--epo-fine-size` sets the fine-stage long side (default 1024). EPO starts at 512, then extracts fresh edges from the full-resolution JPEGs resized to the requested grid. Increasing it uses more GPU memory. `--epo-anneal` sets the number of final tightening stages (default 2).
- `sparse/0/` contains refined COLMAP cameras matching the exported JPEGs, `pairs.json`, optimization logs and `depths.pth` on the fine grid after any undistortion. `--epo-depth-refit field` fits a spatial scale field to the refined edge depths. `lstsq` fits one affine correction per view. `none` saves only edge depths and cannot be used for TSDF.
- With EPO, `points3D.bin` and `points3D.ply` contain the same initialization. By default these are colored edge points (up to `--max-points`, 100,000 by default). `--tsdf-init` selects only the TSDF surface samples (`--tsdf-max-points`, default 200,000) fused from the refined poses, intrinsics and refit depth. Fusion uses each view's exported intrinsics scaled to its depth dimensions and resizes the rectified RGB to match.

## Offline keyframe SLAM

LoopMap performs offline reconstruction on uniformly strided keyframes and interpolates a trajectory for the remaining frames (only keyframes have reconstructed depth). See [SLAM timing, budgets, and exports](../docs/slam.md) for endpoint-aware stride rules, budget overrides, and video timestamp handling.

```bash
# Frames recorded at 20 Hz; keyframes at most 2 Hz, at most 200 of them:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --images frames/ --fps 20 --keyframe-hz 2 --max-keyframes 200 --output out-slam-frames/

# A video (its frame rate is read from the file), in the memory-efficient schedule:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --video walk.mp4 --keyframe-hz 1 --memory-efficient --output out-slam-video/
```

Pass `--num-gpus P` to run the keyframe reconstruction across `P` CUDA GPUs on one host. Outputs include the full-sequence trajectory (`trajectory.npz`, TUM-format `trajectory_tum.txt`), per-pass keyframe NPZs (`keyframes_K_stop.npz`, …), optional `keyframes.ply` / `scene.glb`, and `summary.json`.

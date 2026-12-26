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

- `loopmap-demo` stops after at most 8 passes by default. `loopmap-infer` uses the API's default cap of 32. Use `--max-steps` to change either limit.
- Both commands support `--camera-early-stop` to finish one pass after camera predictions stabilize. Omit it for fixed `--steps`. See [camera stability and TSDF initialization](../docs/api.md#camera-stability-and-tsdf-initialization).
- Both commands support `--long-side`, `--resize-policy {strict,stretch}`, `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, and `--num-gpus P` (sequence-parallel CUDA inference on one host).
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

PLY exports use binary little-endian XYZ + RGB and keep all finite points by default. For fused surface samples install `python -m pip install -e ".[tsdf]"` and pass `--tsdf-init`. Set `--tsdf-max-points` to change the sample count (default 200,000). With `loopmap-infer`, the PLY path defaults to the NPZ path with a `.ply` suffix. With `loopmap-demo`, each exported pass gets its own PLY. The NPZ always retains its original dense point grid.

TSDF PLY files include zero-valued `nx`, `ny`, and `nz` fields between XYZ and RGB for Gaussian splatting readers that require normals. These values are placeholders. The default pixel-sampled PLY layout remains XYZ + RGB.

## COLMAP binary export

In the Gradio demo, select a pass in **Pass**, choose **COLMAP (.zip)** under **Export format**, and click **Export** (the same control exports NumPy, GLB, SLAM `trajectory.npz`, and per-pass TUM trajectories). The export honors the active sky, edge, and background filters and includes all reconstructed views (keyframes in SLAM mode).

To export a saved pass from the command line:

```bash
loopmap-export-colmap out/K_stop.npz scene.zip --max-points 100000

# Fuse a saved RGB-D pass without rerunning the network.
loopmap-export-colmap out/K_stop.npz scene-tsdf.zip --tsdf-init --max-points 200000
```

Extract the archive and open `sparse/0` in COLMAP with `images/` as the image directory:

- Contains modern COLMAP binary files: `rigs.bin`, `frames.bin`, `cameras.bin`, `images.bin`, and `points3D.bin`.
- Generated PNG names (`frame_000001.png`, …) follow the NPZ view order at inference resolution, with intrinsics and 2D observations shifted by `+0.5` pixels to COLMAP's convention.
- `--max-points` is a global cap distributed as evenly across views as available observations allow (`--max-points 0` keeps only cameras and images).
- Pixel samples have one source-pixel observation. With `--tsdf-init`, `--max-points` specifies the fused point count (default 200,000). The archive includes the same XYZ and RGB in `sparse/0/points3D.bin` and `sparse/0/points3D.ply`. Fused points have empty tracks because they have no individual source observation.

### Full-resolution COLMAP scene

```bash
# Install the optional HEIC decoder and TSDF fusion dependencies.
python -m pip install -e ".[heic,tsdf]"

loopmap-infer-highres --images frames/ --checkpoint loopmap.safetensors \
    --output scene-high/ --long-side 512 --accelerate low_vram \
    --camera-early-stop --tsdf-init

# Reuse an existing NPZ with its original photos.
loopmap-export-colmap scene.npz scene-high.zip --source-images frames/
```

The first command accepts an image directory and writes a new or empty scene directory. Omit `--checkpoint` to load `facebook/loopmap`. The same command is available as `python -m loopmap.cli.infer_highres` from a checkout.

The inference grid follows `--long-side` and `--resize-policy`. The export uses each photo's oriented dimensions. `loopmap-infer-highres` keeps JPEG and PNG filenames and converts other formats to PNG with the original stem. Stems must be unique ignoring case. HEIC and HEIF inputs use the container orientation or the EXIF fallback. The loader decodes each HEIC once for inference and export.

The scene contains `images/<filename>` and `sparse/0/*.bin`. Camera intrinsics and 2D observations use the original image grid. Pixel samples and TSDF fusion use the inference grid. Use `--max-points` for pixel samples (default 100,000, zero for cameras and images only), or `--tsdf-init --tsdf-max-points 200000` for matching fused points in `points3D.bin` and `points3D.ply`.

The second command looks up the original files by the NPZ's `frames` names, in saved order. Supply the same uncropped images used for inference. Add `--tsdf-init` to fuse the saved depth. Without `--source-images`, the ZIP retains its usual inference-resolution PNGs.

### EPO-LM training scene

Install the EPO fork from the `codex/loopmap-epo-intrinsics` working branch in the same Python environment as LoopMap. For adjacent checkouts, run the following from LoopMap.

```bash
python -m pip install -e ../epo
python -m pip install -e ".[tsdf]"
loopmap-infer-highres --images frames/ --checkpoint loopmap.safetensors \
    --long-side 512 --accelerate low_vram --max-steps 12 --camera-early-stop \
    --epo-refine --keep-initial --output scene/

# Reuse the original images, poses and Z-depth without running LoopMap again.
loopmap-infer-highres --from-loopmap scene/ --epo-fov-mode per_frame \
    --offload --output scene-per-frame/
```

One LoopMap prediction feeds one EPO-LM solve, with no second network pass.
The CLI prints wall-clock seconds for each completed stage. `[LoopMap] Total`
includes image loading, model loading, inference and initial export. `[EPO] Total`
includes refinement, rectification, export and point cloud initialization.
Reusing a scene with `--from-loopmap` prints only the EPO total.

Use photos with a common oriented size and one lens. The default
`--epo-fov-mode shared` fits one focal length, principal point and two radial
distortion coefficients. `per_frame` fits a separate focal length for each
image and shares the other parameters. `--epo-camera-model SIMPLE_PINHOLE`
disables radial correction and cropping. The fine stage defaults to a 1024 px
long side and `--epo-depth-refit field` propagates the edge depth corrections.

Pass the output directory directly to the trainer.

| Path | Contents |
|---|---|
| `images/<filename>` | Rectified RGB. RADIAL trims about 1/120 from each side, with a common crop for every view. |
| `depth/<stem>.npy` | Float32 camera-Z in final reconstruction units, aligned pixel for pixel to the image. Invalid depth is zero. |
| `sparse/0/` | PINHOLE cameras, poses, rigs, frames and the chosen initial cloud in `points3D.bin` and `points3D.ply`. |
| `sparse/0/depths.pth` | Rectified depth and edge mask at the cropped refit resolution, keyed by image stem. Scale each of the first two COLMAP K rows by that axis's depth/RGB size ratio. |
| `initial/` | With `--keep-initial`, the raw LoopMap cameras and depths. When refining, the original images are also stored here to keep them separate from rectified RGB. |

`--offload` also moves idle EPO buffers to the CPU during CUDA annealing.

#### Choosing the initial cloud

`--epo-init` enables EPO refinement. With `--epo-refine` or `--from-loopmap`,
the default is `merge`. The camera solve and RGB-D export are the same in
every mode.

| Mode | Initial points |
|---|---|
| `--epo-init tsdf` | The largest connected triangle component of the refined RGB-D fusion. |
| `--epo-init epo` | Original colored EPO edge points. This mode does not require Open3D. |
| `--epo-init merge` | All the TSDF samples, followed by selected EPO edge points. |

`--tsdf-max-points` controls the surface budget (200,000 by default).
For EPO `tsdf` and `merge` modes, `--tsdf-voxel-size` sets the voxel length
in scene units (default 0.02). The truncation distance is three voxel lengths.
`--max-points` caps edge candidates before filtering (100,000 by default).
Without EPO, `--tsdf-init` keeps the original LoopMap TSDF behavior.
For compatibility, `--epo-refine --tsdf-init` still selects TSDF alone
unless `--epo-init merge` is explicit.

Use `--epo-edge-filter` only in merge mode. The default `depth` requires
at least two matching views and agreement in at least 80% of the checkable
views. Agreement means a camera-Z difference of at most 0.02 scene units
from an actual sample in the projected 3×3 depth neighborhood. Occluded
and out-of-frame projections are excluded. It keeps the original XYZ and RGB
and performs no spatial thinning. Use `none` to keep all edge candidates.

Additional presets restrict support to multiple viewing directions separated
by at least 5 degrees and apply spatial thinning. They require matching EPO
edge depths and nearby RGB edges. A separate thin-structure selection permits
lower depth agreement for strong RGB edges away from the TSDF cloud.

| Preset | Views / edge hits / directions | Depth / edge / RGB + depth ratios | TSDF spacing / voxel |
|---|---|---|---|
| `strict` | 10 / 6 / 3 | 80% / 35% / 50% | 0.005 / 0.015 |
| `balanced` | 5 / 3 / 2 | 80% / 20% / 50% | 0.005 / 0.015 |
| `loose` | 3 / 2 / 2 | 70% / 10% / 35% | 0.005 / 0.015 |
| `dense` | 3 / 2 / 2 | 70% / 10% / 35% | 0.0025 / 0.0075 |

```bash
loopmap-infer-highres --from-loopmap scene/ --epo-init tsdf --output surface/
loopmap-infer-highres --from-loopmap scene/ --epo-init epo --output edges/
loopmap-infer-highres --from-loopmap scene/ --epo-init merge \
    --epo-edge-filter depth --output merged/
```

## Offline keyframe SLAM

LoopMap performs offline reconstruction on uniformly strided keyframes and interpolates a trajectory for the remaining frames (only keyframes have reconstructed depth). See [SLAM timing, budgets, and exports](../docs/slam.md) for endpoint-aware stride rules, budget overrides, and video timestamp handling.

```bash
# Frames recorded at 20 Hz; keyframes at most 2 Hz, at most 200 of them:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --images frames/ --fps 20 --keyframe-hz 2 --max-keyframes 200 --output out-slam-frames/

# A video (its frame rate is read from the file), using accelerated + memory-efficient inference:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --video walk.mp4 --keyframe-hz 1 --accelerate auto --memory-efficient on --output out-slam-video/
```

Pass `--num-gpus P` to run the keyframe reconstruction across `P` CUDA GPUs on one host. Outputs include the full-sequence trajectory (`trajectory.npz`, TUM-format `trajectory_tum.txt`), per-pass keyframe NPZs (`keyframes_K_stop.npz`, …), optional `keyframes.ply` / `scene.glb`, and `summary.json`.

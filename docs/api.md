# LoopMap inference API

## Load images and reconstruct

Use the types exported by `loopmap`. `LoopMapper` handles one image sequence at a time; `LoopMap` is the lower-level PyTorch model for batched inference. The heads, encoder blocks, and latent replay internals are not a stable API.

```python
from pathlib import Path
from loopmap import AdaptiveStoppingConfig, LoopMapper, load_image_sequence

sequence = load_image_sequence(sorted(Path("frames").glob("*.jpg")))
mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
# Or from a local checkpoint file:
# mapper = LoopMapper.from_checkpoint("loopmap.safetensors", device="cuda")
result = mapper.loop(
    sequence.images,
    adaptive_stopping=AdaptiveStoppingConfig(cutoff=0.2, max_steps=16),
    decode_steps=[1, 4],
)
reconstruction = result.stop_result
assert reconstruction is not None  # always true for a fresh loop
```

Images are float RGB in `[0, 1]`, shaped `(views, 3, height, width)`. Both sides of the inference grid are multiples of the model's patch size (16 by default). The loader applies EXIF orientation and resizes to the first image's grid. It rejects mixed source aspect ratios differing by more than 1%; set `resize_policy="stretch"` only if intentional, or crop the inputs to a common ratio first. `load_images` returns the tensor alone. `load_image_sequence` also returns the input path, EXIF orientation, oriented source size, inference size, and source-to-inference transform per frame. The transform maps **oriented** source pixel centers; it does not undo EXIF orientation to the encoded file grid.

## Result geometry

For one decoded pass:

- `camera_to_world`: `(views, 4, 4)`, OpenCV camera axes (+X right, +Y down, +Z forward). The first view defines the output world frame. Scale is arbitrary and not necessarily the same between passes.
- `intrinsics`: `(views, 3, 3)`, zero-skew pinhole intrinsics at inference resolution. In LoopMap's grid, the first pixel center is `(0, 0)`. To map intrinsics back to the oriented source grid, left-multiply by the inverse of `ImageTransform.source_to_inference`.
- `depth`: `(views, height, width)`, depth along camera Z, not distance along the ray. It shares the output scale of positions and translation.
- `points`: `(views, height, width, 3)`, world XYZ ordered alongside the input pixels.
- `refinement_steps`: the absolute pass index of this result.

Decoded tensors are FP32 on the mapper's device. `Reconstruction.to_numpy()` copies CUDA outputs to CPU. Call it only for results you need on the host. For CLI output names and format details see the [README](../README.md).

## Original-resolution COLMAP export

Pass the original image paths in inference order to export JPEGs with matching intrinsics and 2D observations. The camera poses, world points and depth scale are unchanged.

```python
from loopmap.utils.colmap import write_colmap_zip

write_colmap_zip(
    "scene.zip",
    images=sequence.images.numpy(),
    source_images=[t.path for t in sequence.transforms],
    camera_to_world=reconstruction.camera_to_world.cpu().numpy(),
    intrinsics=reconstruction.intrinsics.cpu().numpy(),
    points=reconstruction.points.cpu().numpy(),
)
```

For TSDF fusion replace the `points` argument with `tsdf_depth=reconstruction.depth.cpu().numpy()`. Keep the inference intrinsics in both cases. The exporter computes the source-to-inference size ratios separately for each axis to account for patch rounding. With `sx = source_width / inference_width`, the COLMAP focal length is `fx * sx` and the principal point is `(cx + 0.5) * sx`. The same mapping applies to observations and the vertical axis.

## Camera stability and TSDF initialization

Both features are optional and work independently. Install Open3D with `python -m pip install -e ".[tsdf]"` to use TSDF.

```python
result = mapper.loop(
    sequence.images, max_steps=12, adaptive_stopping={"camera_early_stop": True}
)
xyz, rgb = result.primary.tsdf_point_cloud(sequence.images, max_points=200_000)
```

The camera check, adapted from [Faster LoopMap](https://github.com/KevinXu02/faster-loopmap/blob/347750f1e09611285a63b9d17f44d63b05a1c5cb/faster_loopmap/cameras.py#L11-L61), reads the camera head from pass 3. On passes 6–31, the last three consecutive changes must each have RMS rotation below 0.15°, normalized camera centre displacement below 0.005 and log focal change below 0.005. The latent residual must be at most 0.8 and at most 1.1 times its previous value. The next pass supplies the final cameras and depth within the existing limit. The earliest camera-based endpoint is pass 7. The latent rule can still stop immediately. Fixed inference or a zero cutoff disables both checks. Camera stability is measured across views, so isolated weakly textured views may still change.

Use the same RGB tensor and view order passed to inference. TSDF uses camera Z-depth, the intrinsics of each view and OpenCV camera-to-world poses. Fusion uses 0.02 voxels, a 0.06 truncation distance and valid depths in (0.05, 50), all in the reconstruction's length units. Open3D retains up to five connected surface components ranked by triangle count. It samples the requested number of points, using mesh vertices when enough are available and surface sampling otherwise.

The result is a pair of NumPy arrays, world XYZ (`float32`) and RGB (`uint8`), each shaped `(N, 3)`. For saved arrays, use `loopmap.utils.tsdf.tsdf_point_cloud(images=..., depth=..., intrinsics=..., camera_to_world=...)`. This avoids loading the dense XYZ array.

## Fixed steps and continuation

Use `mapper.loop(images, max_steps=8, adaptive_stopping=False)` to run exactly eight passes. A mapping of `AdaptiveStoppingConfig` fields remains supported; an explicit `max_steps` overrides the bound in a config. `decode_steps` uses one-based absolute pass indices. Requested passes can extend execution past `stop_step`; `executed_steps` reports the actual extent.

```python
first = mapper.loop(sequence.images, max_steps=4, return_state=True)
assert first.state is not None
more = mapper.continue_loop(first.state, additional_steps=4)
latest = more.latest
stopped = more.stop_result if more.stop_result is not None else first.stop_result
```

`LoopState` is a mutable, in-process handle. Continue it only with the originating mapper and unchanged inference settings. The handle advances in place; `first.executed_steps` and earlier decoded tensors remain descriptions of that call. A continuation returns only the passes newly decoded in that call. It preserves an earlier `stop_step`, but `stop_result` (and the compatibility alias `primary`) is `None` if that pass was decoded before the current call. Save the earlier result yourself if you need it; the state does not retain its dense output buffers. The older `loop(resume=state, max_steps=...)` form takes an absolute bound and remains supported.

## Multi-GPU sequence-parallel inference

For long sequences on a multi-GPU machine, `ParallelLoopMapper` splits one sequence's views across `num_gpus` CUDA devices on the same host (using the process's existing `CUDA_VISIBLE_DEVICES`):

```python
from loopmap import ParallelLoopMapper

with ParallelLoopMapper.from_checkpoint("loopmap.safetensors", num_gpus=4) as sp:
    result = sp.loop(sequence.images, max_steps=16, decode_steps=[1, 4])
```

`ParallelLoopMapper` enables `MemoryEfficientInference` automatically and exposes the same `.loop()` interface as `LoopMapper` (including `run_keyframe_slam`). If a call passes fewer views than `num_gpus`, it runs directly on `cuda:0`. Use `with` or call `.close()` to release worker GPUs. When launching via `torchrun` or a caller-managed `torch.distributed` process group, call `mapper.loop(images, sequence_parallel=True)` directly.

## Acceleration, memory schedules, and devices

`LoopMapper` configures compute acceleration (`accelerate`) and activation chunking/offload (`memory_efficient`) with a consistent preset-or-dataclass interface (both defaulting to `"auto"`), either at construction or per `.loop(...)` call:

```python
from loopmap import AcceleratedInference, LoopMapper, MemoryEfficientInference

mapper = LoopMapper.from_pretrained(
    "facebook/loopmap",
    device="cuda",
    accelerate="auto",        # "auto" | "balanced" | "sparse" | "low_vram" | "off" | bool | dict | AcceleratedInference
    memory_efficient="auto",  # "auto" | "on" | "offload" | "low_vram" | "off" | bool | dict | MemoryEfficientInference
)

# Per-call schedule overrides on the same loaded model:
fast_result = mapper.loop(sequence.images).primary
dense_result = mapper.loop(sequence.images, accelerate="off", memory_efficient="on").primary
```

- **`accelerate` presets & backends:** `"balanced"` (default under `"auto"` on CUDA/ROCm, Intel XPU, and Apple Silicon MPS/MLX, both single-GPU and multi-GPU sequence-parallel) runs exact dense global attention up to `53,248` tokens and ASAP3R-style ([ASAP3R](https://asap3r.github.io/)) clustered importance-sampled global attention (`max(1% of tokens, 2,560)` keys per cluster, capped at all patch keys, with Horvitz-Thompson tail correction and cross-pass centroid warm-starting) above that threshold. `"sparse"` samples `1%` of total tokens from patch keys (capped at all patch keys) at all sequence lengths. `"low_vram"` lowers the dense threshold to `32,768` tokens (`1,536` key floor), disables duplicate compute-dtype weight caching by default, and pairs under `memory_efficient="auto"` with `chunk_tokens=16,384` and host offload above `250,000` patches on discrete GPUs. `"off"` disables kernel/sparse acceleration. `AcceleratedInference.backend` (`"auto" | "triton" | "pytorch"`) selects fused Triton kernels on CUDA/ROCm/XPU when Triton is usable and falls back to the portable vectorized PyTorch ASAP3R backend on MPS, CPU, or GPUs without Triton.
- **`memory_efficient` presets:** `"auto"` on discrete accelerators (CUDA/ROCm, XPU) uses `65,536`-token chunks, host offload above `1,000,000` patches per GPU (`16,384` / `250,000` when paired with `accelerate="low_vram"`), and per-channel INT8 trunk weight quantization (`quantize_weights=True`, cutting GPU model weights from 4.27 GiB to ~1.81 GiB in-place at `LoopMapper` construction while keeping `token_fusion` and prediction heads in FP32). On Apple Silicon unified-memory devices (`mps`), `"auto"` enables `65,536`-token chunking and W8A16 quantization with host offload disabled (`host_offload_above_patches=None`). On CPU sequence-parallel runs `"auto"` resolves to `"on"`, and on single-process CPU to `"off"`. `"on"` chunks frames (`65,536` tokens) without host offload; `"offload"` chunks frames and offloads cached states to host RAM at all lengths; `"low_vram"` uses `16,384`-token chunks and offloads above `250,000` patches; `"off"` runs unchunked without host offload (and keeps full FP32 weights when set at `LoopMapper` construction). Because W8A16 replaces trunk `nn.Linear` weights in-place on the wrapped `model` at construction time, pass `memory_efficient={"quantize_weights": False}` (or CLI `--no-quantize-weights`) when constructing `LoopMapper` if you need unquantized FP32 weights or plan to reuse `model` for training.
- **Multi-platform hardware matrix & precision:**

| Target (`device=`) | Compute dtype | Accelerated backend (`auto`) | Trunk weights (`auto`) | Host offload (`auto`) | Multi-GPU SP |
|---|---|---|---|---|---|
| NVIDIA CUDA (SM80+) | `bfloat16` | Fused Triton + Flash/SDPA | W8A16 INT8 (`1.81 GiB`) | `> 1M` patches | `nccl` |
| NVIDIA CUDA (SM70–75) | `float16` | Triton (or PyTorch fallback) | W8A16 INT8 | `> 1M` patches | `nccl` |
| AMD ROCm (`"cuda"` w/ HIP) | `bfloat16` (or `float16`) | Fused Triton (`stages <= 2`) / PyTorch fallback | W8A16 INT8 (`1.81 GiB`) | `> 1M` patches | `nccl` (RCCL) |
| Intel XPU (`"xpu"`) | `bfloat16` (or `float16`) | Triton (or PyTorch fallback) | W8A16 INT8 | `> 1M` patches | `xccl` |
| Apple Silicon MPS (`"mps"`) | `bfloat16` (probed) / `float16` | Portable PyTorch ASAP3R | W8A16 INT8 (`1.74 GiB`) | Disabled (unified RAM) | — |
| Apple Silicon MLX (`"mlx"`) | `bfloat16` | Native MLX (`loopmap.mlx`) | Fused 8-bit group-64 (`0.90 GiB`) | Unified RAM | — |
| CPU (`"cpu"`) | `float32` | Off (`accelerate="balanced"` uses PyTorch backend) | FP32 (`4.27 GiB`) | Off | `gloo` |

  Across every backend, the image encoder and aggregator run in the target compute dtype while `token_fusion`, `CameraHead`, `DenseHead`, and physical decoding run in IEEE FP32 (including `MLX_ENABLE_TF32=0` by default in `loopmap.mlx` to match PyTorch's `allow_tf32=False` default). Keep PyTorch model parameters in their default FP32 precision; storing a checkpoint in a smaller floating format does not change the runtime parameter dtype by itself. Pass `device="mlx"` to `LoopMapper.from_checkpoint` / `LoopMapper.from_pretrained` (with `pip install ".[mlx]"`) to load `.safetensors` directly into MLX and return standard `LoopResult` / `Reconstruction` outputs on CPU. Note that stateful `continue_loop` / `return_state=True` is currently supported on PyTorch devices (`cuda`, `xpu`, `mps`, `cpu`). A resumed state requires the same settings as its first call.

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

## Camera stability early stopping

For multi-view inputs, opt in with `mapper.loop(images, max_steps=12, adaptive_stopping={"camera_early_stop": True})`. The original latent RMSE rule can still stop immediately. The optional check follows the [Faster LoopMap camera stability criterion](https://github.com/KevinXu02/faster-loopmap/blob/347750f1e09611285a63b9d17f44d63b05a1c5cb/faster_loopmap/cameras.py#L11-L61).

From pass 3, LoopMap reads the camera head without decoding intermediate depth. On passes 5 through 31, both of the last two camera changes must have RMS rotation below 0.15°, normalized camera centre displacement below 0.005 and log focal change below 0.005. The latent residual must be at most 0.8 and at most 1.1 times the preceding residual. When these conditions hold, the next pass supplies the final cameras and depth within the existing pass limit. The earliest camera-based endpoint is pass 6.

This option preserves the attention backend, memory offload and requested intermediate outputs. It uses the final pass directly without averaging cameras. Stable cameras can precede depth convergence, so compare geometry on your data before enabling it for a batch. The default is off. Setting `cutoff=0` disables both stopping rules.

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

## Devices, precision, and memory

Select `device="cpu"` for small runs without CUDA. On CUDA, the image encoder and aggregator run under BF16 autocast while token fusion, the prediction heads, and physical decoding run in FP32 with autocast disabled; keep model parameters in their default FP32 precision. Storing a checkpoint in a smaller floating format does not change the runtime parameter dtype by itself. The Python API does not change process-global TF32 flags (which only affect the FP32 head and fusion ops, not the BF16 transformers); set them explicitly if comparing with the `--tf32` benchmark recipe. A resumed state requires the same settings as its first call. `MemoryEfficientInference` trades throughput and optional host memory for a lower peak VRAM requirement, not constant memory. More frames and more retained decoded passes still require additional memory.

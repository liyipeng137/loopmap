# Installation Details

## Standard Install

Requires Python 3.12 and a matching [PyTorch](https://pytorch.org/get-started/locally/) build (CUDA or CPU):

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your platform, then:
python -m pip install .
```

To install from a prebuilt wheel instead:

```bash
python -m pip install ./dist/loopmap-1.0.0-py3-none-any.whl
```

Both install the Python API and the `loopmap-demo`, `loopmap-infer`, `loopmap-infer-highres`, `loopmap-export-colmap`, and `loopmap-benchmark-memory` commands. The Gradio and SLAM launch scripts (`demo/demo_gradio.py`, `demo/demo_slam.py`) require a repository checkout or extracted source distribution. Without activating the environment, prefix commands with `micromamba run -n loopmap`.

## SageAttention2++

LoopMap uses the public `sageattn_qk_int8_pv_fp8_cuda` API from the independent [SageAttention submodule](https://github.com/thu-ml/SageAttention). Build it from the LoopMap checkout after installing CUDA PyTorch and Triton. Use a matching CUDA toolkit with `nvcc` (12.8 or newer), a C++ compiler and Ninja. The following example targets an RTX 4090. Omit `TORCH_CUDA_ARCH_LIST` to build for the visible GPUs instead.

```bash
git submodule update --init -- third_party/SageAttention
python -m pip install ninja packaging setuptools wheel
TORCH_CUDA_ARCH_LIST=8.9 EXT_PARALLEL=2 MAX_JOBS=3 NVCC_APPEND_FLAGS="--threads=2" \
    python -m pip install --no-build-isolation ./third_party/SageAttention
python -c "from sageattention import sageattn_qk_int8_pv_fp8_cuda"
```

The CUDA extension is independent of EPO's nested SageAttention checkout. Rebuild it after changing the pinned revision, PyTorch ABI or target architecture. No CLI switch is needed. On SM 8.9, 12.0 and 12.1, inference without gradients uses SageAttention2++ for global attention with more than 8,192 keys, FP16 or BF16 values, and head dimension 64 or 128. Plain and chunked inference use the same rule, including the last short query chunk. If the extension cannot be imported, LoopMap warns once per eligible device and uses PyTorch SDPA. Other attention layers, training and CPU inference keep SDPA.

INT8 Q/K and FP8 value quantization can change predictions and adaptive stopping. For representative timings, run the intended image sequence once to warm the kernel cache. A run with `--from-loopmap` skips the network and only warms EPO.

## Optional EPO-LM refinement

LoopMap pins the [EPO fork](https://github.com/liyipeng137/epo.git) at `third_party/epo`. After installing LoopMap, run these commands from the root of the Git checkout in the same environment. Use matching PyTorch and torchvision builds for your CUDA installation.

```bash
git submodule update --init -- third_party/epo
python -m pip install -e ./third_party/epo
python -c "import epo; from epo.helpers.training_scene import rectify_training_views; print(epo.__file__)"
```

The printed path should end in `third_party/epo/src/epo/__init__.py`. LoopMap calls `EPOLM` directly, so you can skip EPO's nested model submodules. Repeat the Git command after updating LoopMap to pick up any change to the pinned revision. The base LoopMap wheel works without EPO.

### Warm the Triton cache

Triton compiles GPU kernels on first use. Installing the packages or importing `EPOLM` alone does not compile them. After installation, run one representative refinement on the target NVIDIA GPU. Use the same environment and a persistent, writable cache directory for warm-up and later runs. Triton normally uses `~/.triton/cache`. If your home directory is temporary, set [`TRITON_CACHE_DIR`](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/knobs.py) to a persistent location before starting Python in each session.

```bash
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.triton/cache}"
mkdir -p "$TRITON_CACHE_DIR"
```

**With a saved LoopMap result**, point `--from-loopmap` at the `initial/` directory produced by `--keep-initial`. This skips the network and its weights. The first pass warms the cache. The optional second pass measures reuse in a fresh process. Each pass writes a separate scene under the temporary directory.

```bash
warmup_dir=$(mktemp -d)
for pass in 1 2; do
    time loopmap-infer-highres --from-loopmap scene/initial/ \
        --device cuda --epo-fov-mode per_frame --epo-camera-model RADIAL --epo-fine-size 1024 \
        --output "$warmup_dir/pass-$pass"
done
```

**Without a saved result**, use a small set of overlapping views from one lens. This example runs LoopMap and EPO-LM together and leaves `scene/initial/` ready for the command above.

```bash
loopmap-infer-highres --images warmup-images/ --checkpoint loopmap.safetensors \
    --device cuda --epo-refine --epo-camera-model RADIAL --epo-fine-size 1024 \
    --keep-initial --output scene/
```

Match the camera model, focal length mode, resolution, and other refinement settings to your workload. Both `--epo-refine` and `--from-loopmap` default to `RADIAL`, `per_frame` and a 1024 px fine grid. A small scene warms only the kernel variants it exercises. Different input shapes, GPU architectures, kernel code or Triton versions can trigger more compilation. `EPO_KERNELS=torch` bypasses Triton and `TRITON_ALWAYS_COMPILE=1` forces recompilation. See the [high-resolution examples](../demo/README.md#optional-epo-lm-refinement) for the output layout.

## CPU and Offline Use

- **CPU inference:** pass `--device cpu` to the inference CLIs (`loopmap-benchmark-memory` requires CUDA).
- **Offline wheelhouse:** prepare a wheelhouse on a connected machine for the **same OS, Python version, and CPU/CUDA build** containing LoopMap, PyTorch, and all dependencies, then run:
  ```bash
  python -m pip install --no-index --find-links /path/to/wheelhouse loopmap
  ```
- **Local assets:** CLI inference and exports work fully offline with local inputs and a local checkpoint. The Gradio demo accepts a local sky-segmentation ONNX model via `--sky-model /path/to/skyseg.onnx` or `LOOPMAP_SKYSEG_MODEL` (otherwise it downloads from Hugging Face, and the interactive viewer loads Three.js from a CDN).

## Development and Testing

```bash
python -m pip install -e ".[dev,colmap-test]"
python -m pytest -m "not cuda"
```

Add the `demo` extra (`".[dev,colmap-test,demo]"`) to test the Gradio app. See [release checks](release.md) for release artifact verification.

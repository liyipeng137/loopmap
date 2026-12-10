# Release checks

These checks do not need a GPU, a LoopMap checkpoint, or the optional sky model.
Run them in a clean environment with a CPU PyTorch build:

```bash
python -m pip install '.[dev,colmap-test]' build
python -m pytest -m 'not cuda'
python -m build
python scripts/check_release.py dist
python -m pip install --force-reinstall --no-deps dist/*.whl
```

Use a fresh `dist/` so old versions cannot be confused with the current build.
The default `python -m build` builds a wheel from the generated sdist. Outside
of the checkout, verify `loopmap-demo --help`, `loopmap-infer --help`,
`loopmap-infer-highres --help`, `loopmap-export-colmap --help`, and
`loopmap-benchmark-memory --help`. Extract
and test the sdist separately to check that its CLI scripts and tests are
complete. The `colmap-test` extra enables the real binary-reader round trip.

The wheel provides the five installed commands and the public Python API. The
Gradio and SLAM launch scripts are in the repository and sdist, not the wheel.
The license text is included in both artifacts. Before publishing, check that
links, README media, package and runtime versions, and the checkpoint download
information match the intended release. Do not publish placeholder hashes or a
checkpoint URL that is not yet available.

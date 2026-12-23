# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Check that LoopMap's built wheel and sdist carry the release surface."""

import argparse
import configparser
import email.policy
import re
from email.parser import BytesParser
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

ENTRY_POINTS = {
    "loopmap-benchmark-memory": "loopmap.cli.benchmark_memory:main",
    "loopmap-demo": "loopmap.cli.demo:main",
    "loopmap-export-colmap": "loopmap.cli.export_colmap:main",
    "loopmap-infer": "loopmap.cli.infer:main",
    "loopmap-infer-highres": "loopmap.cli.infer_highres:main",
}
ASSETS = {"loopmap/utils/demo.css", "loopmap/utils/viewer.html"}
LICENSE_EXPRESSION = "LicenseRef-FAIR-Noncommercial-Research"
VERSION_FILE = Path(__file__).resolve().parents[1] / "loopmap" / "_version.py"


def expected_version() -> str:
    match = re.search(
        r'^__version__\s*=\s*"([^"]+)"',
        VERSION_FILE.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"cannot read __version__ from {VERSION_FILE}")
    return match.group(1)


def require_members(names: set[str], expected: set[str]) -> None:
    missing = expected - names
    if missing:
        raise ValueError(
            f"missing archive members: {', '.join(sorted(missing))}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    args = parser.parse_args()
    try:
        (sdist,) = args.dist.glob("loopmap-*.tar.gz")
        (wheel,) = args.dist.glob("loopmap-*.whl")
        with open_tar(sdist) as archive:
            names = {name.partition("/")[2] for name in archive.getnames()}
            require_members(
                names,
                ASSETS
                | {
                    "AGENTS.md",
                    "LICENSE",
                    "README.md",
                    "pytest.ini",
                    "pyproject.toml",
                    "assets/logo.png",
                    "demo/README.md",
                    "demo/demo.py",
                    "demo/demo_gradio.py",
                    "demo/demo_slam.py",
                    "docs/api.md",
                    "docs/benchmarks.md",
                    "docs/model.md",
                    "docs/release.md",
                    "docs/slam.md",
                    "scripts/check_release.py",
                    "tests/__init__.py",
                    "tests/conftest.py",
                    "tests/test_release_cli.py",
                },
            )
        with ZipFile(wheel) as archive:
            names = set(archive.namelist())
            (metadata,) = (
                n for n in names if n.endswith(".dist-info/METADATA")
            )
            prefix = metadata.rpartition("/")[0]
            modules = {
                entry.split(":")[0].replace(".", "/") + ".py"
                for entry in ENTRY_POINTS.values()
            }
            require_members(
                names,
                ASSETS
                | modules
                | {f"{prefix}/licenses/LICENSE", f"{prefix}/entry_points.txt"},
            )
            config = configparser.ConfigParser()
            config.read_string(
                archive.read(f"{prefix}/entry_points.txt").decode("utf-8")
            )
            if dict(config["console_scripts"]) != ENTRY_POINTS:
                raise ValueError("unexpected wheel console scripts")
            message = BytesParser(policy=email.policy.default).parsebytes(
                archive.read(metadata)
            )
            if message["Version"] != expected_version():
                raise ValueError(
                    f"wheel Version {message['Version']!r} != "
                    f"{expected_version()!r}"
                )
            if message.get_all("License-File") != ["LICENSE"]:
                raise ValueError("wheel metadata does not reference LICENSE")
            if message["License-Expression"] != LICENSE_EXPRESSION:
                raise ValueError(
                    "unexpected wheel License-Expression: "
                    f"{message['License-Expression']!r}"
                )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Checked {sdist.name} and {wheel.name}")


if __name__ == "__main__":
    main()

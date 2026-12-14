"""Build and smoke-inspect a CPython/PyTorch-specific native Metal wheel."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from uniray.backends.metal.native import ensure_metal_core, native_source_hash

ROOT = Path(__file__).resolve().parents[2]
NATIVE_OUTPUT = ROOT / "src" / "uniray" / "_bin" / "metal"


def _run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def build(output_dir: Path, deployment_target: str) -> Path:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("the native Metal wheel must be built on Apple silicon macOS")
    os.environ["MACOSX_DEPLOYMENT_TARGET"] = deployment_target
    build_dir = ROOT / ".build" / "metal-wheel"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    core_library = ensure_metal_core(build_dir)
    binding = ROOT / "src" / "uniray" / "_native" / "metal" / "binding.mm"
    module = load(
        name="uniray_metal_native",
        sources=[str(binding)],
        extra_cflags=[
            "-ObjC++",
            "-std=c++20",
            "-fobjc-arc",
            f"-I{binding.parent}",
            f"-mmacosx-version-min={deployment_target}",
        ],
        extra_ldflags=[
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            f"-L{build_dir}",
            "-luniray_metal",
            "-Wl,-rpath,@loader_path",
            f"-mmacosx-version-min={deployment_target}",
        ],
        build_directory=str(build_dir),
        verbose=True,
    )
    extension = Path(module.__file__).resolve()
    if not extension.is_file():
        raise RuntimeError(f"Torch did not produce a native extension at {extension}")

    if NATIVE_OUTPUT.exists():
        shutil.rmtree(NATIVE_OUTPUT)
    NATIVE_OUTPUT.mkdir(parents=True)
    packaged_extension = NATIVE_OUTPUT / extension.name
    shutil.copy2(extension, packaged_extension)
    packaged_core = NATIVE_OUTPUT / core_library.name
    shutil.copy2(core_library, packaged_core)
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    manifest = {
        "format_version": 2,
        "python_tag": python_tag,
        "torch_version": str(torch.__version__),
        "platform": "darwin",
        "architecture": platform.machine(),
        "source_hash": native_source_hash(),
        "extension": packaged_extension.name,
        "core_library": packaged_core.name,
        "deployment_target": deployment_target,
    }
    (NATIVE_OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _run("lipo", "-info", str(packaged_extension))
    _run("lipo", "-info", str(packaged_core))
    _run("otool", "-L", str(packaged_extension))
    _run("otool", "-L", str(packaged_core))

    raw_dir = ROOT / "dist_raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    _run("uv", "build", "--wheel", "--out-dir", str(raw_dir))
    raw_wheels = list(raw_dir.glob("uniray-*.whl"))
    if len(raw_wheels) != 1:
        raise RuntimeError(f"expected one raw wheel, found {raw_wheels}")
    platform_tag = f"macosx_{deployment_target.replace('.', '_')}_arm64"
    _run(
        "uv",
        "tool",
        "run",
        "--from",
        "wheel",
        "wheel",
        "tags",
        "--remove",
        "--python-tag",
        python_tag,
        "--abi-tag",
        python_tag,
        "--platform-tag",
        platform_tag,
        str(raw_wheels[0]),
    )
    tagged_wheels = list(raw_dir.glob("uniray-*.whl"))
    if len(tagged_wheels) != 1 or not tagged_wheels[0].name.endswith(
        f"-{python_tag}-{python_tag}-{platform_tag}.whl"
    ):
        raise RuntimeError(f"native wheel tagging failed: {tagged_wheels}")
    with zipfile.ZipFile(tagged_wheels[0]) as wheel:
        names = wheel.namelist()
        expected = {
            f"uniray/_bin/metal/{packaged_extension.name}",
            f"uniray/_bin/metal/{packaged_core.name}",
            "uniray/_bin/metal/manifest.json",
            "uniray/_native/metal/binding.mm",
            "uniray/_native/metal/core.h",
            "uniray/_native/metal/core.mm",
            "uniray/_native/metal/kernels.metal",
        }
        missing = expected.difference(names)
        if missing:
            raise RuntimeError(f"native wheel is incomplete: {sorted(missing)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result = output_dir / tagged_wheels[0].name
    shutil.copy2(tagged_wheels[0], result)
    print(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist-metal")
    parser.add_argument(
        "--deployment-target", default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "26.0")
    )
    args = parser.parse_args()
    build(args.output_dir.resolve(), args.deployment_target)


if __name__ == "__main__":
    main()

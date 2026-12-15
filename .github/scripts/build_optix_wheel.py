"""Build a Python/Torch-ABI-independent native OptiX manylinux wheel."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from uniray.backends.optix.native import ensure_optix_core, native_source_hash

ROOT = Path(__file__).resolve().parents[2]
NATIVE_OUTPUT = ROOT / "src" / "uniray" / "_bin" / "optix"
DEFAULT_ARCHITECTURES = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "compute_75")


def _run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def build(output_dir: Path, architectures: tuple[str, ...]) -> Path:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("the native OptiX wheel must be built on Linux x86_64")
    build_dir = ROOT / ".build" / "optix-wheel"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    core_library, ptx = ensure_optix_core(build_dir, architectures=architectures)
    if NATIVE_OUTPUT.exists():
        shutil.rmtree(NATIVE_OUTPUT)
    NATIVE_OUTPUT.mkdir(parents=True)
    packaged_core = NATIVE_OUTPUT / core_library.name
    packaged_ptx = NATIVE_OUTPUT / ptx.name
    shutil.copy2(core_library, packaged_core)
    shutil.copy2(ptx, packaged_ptx)
    compiler = shutil.which("nvcc")
    if compiler is None:
        raise RuntimeError("nvcc disappeared after the native build")
    cuda_version = subprocess.check_output([compiler, "--version"], text=True).strip()
    manifest = {
        "format_version": 1,
        "platform": "linux",
        "architecture": platform.machine(),
        "source_hash": native_source_hash(),
        "core_library": packaged_core.name,
        "ptx": packaged_ptx.name,
        "gpu_architectures": list(architectures),
        "cuda_version": cuda_version,
    }
    (NATIVE_OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _run("ldd", str(packaged_core))
    _run("cuobjdump", "--list-elf", str(packaged_core))
    _run("cuobjdump", "--list-ptx", str(packaged_core))

    raw_dir = ROOT / "dist_raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    _run("uv", "build", "--wheel", "--out-dir", str(raw_dir))
    raw_wheels = list(raw_dir.glob("uniray-*.whl"))
    if len(raw_wheels) != 1:
        raise RuntimeError(f"expected one raw wheel, found {raw_wheels}")
    platform_tag = "manylinux_2_28_x86_64"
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
        "py3",
        "--abi-tag",
        "none",
        "--platform-tag",
        platform_tag,
        str(raw_wheels[0]),
    )
    tagged_wheels = list(raw_dir.glob("uniray-*.whl"))
    if len(tagged_wheels) != 1 or not tagged_wheels[0].name.endswith(
        f"-py3-none-{platform_tag}.whl"
    ):
        raise RuntimeError(f"native wheel tagging failed: {tagged_wheels}")
    with zipfile.ZipFile(tagged_wheels[0]) as wheel:
        names = wheel.namelist()
        expected = {
            "uniray/_bin/optix/libuniray_optix.so",
            "uniray/_bin/optix/programs.ptx",
            "uniray/_bin/optix/manifest.json",
            "uniray/_native/optix/core.cu",
            "uniray/_native/optix/programs.cu",
            "uniray/_native/optix/include/optix.h",
            "uniray/_native/optix/include/optix_stubs.h",
            "uniray/_native/optix/LICENSE.txt",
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
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist-optix")
    parser.add_argument(
        "--architectures",
        default=",".join(DEFAULT_ARCHITECTURES),
        help="comma-separated SASS targets plus an optional compute_XX PTX target",
    )
    args = parser.parse_args()
    architectures = tuple(value for value in args.architectures.split(",") if value)
    if not architectures:
        parser.error("at least one GPU architecture is required")
    build(args.output_dir.resolve(), architectures)


if __name__ == "__main__":
    main()

"""Lazy native Metal extension build; never imported on non-Metal backends."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from unisim.errors import BackendError, OptionalDependencyError


def metal_available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except (ImportError, AttributeError):
        return False


@lru_cache(maxsize=1)
def load_native() -> Any:
    """Compile the Objective-C++ bridge on the cold path and cache the module."""
    if sys.platform != "darwin":
        raise OptionalDependencyError("the uniray Metal backend is available only on macOS")
    try:
        import torch
        from torch.utils.cpp_extension import load
    except ImportError as error:
        raise OptionalDependencyError(
            "ray caster backend 'metal' requires PyTorch with MPS support; "
            "install torch and select device='mps'"
        ) from error
    if not torch.backends.mps.is_available():
        raise OptionalDependencyError(
            "ray caster backend 'metal' requires an available PyTorch MPS device"
        )

    native_root = Path(__file__).resolve().parents[2] / "_native"
    binding = native_root / "metal" / "binding.mm"
    kernels = native_root / "metal" / "kernels.metal"
    common = native_root / "include" / "uniray" / "geometry.h"
    try:
        shader_source = kernels.read_text(encoding="utf-8").replace(
            '#include "uniray/geometry.h"', common.read_text(encoding="utf-8")
        )
    except OSError as error:
        raise BackendError(f"uniray Metal shader resources are incomplete: {error}") from error

    build_directory = Path(
        os.environ.get("UNIRAY_BUILD_DIR", Path.cwd() / ".uniray" / "torch-extensions")
    ).resolve()
    build_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(build_directory))
    # Direct ``.venv/bin/python`` invocation does not necessarily activate the
    # environment; expose its bundled ninja executable to Torch's builder.
    executable_bin = str(Path(sys.executable).absolute().parent)
    os.environ["PATH"] = executable_bin + os.pathsep + os.environ.get("PATH", "")
    try:
        module = load(
            name="uniray_metal_native",
            sources=[str(binding)],
            extra_cflags=["-ObjC++", "-std=c++20", "-fobjc-arc"],
            extra_ldflags=["-framework", "Foundation", "-framework", "Metal"],
            build_directory=str(build_directory),
            verbose=os.environ.get("UNIRAY_NATIVE_VERBOSE") == "1",
        )
        # Bind the source text to the module object for MetalContext construction;
        # compilation itself is a cold-path operation and happens per caster.
        module.__uniray_shader_source__ = shader_source
        return module
    except Exception as error:
        raise BackendError(
            "failed to build the uniray Metal native extension; install Xcode "
            f"command-line tools and inspect the compiler diagnostic: {error}"
        ) from error


__all__ = ["load_native", "metal_available"]

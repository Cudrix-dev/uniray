"""The Metal core is independently loadable without a Torch extension."""

from __future__ import annotations

import ctypes
import platform
import sys
from pathlib import Path

import pytest

from uniray.backends.metal.native import ensure_metal_core, shader_source

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="the standalone Metal core requires Apple silicon",
)


def test_core_c_abi_loads_and_initializes_without_torch(tmp_path: Path) -> None:
    library_path = ensure_metal_core(tmp_path)
    assert ensure_metal_core(tmp_path) == library_path
    library = ctypes.CDLL(str(library_path))
    library.uniray_metal_abi_version.argtypes = []
    library.uniray_metal_abi_version.restype = ctypes.c_uint32
    library.uniray_metal_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p]
    library.uniray_metal_create.restype = ctypes.c_void_p
    library.uniray_metal_destroy.argtypes = [ctypes.c_void_p]
    library.uniray_metal_destroy.restype = None
    library.uniray_metal_last_error.argtypes = [ctypes.c_void_p]
    library.uniray_metal_last_error.restype = ctypes.c_char_p

    assert library.uniray_metal_abi_version() == 0x000100
    assert not library.uniray_metal_create(1, 1, None)
    assert b"shader source is null" in library.uniray_metal_last_error(None)
    context = library.uniray_metal_create(1, 1, shader_source().encode("utf-8"))
    try:
        assert context, library.uniray_metal_last_error(None).decode()
    finally:
        if context:
            library.uniray_metal_destroy(context)


def test_core_has_no_torch_or_pybind_dependency() -> None:
    core = Path(__file__).parents[1] / "src" / "uniray" / "_native" / "metal" / "core.mm"
    source = core.read_text(encoding="utf-8")
    assert "torch/extension.h" not in source
    assert "pybind11" not in source
    assert '#include "core.h"' in source

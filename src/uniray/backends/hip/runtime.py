"""HIPRTC compilation and stream-aware HIP module launches without a C++ ABI dependency."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from unisim.errors import OptionalDependencyError

_ROOT = Path(__file__).resolve().parents[2] / "_native"


def _library(name: str) -> ct.CDLL:
    filename = f"lib{name}.so"
    bundled = Path(torch.__file__).parent / "lib" / filename
    try:
        return ct.CDLL(str(bundled) if bundled.exists() else filename)
    except OSError as exc:
        raise OptionalDependencyError(f"HIP backend requires {filename}: {exc}") from exc


def _check(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"{operation} failed with HIP status {status}")


@lru_cache(maxsize=None)
def compile_code(arch: str) -> bytes:
    rtc = _library("hiprtc")
    headers = {
        b"runtime.h": (_ROOT / "hip/runtime.h").read_bytes(),
        b"uniray/geometry.h": (_ROOT / "include/uniray/geometry.h").read_bytes(),
    }
    source = (_ROOT / "hip/kernels.hip").read_bytes()
    program = ct.c_void_p()
    strings = ct.c_char_p * len(headers)
    _check(
        rtc.hiprtcCreateProgram(
            ct.byref(program),
            source,
            b"kernels.hip",
            len(headers),
            strings(*headers.values()),
            strings(*headers),
        ),
        "hiprtcCreateProgram",
    )
    try:
        options = (ct.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"-std=c++17")
        status = rtc.hiprtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if status:
            rtc.hiprtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            rtc.hiprtcGetProgramLog(program, log)
            raise RuntimeError(
                f"HIPRTC compilation failed for {arch}: {log.value.decode(errors='replace')}"
            )
        _check(rtc.hiprtcGetCodeSize(program, ct.byref(size)), "hiprtcGetCodeSize")
        code = ct.create_string_buffer(size.value)
        _check(rtc.hiprtcGetCode(program, code), "hiprtcGetCode")
        return code.raw
    finally:
        rtc.hiprtcDestroyProgram(ct.byref(program))


class Module:
    def __init__(self, index: int):
        self.index = index
        self.hip = _library("amdhip64")
        self.functions: dict[str, ct.c_void_p] = {}
        self.handle = ct.c_void_p()
        with torch.cuda.device(index):
            arch = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
            code = compile_code(arch)
            _check(self.hip.hipModuleLoadData(ct.byref(self.handle), code), "hipModuleLoadData")

    def launch(self, name: str, count: int, *args: Any, block: int = 128) -> None:
        if not count:
            return
        if count > 0xFFFFFFFF:
            raise ValueError(f"{name} exceeds the HIP launch index range")
        with torch.cuda.device(self.index):
            stream = torch.cuda.current_stream(self.index)
            if name not in self.functions:
                fn = ct.c_void_p()
                _check(
                    self.hip.hipModuleGetFunction(ct.byref(fn), self.handle, name.encode()), name
                )
                self.functions[name] = fn
            # The driver copies each argument from its host address before returning.
            values: list[Any] = []
            for arg in (*args, count):
                if isinstance(arg, torch.Tensor):
                    arg.record_stream(stream)
                    values.append(ct.c_void_p(arg.data_ptr()))
                elif isinstance(arg, int):
                    values.append(ct.c_uint(arg))
                else:
                    values.append(arg)
            pointers = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
            _check(
                self.hip.hipModuleLaunchKernel(
                    self.functions[name],
                    (count + block - 1) // block,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    ct.c_void_p(stream.cuda_stream),
                    pointers,
                    None,
                ),
                name,
            )

    def close(self) -> None:
        if self.handle.value:
            with torch.cuda.device(self.index):
                _check(self.hip.hipModuleUnload(self.handle), "hipModuleUnload")
                self.handle = ct.c_void_p()

    def clear(self, tensor: torch.Tensor) -> None:
        with torch.cuda.device(self.index):
            stream = torch.cuda.current_stream(self.index)
            tensor.record_stream(stream)
            _check(
                self.hip.hipMemsetAsync(
                    ct.c_void_p(tensor.data_ptr()),
                    0,
                    ct.c_size_t(tensor.numel() * tensor.element_size()),
                    ct.c_void_p(stream.cuda_stream),
                ),
                "hipMemsetAsync",
            )

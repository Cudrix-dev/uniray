"""Lazy OptiX SDK source build and a thin Torch CUDA stream adapter."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from unisim.errors import BackendError, OptionalDependencyError

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_NATIVE_ROOT = _PACKAGE_ROOT / "_native" / "optix"
_PREBUILT_DIR = _PACKAGE_ROOT / "_bin" / "optix"
_CORE_NAME = "libuniray_optix.so"
_PTX_NAME = "programs.ptx"
_CACHE_NAME = "optix"
_LOAD_INFO: dict[str, Any] = {}


class _Bytes(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_size_t)]


class _Scene(ctypes.Structure):
    _fields_ = [
        *(
            (name, _Bytes)
            for name in (
                "geom_types",
                "geom_sizes",
                "geom_mesh_ids",
                "geom_body_ids",
                "geom_local_pos",
                "geom_local_quat",
                "mesh_points",
                "mesh_triangles",
                "mesh_triangle_offsets",
                "mesh_triangle_counts",
            )
        ),
        ("num_bodies", ctypes.c_uint32),
        ("num_geoms", ctypes.c_uint32),
        ("num_meshes", ctypes.c_uint32),
    ]


class _PoseUpdate(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_void_p),
        ("quat", ctypes.c_void_p),
        ("pos_stride0", ctypes.c_uint64),
        ("pos_stride1", ctypes.c_uint64),
        ("quat_stride0", ctypes.c_uint64),
        ("quat_stride1", ctypes.c_uint64),
    ]


class _GeometryUpdate(ctypes.Structure):
    _fields_ = [
        ("sizes", ctypes.c_void_p),
        ("local_pos", ctypes.c_void_p),
        ("local_quat", ctypes.c_void_p),
        ("enabled", ctypes.c_void_p),
        ("mesh_ids", ctypes.c_void_p),
        ("sizes_stride0", ctypes.c_uint64),
        ("sizes_stride1", ctypes.c_uint64),
        ("pos_stride0", ctypes.c_uint64),
        ("pos_stride1", ctypes.c_uint64),
        ("quat_stride0", ctypes.c_uint64),
        ("quat_stride1", ctypes.c_uint64),
    ]


class _TraceRequest(ctypes.Structure):
    _fields_ = [
        ("origins", ctypes.c_void_p),
        ("directions", ctypes.c_void_p),
        ("env_ids", ctypes.c_void_p),
        ("distances", ctypes.c_void_p),
        ("hits", ctypes.c_void_p),
        ("hit_geoms", ctypes.c_void_p),
        ("hit_points", ctypes.c_void_p),
        ("normals", ctypes.c_void_p),
        ("body_ids", ctypes.c_void_p),
        ("filter_index", ctypes.c_uint64),
        ("rows", ctypes.c_uint32),
        ("min_distance", ctypes.c_float),
        ("max_distance", ctypes.c_float),
        ("shared_rays", ctypes.c_uint32),
        ("write_hit_point", ctypes.c_uint32),
        ("write_normal", ctypes.c_uint32),
        ("write_body_id", ctypes.c_uint32),
        ("all_envs", ctypes.c_uint32),
    ]


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


def optix_available() -> bool:
    try:
        import torch

        return sys.platform == "linux" and bool(torch.cuda.is_available())
    except ImportError:
        return False


def native_source_hash() -> str:
    digest = hashlib.sha256()
    files = sorted(
        path for path in _NATIVE_ROOT.rglob("*") if path.is_file() and path.suffix in (".h", ".cu")
    )
    common = _NATIVE_ROOT.parent / "include" / "uniray" / "geometry.h"
    files.append(common)
    for path in files:
        digest.update(path.relative_to(_NATIVE_ROOT.parent).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_prebuilt_manifest() -> tuple[dict[str, Any] | None, str]:
    path = _PREBUILT_DIR / "manifest.json"
    if not path.is_file():
        return None, "no prebuilt manifest is installed"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, f"invalid prebuilt manifest: {error}"
    if not isinstance(manifest, dict):
        return None, "invalid prebuilt manifest: expected a JSON object"
    return manifest, ""


def _prebuilt_compatibility(manifest: dict[str, Any] | None) -> str:
    if manifest is None:
        return "no prebuilt OptiX core is installed"
    expected = {
        "format_version": 1,
        "platform": "linux",
        "architecture": platform.machine(),
        "source_hash": native_source_hash(),
        "core_library": _CORE_NAME,
        "ptx": _PTX_NAME,
    }
    mismatches = [
        f"{key}: installed {manifest.get(key)!r}, required {value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if mismatches:
        return "; ".join(mismatches)
    missing = [name for name in (_CORE_NAME, _PTX_NAME) if not (_PREBUILT_DIR / name).is_file()]
    return f"prebuilt files are missing: {missing}" if missing else ""


def native_diagnostics() -> dict[str, Any]:
    """Return install diagnostics without compiling or initializing OptiX."""
    manifest, manifest_error = _read_prebuilt_manifest()
    compatibility = _prebuilt_compatibility(manifest)
    torch_version = None
    cuda_available = False
    torch_error = ""
    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
    except (ImportError, AttributeError) as error:
        torch_error = str(error)
    return {
        "platform": sys.platform,
        "architecture": platform.machine(),
        "torch_version": torch_version,
        "torch_error": torch_error,
        "cuda_available": cuda_available,
        "source_hash": native_source_hash(),
        "prebuilt_directory": str(_PREBUILT_DIR),
        "prebuilt_manifest": manifest,
        "prebuilt_manifest_error": manifest_error,
        "prebuilt_compatibility": compatibility,
        "prebuilt_compatible": not compatibility,
        "cache_directory": str(_cache_root()),
        "require_prebuilt": _env_enabled("UNIRAY_REQUIRE_PREBUILT"),
        "force_jit": _env_enabled("UNIRAY_FORCE_JIT"),
        "loaded": dict(_LOAD_INFO),
    }


def _cache_root() -> Path:
    override = os.environ.get("UNIRAY_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache") / "uniray"


def ensure_optix_core(
    build_directory: Path,
    *,
    rebuild: bool = False,
    architecture: str = "sm_75",
    architectures: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Compile the PTX programs and ABI-independent shared core once."""
    import fcntl

    compiler = shutil.which("nvcc")
    if compiler is None:
        raise OptionalDependencyError("the uniray OptiX backend requires the CUDA nvcc compiler")
    build_directory.mkdir(parents=True, exist_ok=True)
    library = build_directory / "libuniray_optix.so"
    ptx = build_directory / "programs.ptx"
    lock_path = build_directory / ".optix.lock"
    includes = [
        f"-I{_NATIVE_ROOT / 'include'}",
        f"-I{_NATIVE_ROOT.parent / 'include'}",
        f"-I{_NATIVE_ROOT}",
    ]
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if library.is_file() and ptx.is_file() and not rebuild:
            return library, ptx
        temporary_ptx = build_directory / f".programs.{os.getpid()}.ptx"
        temporary_library = build_directory / f".libuniray_optix.{os.getpid()}.so"
        if architectures is None:
            architecture_flags = [f"-arch={architecture}"]
        else:
            architecture_flags = []
            for target in architectures:
                compute = (
                    target
                    if target.startswith("compute_")
                    else f"compute_{target.removeprefix('sm_')}"
                )
                architecture_flags.extend(("-gencode", f"arch={compute},code={target}"))
        commands = [
            [
                compiler,
                "-ptx",
                "-std=c++17",
                "-arch=compute_75",
                *includes,
                str(_NATIVE_ROOT / "programs.cu"),
                "-o",
                str(temporary_ptx),
            ],
            [
                compiler,
                "-shared",
                "-std=c++17",
                "-O3",
                *architecture_flags,
                "-Xcompiler",
                "-fPIC",
                *includes,
                str(_NATIVE_ROOT / "core.cu"),
                "-o",
                str(temporary_library),
                "-lcuda",
            ],
        ]
        try:
            for command in commands:
                subprocess.run(
                    command,
                    check=True,
                    capture_output=not _env_enabled("UNIRAY_NATIVE_VERBOSE"),
                    text=True,
                )
            temporary_ptx.replace(ptx)
            temporary_library.replace(library)
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or error.stdout or str(error)).strip()
            raise BackendError(f"failed to compile the uniray OptiX backend: {detail}") from error
        finally:
            temporary_ptx.unlink(missing_ok=True)
            temporary_library.unlink(missing_ok=True)
    return library, ptx


def _configure_library(library: ctypes.CDLL) -> None:
    library.uniray_optix_abi_version.argtypes = []
    library.uniray_optix_abi_version.restype = ctypes.c_uint32
    library.uniray_optix_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    library.uniray_optix_create.restype = ctypes.c_void_p
    library.uniray_optix_destroy.argtypes = [ctypes.c_void_p]
    library.uniray_optix_destroy.restype = None
    library.uniray_optix_last_error.argtypes = [ctypes.c_void_p]
    library.uniray_optix_last_error.restype = ctypes.c_char_p
    library.uniray_optix_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Scene),
        ctypes.c_void_p,
    ]
    library.uniray_optix_materialize.restype = ctypes.c_int
    library.uniray_optix_upload_filter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    library.uniray_optix_upload_filter.restype = ctypes.c_int64
    library.uniray_optix_update_pose.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PoseUpdate),
        ctypes.c_void_p,
    ]
    library.uniray_optix_update_pose.restype = ctypes.c_int
    library.uniray_optix_update_geometry.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_GeometryUpdate),
        ctypes.c_void_p,
    ]
    library.uniray_optix_update_geometry.restype = ctypes.c_int
    library.uniray_optix_trace.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_TraceRequest),
        ctypes.c_void_p,
    ]
    library.uniray_optix_trace.restype = ctypes.c_int
    library.uniray_optix_synchronize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.uniray_optix_synchronize.restype = ctypes.c_int
    library.uniray_optix_take_validation_error.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.uniray_optix_take_validation_error.restype = ctypes.c_int


class OptixLibrary:
    def __init__(self, library_path: Path, ptx_path: Path) -> None:
        self.path = library_path
        self.ptx_path = ptx_path
        self._library = ctypes.CDLL(str(library_path))
        _configure_library(self._library)
        if self._library.uniray_optix_abi_version() != 0x000100:
            raise BackendError(f"unsupported OptiX core ABI in {library_path}")
        self._ptx = ptx_path.read_bytes()


class OptixContext:
    def __init__(self, num_envs: int, num_rays: int, device: int, library: OptixLibrary) -> None:
        import torch

        self.device = f"cuda:{device}"
        self._library = library._library
        self._handle = self._library.uniray_optix_create(num_envs, num_rays, device, library._ptx)
        if not self._handle:
            raise BackendError(self._error(None))
        self._torch = torch

    def _error(self, handle: int | None = None) -> str:
        value = self._library.uniray_optix_last_error(handle or self._handle)
        return value.decode("utf-8", errors="replace") if value else "unknown OptiX error"

    def _check(self, status: int) -> None:
        if status != 0:
            raise BackendError(self._error())

    def _stream(self) -> int:
        return int(self._torch.cuda.current_stream(self.device).cuda_stream)

    def materialize(self, *values: Any) -> None:
        *arrays, num_bodies, num_geoms, num_meshes = values
        scene = _Scene(
            *(_bytes(np.ascontiguousarray(value)) for value in arrays),
            num_bodies,
            num_geoms,
            num_meshes,
        )
        self._check(self._library.uniray_optix_materialize(self._handle, scene, self._stream()))

    def upload_filter(self, values: np.ndarray) -> int:
        index = self._library.uniray_optix_upload_filter(
            self._handle,
            values.ctypes.data,
            values.nbytes,
            self._stream(),
        )
        if index < 0:
            raise BackendError(self._error())
        return int(index)

    def update_pose(self, pos: Any, quat: Any, *strides: int) -> None:
        update = _PoseUpdate(pos.data_ptr(), quat.data_ptr(), *strides)
        self._check(self._library.uniray_optix_update_pose(self._handle, update, self._stream()))

    def update_geometry(
        self,
        sizes: Any,
        local_pos: Any,
        local_quat: Any,
        enabled: Any,
        mesh_ids: Any,
        *strides: int,
    ) -> None:
        update = _GeometryUpdate(
            sizes.data_ptr(),
            local_pos.data_ptr(),
            local_quat.data_ptr(),
            enabled.data_ptr(),
            mesh_ids.data_ptr(),
            *strides,
        )
        self._check(
            self._library.uniray_optix_update_geometry(self._handle, update, self._stream())
        )

    def trace(
        self,
        origins: Any,
        directions: Any,
        env_ids: Any,
        distances: Any,
        hits: Any,
        hit_geoms: Any,
        hit_points: Any,
        normals: Any,
        body_ids: Any,
        rows: int,
        min_distance: float,
        max_distance: float,
        shared: bool,
        write_hit_point: bool,
        write_normal: bool,
        write_body_id: bool,
        filter_index: int,
        all_envs: bool,
    ) -> None:
        request = _TraceRequest(
            origins.data_ptr(),
            directions.data_ptr(),
            env_ids.data_ptr(),
            distances.data_ptr(),
            hits.data_ptr(),
            hit_geoms.data_ptr(),
            hit_points.data_ptr(),
            normals.data_ptr(),
            body_ids.data_ptr(),
            filter_index,
            rows,
            min_distance,
            max_distance,
            shared,
            write_hit_point,
            write_normal,
            write_body_id,
            all_envs,
        )
        self._check(self._library.uniray_optix_trace(self._handle, request, self._stream()))

    def synchronize(self) -> None:
        self._check(self._library.uniray_optix_synchronize(self._handle, self._stream()))

    def take_validation_error(self) -> bool:
        present = ctypes.c_uint32()
        self._check(
            self._library.uniray_optix_take_validation_error(
                self._handle, self._stream(), ctypes.byref(present)
            )
        )
        return bool(present.value)

    def close(self) -> None:
        if self._handle:
            self._library.uniray_optix_destroy(self._handle)
            self._handle = None


def _bytes(value: np.ndarray) -> _Bytes:
    return _Bytes(value.ctypes.data, value.nbytes)


def _load_native(
    device: int = 0, *, force_jit: bool = False, rebuild: bool = False
) -> OptixLibrary:
    try:
        import torch
    except ImportError as error:
        raise OptionalDependencyError(
            "ray caster backend 'optix' requires PyTorch with CUDA support"
        ) from error
    if sys.platform != "linux" or not torch.cuda.is_available():
        raise OptionalDependencyError(
            "ray caster backend 'optix' requires an available CUDA device on Linux"
        )
    require_prebuilt = _env_enabled("UNIRAY_REQUIRE_PREBUILT")
    force_jit = force_jit or _env_enabled("UNIRAY_FORCE_JIT")
    if require_prebuilt and force_jit:
        raise BackendError("UNIRAY_REQUIRE_PREBUILT and UNIRAY_FORCE_JIT cannot both be enabled")
    source_hash = native_source_hash()
    manifest, manifest_error = _read_prebuilt_manifest()
    incompatibility = _prebuilt_compatibility(manifest)
    if not force_jit:
        if not incompatibility:
            try:
                library = OptixLibrary(_PREBUILT_DIR / _CORE_NAME, _PREBUILT_DIR / _PTX_NAME)
            except Exception as error:
                if require_prebuilt:
                    raise BackendError(
                        f"failed to load the prebuilt OptiX core: {error}"
                    ) from error
            else:
                _LOAD_INFO.update(
                    source="prebuilt",
                    path=str(library.path),
                    ptx_path=str(library.ptx_path),
                    source_hash=source_hash,
                )
                return library
        if require_prebuilt:
            detail = manifest_error or incompatibility
            raise BackendError(
                "UNIRAY_REQUIRE_PREBUILT=1 but no compatible prebuilt OptiX core is "
                f"available: {detail}"
            )

    compiler = shutil.which("nvcc")
    version = subprocess.check_output([compiler, "--version"], text=True) if compiler else "no nvcc"
    major, minor = torch.cuda.get_device_capability(device)
    architecture = f"sm_{major}{minor}"
    fingerprint = hashlib.sha256(f"{version}\n{architecture}".encode("utf-8")).hexdigest()[:12]
    build_directory = _cache_root() / _CACHE_NAME / f"{source_hash[:16]}-{fingerprint}"
    library_path, ptx_path = ensure_optix_core(
        build_directory, rebuild=rebuild, architecture=architecture
    )
    library = OptixLibrary(library_path, ptx_path)
    _LOAD_INFO.update(
        source="jit",
        path=str(library.path),
        ptx_path=str(library.ptx_path),
        build_directory=str(build_directory),
        source_hash=source_hash,
        gpu_architecture=architecture,
    )
    return library


def load_native(device: int = 0) -> OptixLibrary:
    return _load_native(device)


__all__ = [
    "OptixContext",
    "OptixLibrary",
    "ensure_optix_core",
    "load_native",
    "native_diagnostics",
    "native_source_hash",
    "optix_available",
]

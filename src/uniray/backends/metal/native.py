"""Lazy native Metal extension loading with prebuilt and source-build paths."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from unisim.errors import BackendError, OptionalDependencyError

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_NATIVE_ROOT = _PACKAGE_ROOT / "_native"
_PREBUILT_DIR = _PACKAGE_ROOT / "_bin" / "metal"
_MODULE_NAME = "uniray_metal_native"
_CORE_NAME = "libuniray_metal.dylib"
_LOAD_INFO: dict[str, Any] = {}


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


def metal_available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except (ImportError, AttributeError):
        return False


def native_source_hash() -> str:
    """Hash every source that can change the native extension or its shaders."""
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in _NATIVE_ROOT.rglob("*")
        if path.is_file() and path.suffix in (".h", ".metal", ".mm")
    )
    if not files:
        raise BackendError(f"uniray Metal native sources are missing from {_NATIVE_ROOT}")
    for path in files:
        digest.update(path.relative_to(_NATIVE_ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def shader_source() -> str:
    """Load the packaged shader and inline its one shared host/device header."""
    kernels = _NATIVE_ROOT / "metal" / "kernels.metal"
    common = _NATIVE_ROOT / "include" / "uniray" / "geometry.h"
    try:
        return kernels.read_text(encoding="utf-8").replace(
            '#include "uniray/geometry.h"', common.read_text(encoding="utf-8")
        )
    except OSError as error:
        raise BackendError(f"uniray Metal shader resources are incomplete: {error}") from error


def _cache_root() -> Path:
    override = os.environ.get("UNIRAY_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "uniray"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache") / "uniray"


def _toolchain_fingerprint() -> str:
    compiler = shutil.which("clang++")
    try:
        version = (
            subprocess.check_output([compiler, "--version"], text=True, stderr=subprocess.STDOUT)
            if compiler
            else "clang++ unavailable"
        )
    except (OSError, subprocess.CalledProcessError) as error:
        version = f"clang++ probe failed: {error}"
    payload = "\n".join(
        (
            version,
            platform.platform(),
            os.environ.get("MACOSX_DEPLOYMENT_TARGET", "SDK default"),
            "-ObjC++ -std=c++20 -fobjc-arc -O3 -dynamiclib -fPIC -fvisibility=hidden",
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _build_directory(torch_version: str, source_hash: str) -> Path:
    legacy_override = os.environ.get("UNIRAY_BUILD_DIR")
    if legacy_override:
        return Path(legacy_override).expanduser().resolve()
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", torch_version)
    toolchain = _toolchain_fingerprint()
    return (
        _cache_root()
        / "torch-extensions"
        / f"{platform.machine()}-{python_tag}-torch{torch_tag}-{source_hash[:16]}-{toolchain}"
    )


def _python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _read_prebuilt_manifest() -> tuple[dict[str, Any] | None, str]:
    manifest_path = _PREBUILT_DIR / "manifest.json"
    if not manifest_path.is_file():
        return None, "no prebuilt manifest is installed"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, f"invalid prebuilt manifest: {error}"
    if not isinstance(manifest, dict):
        return None, "invalid prebuilt manifest: expected a JSON object"
    return manifest, ""


def _prebuilt_compatibility(manifest: dict[str, Any] | None, torch_version: str) -> str:
    if manifest is None:
        return "no prebuilt extension is installed"
    expected = {
        "format_version": 2,
        "python_tag": _python_tag(),
        "torch_version": torch_version,
        "platform": "darwin",
        "architecture": platform.machine(),
        "source_hash": native_source_hash(),
    }
    mismatches = [
        f"{key}: installed {manifest.get(key)!r}, required {value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if mismatches:
        return "; ".join(mismatches)
    extension = manifest.get("extension")
    if not isinstance(extension, str) or Path(extension).name != extension:
        return "invalid prebuilt extension filename"
    if not (_PREBUILT_DIR / extension).is_file():
        return f"prebuilt extension is missing: {extension}"
    core_library = manifest.get("core_library")
    if core_library != _CORE_NAME:
        return f"invalid prebuilt core library filename: {core_library!r}"
    if not (_PREBUILT_DIR / _CORE_NAME).is_file():
        return f"prebuilt core library is missing: {_CORE_NAME}"
    return ""


def native_diagnostics() -> dict[str, Any]:
    """Return install diagnostics without compiling or initializing Metal."""
    torch_version: str | None = None
    mps_available = False
    torch_error = ""
    try:
        import torch

        torch_version = str(torch.__version__)
        mps_available = bool(torch.backends.mps.is_available())
    except (ImportError, AttributeError) as error:
        torch_error = str(error)
    manifest, manifest_error = _read_prebuilt_manifest()
    compatibility = (
        _prebuilt_compatibility(manifest, torch_version)
        if torch_version is not None
        else "PyTorch is unavailable"
    )
    return {
        "platform": sys.platform,
        "system": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "python_tag": _python_tag(),
        "torch_version": torch_version,
        "torch_error": torch_error,
        "mps_available": mps_available,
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


def _attach_shader(module: Any) -> Any:
    module.__uniray_shader_source__ = shader_source()
    return module


def ensure_metal_core(build_directory: Path, *, rebuild: bool = False) -> Path:
    """Build the ABI-independent core atomically with a cross-process lock."""
    import fcntl

    build_directory.mkdir(parents=True, exist_ok=True)
    output = build_directory / _CORE_NAME
    lock_path = build_directory / ".metal-core.lock"
    compiler = shutil.which("clang++")
    if compiler is None:
        raise BackendError("clang++ is required to build the uniray Metal core library")
    source = _NATIVE_ROOT / "metal" / "core.mm"
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if output.is_file() and not rebuild:
            return output
        temporary = build_directory / f".{_CORE_NAME}.{os.getpid()}.tmp"
        command = [
            compiler,
            "-ObjC++",
            "-std=c++20",
            "-O3",
            "-fobjc-arc",
            "-fPIC",
            "-fvisibility=hidden",
            "-dynamiclib",
            str(source),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-install_name",
            f"@rpath/{_CORE_NAME}",
            "-o",
            str(temporary),
        ]
        deployment_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if deployment_target:
            command[1:1] = [f"-mmacosx-version-min={deployment_target}"]
        try:
            subprocess.run(command, check=True)
            temporary.replace(output)
        except subprocess.CalledProcessError as error:
            raise BackendError(f"failed to compile the uniray Metal core: {error}") from error
        finally:
            temporary.unlink(missing_ok=True)
    return output


def _load_prebuilt(extension: Path, core_library: Path) -> Any:
    # Importing torch first loads libtorch and its dependent dynamic libraries.
    import torch  # noqa: F401

    core_handle = ctypes.CDLL(str(core_library), mode=ctypes.RTLD_GLOBAL)
    core_handle.uniray_metal_abi_version.restype = ctypes.c_uint32
    if core_handle.uniray_metal_abi_version() != 0x000100:
        raise ImportError(f"unsupported Metal core ABI in {core_library}")
    loader = importlib.machinery.ExtensionFileLoader(_MODULE_NAME, str(extension))
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, extension, loader=loader)
    if spec is None:
        raise ImportError(f"could not create an import specification for {extension}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    try:
        loader.exec_module(module)
    except Exception:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    # Keep the explicit dlopen reference alive for the lifetime of the adapter.
    setattr(module, "__uniray_metal_core_handle__", core_handle)
    return module


def _load_native(*, force_jit: bool = False, rebuild: bool = False) -> Any:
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

    torch_version = str(torch.__version__)
    source_hash = native_source_hash()
    manifest, manifest_error = _read_prebuilt_manifest()
    incompatibility = _prebuilt_compatibility(manifest, torch_version)
    require_prebuilt = _env_enabled("UNIRAY_REQUIRE_PREBUILT")
    force_jit = force_jit or _env_enabled("UNIRAY_FORCE_JIT")
    if require_prebuilt and force_jit:
        raise BackendError("UNIRAY_REQUIRE_PREBUILT and UNIRAY_FORCE_JIT cannot both be enabled")

    if not force_jit:
        if not incompatibility:
            assert manifest is not None
            extension = _PREBUILT_DIR / str(manifest["extension"])
            core_library = _PREBUILT_DIR / _CORE_NAME
            try:
                module = _attach_shader(_load_prebuilt(extension, core_library))
            except Exception as error:
                if require_prebuilt:
                    raise BackendError(
                        f"failed to load the prebuilt uniray Metal extension {extension}: {error}"
                    ) from error
            else:
                _LOAD_INFO.update(
                    source="prebuilt",
                    path=str(extension),
                    core_path=str(core_library),
                    torch_version=torch_version,
                    source_hash=source_hash,
                )
                return module
        if require_prebuilt:
            detail = manifest_error or incompatibility
            raise BackendError(
                "UNIRAY_REQUIRE_PREBUILT=1 but no compatible prebuilt Metal extension is "
                f"available: {detail}"
            )

    build_directory = _build_directory(torch_version, source_hash)
    if rebuild and build_directory.exists():
        shutil.rmtree(build_directory)
    build_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_cache_root() / "torch-extensions"))
    # Direct ``.venv/bin/python`` invocation does not necessarily activate the
    # environment; expose its bundled ninja executable to Torch's builder.
    executable_bin = str(Path(sys.executable).absolute().parent)
    os.environ["PATH"] = executable_bin + os.pathsep + os.environ.get("PATH", "")
    binding = _NATIVE_ROOT / "metal" / "binding.mm"
    try:
        core_library = ensure_metal_core(build_directory)
        module = load(
            name=_MODULE_NAME,
            sources=[str(binding)],
            extra_cflags=[
                "-ObjC++",
                "-std=c++20",
                "-fobjc-arc",
                f"-I{binding.parent}",
            ],
            extra_ldflags=[
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                f"-L{build_directory}",
                "-luniray_metal",
                "-Wl,-rpath,@loader_path",
            ],
            build_directory=str(build_directory),
            verbose=_env_enabled("UNIRAY_NATIVE_VERBOSE"),
        )
        _attach_shader(module)
    except Exception as error:
        raise BackendError(
            "failed to build the uniray Metal native extension. Install a matching "
            "macOS wheel for an Xcode-free install, or install Xcode command-line "
            f"tools for the source fallback. Compiler diagnostic: {error}"
        ) from error
    _LOAD_INFO.update(
        source="jit",
        path=str(getattr(module, "__file__", build_directory)),
        core_path=str(core_library),
        build_directory=str(build_directory),
        torch_version=torch_version,
        source_hash=source_hash,
    )
    return module


@lru_cache(maxsize=1)
def load_native() -> Any:
    """Load a compatible packaged extension, or build the source fallback once."""
    return _load_native()


__all__ = [
    "ensure_metal_core",
    "load_native",
    "metal_available",
    "native_diagnostics",
    "native_source_hash",
]

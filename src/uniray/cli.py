"""Command-line diagnostics and native backend installation checks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from unisim.errors import BackendError, OptionalDependencyError

import uniray


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _hip_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False, "rocm": None}
    available = bool(torch.version.hip and torch.cuda.is_available())
    return {
        "available": available,
        "rocm": torch.version.hip,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if available
        else [],
    }


def _info() -> int:
    from uniray.backends.metal.native import native_diagnostics as metal_diagnostics
    from uniray.backends.optix.native import native_diagnostics as optix_diagnostics

    _print_json(
        {
            "uniray_version": uniray.__version__,
            "metal": metal_diagnostics(),
            "hip": _hip_info(),
            "optix": optix_diagnostics(),
        }
    )
    return 0


def _compile(*, backend: str, force_jit: bool, rebuild: bool) -> int:
    if backend == "hip":
        caster = uniray.create_ray_caster(backend="hip")
        caster.close()
        _print_json({"status": "ready", "backend": backend})
        return 0
    if backend == "optix":
        from uniray.backends.optix.native import _LOAD_INFO, _load_native

        library = _load_native(force_jit=force_jit, rebuild=rebuild)
        _print_json(
            {"status": "ready", "backend": "optix", "path": str(library.path), **_LOAD_INFO}
        )
        return 0
    from uniray.backends.metal.native import _LOAD_INFO
    from uniray.backends.metal.native import _load_native as load_metal

    module = load_metal(force_jit=force_jit, rebuild=rebuild)
    _print_json(
        {
            "status": "ready",
            "module": str(getattr(module, "__file__", "uniray_metal_native")),
            **_LOAD_INFO,
        }
    )
    return 0


def _smoke_test(*, backend: str) -> int:
    if backend in ("hip", "optix"):
        return _smoke_gpu(backend)
    import numpy as np
    import torch
    from unisim import PoseTensorView, RayCollisionDescription, RaySceneDescription

    from uniray.backends.metal import MetalRayCaster
    from uniray.backends.metal.native import _LOAD_INFO

    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("plane",),
        geom_sizes=np.zeros((1, 3), dtype=np.float64),
        geom_local_pos=np.zeros((1, 3), dtype=np.float64),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        geom_body_ids=np.array([0], dtype=np.intp),
        body_names=("world",),
    )
    collision = RayCollisionDescription(scene=scene)
    caster = MetalRayCaster(num_envs=1, num_rays=1, collision=collision, device="mps")
    try:
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        caster.update_pose_tensor(
            PoseTensorView(
                scene.body_names,
                torch.zeros((1, 1, 3), dtype=torch.float32, device="mps"),
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="mps"),
            )
        )
        result = caster.trace_tensor(
            torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device="mps"),
            torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device="mps"),
            max_distance=4.0,
        )
        torch.mps.synchronize()
        if not result.hit.item() or abs(float(result.distance.item()) - 2.0) > 1.0e-5:
            raise RuntimeError("Metal smoke test returned an incorrect plane intersection")
    finally:
        caster.close()
    _print_json({"status": "passed", "backend": "metal", **_LOAD_INFO})
    return 0


def _smoke_gpu(backend: str) -> int:
    import numpy as np
    import torch
    from unisim import PoseTensorView, RayCollisionDescription, RaySceneDescription

    info = {}
    if backend == "optix":
        from uniray.backends.optix.native import _LOAD_INFO

        info = _LOAD_INFO

    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("plane",),
        geom_sizes=np.zeros((1, 3), dtype=np.float64),
        geom_local_pos=np.zeros((1, 3), dtype=np.float64),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        geom_body_ids=np.array([0], dtype=np.intp),
        body_names=("world",),
    )
    collision = RayCollisionDescription(scene=scene)
    caster = uniray.create_ray_caster(
        backend=backend, num_envs=1, num_rays=1, collision=collision, device="cuda:0"
    )
    try:
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        caster.update_pose_tensor(
            PoseTensorView(
                scene.body_names,
                torch.tensor([[[0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda"),
                torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda"),
            )
        )
        result = caster.trace_tensor(
            torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device="cuda"),
            torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device="cuda"),
            max_distance=4.0,
        )
        torch.cuda.synchronize()
        if not result.hit.item() or abs(float(result.distance.item()) - 2.0) > 1.0e-5:
            raise RuntimeError(f"{backend} smoke test returned an incorrect plane intersection")
    finally:
        caster.close()
    _print_json({"status": "passed", "backend": backend, **info})
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uniray", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show backend and installation diagnostics")
    compile_parser = subparsers.add_parser("compile", help="load or build a native backend")
    compile_parser.add_argument(
        "--backend",
        choices=("metal", "optix", "hip"),
        default="metal",
        help="native backend to load",
    )
    compile_parser.add_argument("--jit", action="store_true", help="ignore a packaged extension")
    compile_parser.add_argument(
        "--rebuild", action="store_true", help="remove the matching JIT cache before building"
    )
    smoke_parser = subparsers.add_parser(
        "smoke-test", help="run a real native ray-tracing smoke test"
    )
    smoke_parser.add_argument(
        "--backend", choices=("metal", "optix", "hip"), default="metal", help="backend to exercise"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            return _info()
        if args.command == "compile":
            return _compile(backend=args.backend, force_jit=args.jit, rebuild=args.rebuild)
        if args.command == "smoke-test":
            return _smoke_test(backend=args.backend)
    except (BackendError, OptionalDependencyError, OSError, RuntimeError) as error:
        print(f"uniray: {error}", file=sys.stderr)
        return 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line diagnostics and native Metal installation checks."""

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


def _info() -> int:
    from uniray.backends.metal.native import native_diagnostics

    _print_json({"uniray_version": uniray.__version__, "metal": native_diagnostics()})
    return 0


def _compile(*, force_jit: bool, rebuild: bool) -> int:
    from uniray.backends.metal.native import _LOAD_INFO, _load_native

    module = _load_native(force_jit=force_jit, rebuild=rebuild)
    _print_json(
        {
            "status": "ready",
            "module": str(getattr(module, "__file__", "uniray_metal_native")),
            **_LOAD_INFO,
        }
    )
    return 0


def _smoke_test() -> int:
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uniray", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show backend and installation diagnostics")
    compile_parser = subparsers.add_parser("compile", help="load or build the native Metal backend")
    compile_parser.add_argument("--jit", action="store_true", help="ignore a packaged extension")
    compile_parser.add_argument(
        "--rebuild", action="store_true", help="remove the matching JIT cache before building"
    )
    subparsers.add_parser("smoke-test", help="run a real Metal ray-tracing smoke test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            return _info()
        if args.command == "compile":
            return _compile(force_jit=args.jit, rebuild=args.rebuild)
        if args.command == "smoke-test":
            return _smoke_test()
    except (BackendError, OptionalDependencyError, OSError, RuntimeError) as error:
        print(f"uniray: {error}", file=sys.stderr)
        return 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

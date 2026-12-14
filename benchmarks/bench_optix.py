"""Compare uniray OptiX/Warp with mujoco-warp's OptiX ray pipeline.

Python 3.12 example (R590+ is required by warp-optix 0.3/OptiX 9.1):

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e . 'mujoco-warp[optix]~=4.1.0' torch
    .venv/bin/python benchmarks/bench_optix.py --profile standard
    .venv/bin/python benchmarks/bench_optix.py --profile densemesh --include-pose-update

Use --skip-mjwarp for a standalone uniray measurement. Correctness compares
identical MuJoCo poses and rays before timing. Timings are synchronization-scoped
end-to-end calls with persistent inputs/outputs; builds and warmup are excluded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp
from bench_vs_mjwarp import (
    MAX_DISTANCE,
    _build_dense_mesh_scene_xml,
    _build_scene_xml,
    _dense_mesh_rays,
    _MjwarpBench,
    _poses,
    _qpos_from_body_poses,
    _rays,
)
from unisim.perception.ray_query import PoseTensorView, RayTraceOutputs

import uniray
from uniray.backends.mjbatch import build_collision_description


class _UnirayBench:
    def __init__(
        self,
        mjm: mujoco.MjModel,
        num_envs: int,
        num_rays: int,
        backend: str,
    ) -> None:
        self.collision = build_collision_description(mjm)
        self.num_envs = num_envs
        self.caster = uniray.create_ray_caster(
            num_envs=num_envs,
            num_rays=num_rays,
            collision=self.collision,
            backend=backend,
            device="cuda:0",
        )
        self.caster.materialize(self.collision.scene)
        self.caster.bind_pose_layout(self.collision.scene.body_names)
        self.outputs = RayTraceOutputs(normal=True, geom_id=True)
        self.pose: PoseTensorView | None = None
        self.origins: torch.Tensor | None = None
        self.directions: torch.Tensor | None = None

    def set_inputs(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
        origins: np.ndarray,
        directions: np.ndarray,
    ) -> None:
        self.pose = PoseTensorView(
            self.collision.scene.body_names,
            torch.as_tensor(body_pos, dtype=torch.float32, device="cuda"),
            torch.as_tensor(body_quat, dtype=torch.float32, device="cuda"),
        )
        self.origins = torch.as_tensor(origins, dtype=torch.float32, device="cuda")
        self.directions = torch.as_tensor(directions, dtype=torch.float32, device="cuda")
        self.caster.update_pose_tensor(self.pose)

    def pose_update(self) -> None:
        assert self.pose is not None
        self.caster.update_pose_tensor(self.pose)

    def trace(self) -> Any:
        return self.caster.trace_tensor(
            self.origins,
            self.directions,
            MAX_DISTANCE,
            outputs=self.outputs,
        )

    def close(self) -> None:
        self.caster.close()


def _mean_ms(call: Any, iterations: int, synchronize: Any) -> tuple[float, float]:
    for _ in range(3):
        call()
    synchronize()
    samples = np.zeros(iterations, dtype=np.float64)
    for index in range(iterations):
        start = time.perf_counter()
        call()
        synchronize()
        samples[index] = time.perf_counter() - start
    return float(samples.mean() * 1e3), float(np.median(samples) * 1e3)


def _correctness(
    mjm: mujoco.MjModel,
    profile: str,
    backend: str,
    mjwarp_backend: str,
) -> dict[str, Any]:
    num_envs, num_rays = 8, 512
    rng = np.random.default_rng(7)
    body_pos, body_quat = _poses(rng, num_envs, mjm.nbody)
    ray_fn = _dense_mesh_rays if profile == "densemesh" else _rays
    origins, directions = ray_fn(rng, num_rays)
    uni = _UnirayBench(mjm, num_envs, num_rays, backend)
    mjw_bench = _MjwarpBench(mjm, num_envs, num_rays, "cuda:0", backend=mjwarp_backend)
    if mjw_bench.rc.backend != mjwarp_backend:
        raise RuntimeError(
            f"mujoco-warp requested {mjwarp_backend!r} but selected {mjw_bench.rc.backend!r}"
        )
    try:
        uni.set_inputs(body_pos, body_quat, origins, directions)
        uni_result = uni.trace()
        mjw_bench.set_inputs(
            _qpos_from_body_poses(body_pos, body_quat, mjm.nq), origins, directions
        )
        mjw_bench.pose_update(refit=True)
        mjw_bench.trace(use_bvh=True)
        mjw_bench.sync()
        torch.cuda.synchronize()
        uni_hit = uni_result.hit.cpu().numpy()
        uni_dist = uni_result.distance.cpu().numpy()
        uni_geom = uni_result.geom_id.cpu().numpy()
        mjw_dist = mjw_bench.dist_host.numpy()
        mjw_geom = mjw_bench.geomid_host.numpy()
        mjw_hit = (mjw_geom >= 0) & (mjw_dist < MAX_DISTANCE)
        agreed = uni_hit & mjw_hit & (uni_geom == mjw_geom)
        worst = float(np.max(np.abs(uni_dist[agreed] - mjw_dist[agreed]))) if agreed.any() else 0.0
        different_hit = uni_hit != mjw_hit
        different_common_geom = uni_hit & mjw_hit & (uni_geom != mjw_geom)
        plane_difference = (different_hit | different_common_geom) & (
            (uni_geom == 0) | (mjw_geom == 0)
        )
        report = {
            "rays": int(uni_hit.size),
            "hit_mask_mismatches": int(np.count_nonzero(different_hit)),
            "geom_id_mismatches_on_common_hits": int(np.count_nonzero(different_common_geom)),
            "known_single_sided_plane_differences": int(np.count_nonzero(plane_difference)),
            "unexplained_mismatches": int(
                np.count_nonzero((different_hit | different_common_geom) & ~plane_difference)
            ),
            "max_abs_distance_error_on_agreed_hits": worst,
        }
        if report["unexplained_mismatches"]:
            indices = np.argwhere((different_hit | different_common_geom) & ~plane_difference)
            examples = [
                {
                    "env": int(env),
                    "ray": int(ray),
                    "uniray": [
                        bool(uni_hit[env, ray]),
                        int(uni_geom[env, ray]),
                        float(uni_dist[env, ray]),
                    ],
                    "mjwarp": [
                        bool(mjw_hit[env, ray]),
                        int(mjw_geom[env, ray]),
                        float(mjw_dist[env, ray]),
                    ],
                }
                for env, ray in indices[:10]
            ]
            raise AssertionError(f"correctness mismatch: {report}; examples: {examples}")
        if worst > 1.0e-3:
            raise AssertionError(f"distance mismatch: {report}")
        return report
    finally:
        uni.close()


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.mjwarp_backend == "optix" and not args.skip_mjwarp:
        import warp_optix  # noqa: F401
    xml_fn = _build_dense_mesh_scene_xml if args.profile == "densemesh" else _build_scene_xml
    mjm = mujoco.MjModel.from_xml_string(xml_fn())
    rng = np.random.default_rng(7)
    body_pos, body_quat = _poses(rng, args.num_envs, mjm.nbody)
    ray_fn = _dense_mesh_rays if args.profile == "densemesh" else _rays
    origins, directions = ray_fn(rng, args.num_rays)
    correctness = (
        _correctness(mjm, args.profile, args.backend, args.mjwarp_backend)
        if not args.skip_mjwarp
        else None
    )
    uni = _UnirayBench(mjm, args.num_envs, args.num_rays, args.backend)
    uni.set_inputs(body_pos, body_quat, origins, directions)

    def uni_call() -> None:
        if args.include_pose_update:
            uni.pose_update()
        uni.trace()

    mean_ms, median_ms = _mean_ms(uni_call, args.iters, torch.cuda.synchronize)
    result: dict[str, Any] = {
        "uniray_backend": args.backend,
        "profile": args.profile,
        "num_envs": args.num_envs,
        "num_rays": args.num_rays,
        "include_pose_update": args.include_pose_update,
        "iterations": args.iters,
        "gpu": torch.cuda.get_device_name(0),
        "uniray_mean_ms": mean_ms,
        "uniray_median_ms": median_ms,
        "uniray_million_rays_per_second": args.num_envs * args.num_rays / mean_ms / 1.0e3,
        "correctness": correctness,
        "versions": {
            "torch": torch.__version__,
            "warp": wp.__version__,
            "mujoco_warp": importlib.metadata.version("mujoco-warp"),
        },
    }
    if not args.skip_mjwarp:
        mjw_bench = _MjwarpBench(
            mjm, args.num_envs, args.num_rays, "cuda:0", backend=args.mjwarp_backend
        )
        if mjw_bench.rc.backend != args.mjwarp_backend:
            raise RuntimeError(
                f"mujoco-warp requested {args.mjwarp_backend!r} but selected "
                f"{mjw_bench.rc.backend!r}"
            )
        mjw_bench.set_inputs(
            _qpos_from_body_poses(body_pos, body_quat, mjm.nq), origins, directions
        )

        def mjw_call() -> None:
            if args.include_pose_update:
                mjw_bench.pose_update(refit=True)
            mjw_bench.kernel(use_bvh=True)

        mjw_mean, mjw_median = _mean_ms(
            mjw_call, args.iters, lambda: wp.synchronize_device("cuda:0")
        )
        result.update(
            mjwarp_backend=mjw_bench.rc.backend,
            mjwarp_mean_ms=mjw_mean,
            mjwarp_median_ms=mjw_median,
            mjwarp_million_rays_per_second=args.num_envs * args.num_rays / mjw_mean / 1.0e3,
            speedup_over_mjwarp=mjw_mean / mean_ms,
        )
        result["versions"]["warp_optix"] = importlib.metadata.version("warp-optix")
        result["versions"]["pyoptix"] = importlib.metadata.version("pyoptix")
    uni.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("standard", "densemesh"), default="standard")
    parser.add_argument("--backend", choices=("optix", "warp"), default="optix")
    parser.add_argument("--mjwarp-backend", choices=("optix", "warp"), default="optix")
    parser.add_argument("--skip-mjwarp", action="store_true")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-rays", type=int, default=512)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--include-pose-update", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if min(args.num_envs, args.num_rays, args.iters) <= 0:
        parser.error("batch sizes and iterations must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()

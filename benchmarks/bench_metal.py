"""Sync-scoped Metal/MPS ray-cast benchmark (no CUDA or MuJoCo required).

Example:
    uv run --extra metal python benchmarks/bench_metal.py --profile primitives
    uv run --extra metal python benchmarks/bench_metal.py --profile mesh --normal

Each sample includes Python dispatch and MPS completion. It is an end-to-end
caller-stream timing, not a pure Metal GPU-event kernel measurement. Native
extension compilation, materialization, BVH construction, output allocation,
and warmup are excluded.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

import numpy as np
import torch
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RaySceneDescription,
    RayTraceOutputs,
)

import uniray


def _primitive_collision() -> RayCollisionDescription:
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("plane", "sphere", "box", "cylinder", "capsule", "ellipsoid"),
        geom_sizes=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.35, 0.0, 0.0],
                [0.2, 0.2, 0.2],
                [0.12, 0.25, 0.0],
                [0.1, 0.3, 0.0],
                [0.2, 0.15, 0.1],
            ]
        ),
        geom_local_pos=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.35],
                [1.0, 0.0, 0.2],
                [0.0, 1.0, 0.25],
                [-1.0, 0.0, 0.3],
                [0.0, -1.0, 0.1],
            ]
        ),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)),
        geom_body_ids=np.zeros(6, dtype=np.intp),
        body_names=("world",),
    )
    return RayCollisionDescription(scene=scene)


def _uv_sphere(latitudes: int = 16, longitudes: int = 32) -> MeshDescription:
    points: list[tuple[float, float, float]] = []
    for latitude in range(latitudes + 1):
        theta = np.pi * latitude / latitudes
        for longitude in range(longitudes):
            phi = 2.0 * np.pi * longitude / longitudes
            points.append(
                (
                    0.5 * np.sin(theta) * np.cos(phi),
                    0.5 * np.sin(theta) * np.sin(phi),
                    0.5 * np.cos(theta) + 0.5,
                )
            )
    triangles: list[int] = []
    for latitude in range(latitudes):
        for longitude in range(longitudes):
            following = (longitude + 1) % longitudes
            a = latitude * longitudes + longitude
            b = latitude * longitudes + following
            c = (latitude + 1) * longitudes + longitude
            d = (latitude + 1) * longitudes + following
            triangles.extend((a, c, b, b, c, d))
    vertices = np.asarray(points, dtype=np.float32)
    faces = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    # Polar duplicated UV vertices produce zero-area triangles; the public
    # descriptor intentionally rejects them, so remove only those degenerates.
    triangle_points = vertices[faces]
    areas = np.linalg.norm(
        np.cross(
            triangle_points[:, 1] - triangle_points[:, 0],
            triangle_points[:, 2] - triangle_points[:, 0],
        ),
        axis=1,
    )
    return MeshDescription("sphere", vertices, faces[areas > 1.0e-12].reshape(-1))


def _mesh_collision() -> RayCollisionDescription:
    centers = ((0.0, 0.0, 0.0), (1.2, 0.0, 0.0), (-1.2, 0.0, 0.0), (0.0, 1.2, 0.0))
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("plane", "mesh", "mesh", "mesh", "mesh"),
        geom_sizes=np.zeros((5, 3)),
        geom_local_pos=np.array([(0.0, 0.0, 0.0), *centers]),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
        geom_body_ids=np.zeros(5, dtype=np.intp),
        body_names=("world",),
    )
    return RayCollisionDescription(
        scene=scene,
        meshes=(_uv_sphere(),),
        geom_mesh_ids=np.array([-1, 0, 0, 0, 0], dtype=np.intp),
    )


def _rays(count: int, device: str = "mps") -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(472)
    origins = np.zeros((count, 3), dtype=np.float32)
    origins[:, 0] = rng.uniform(-4.0, 4.0, count)
    origins[:, 1] = rng.uniform(-4.0, 4.0, count)
    origins[:, 2] = rng.uniform(2.0, 4.0, count)
    targets = rng.uniform(-1.0, 1.0, (count, 3)).astype(np.float32)
    targets[:, 2] = rng.uniform(0.0, 0.8, count)
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return torch.tensor(origins, device=device), torch.tensor(directions, device=device)


def run(args: argparse.Namespace) -> dict[str, Any]:
    collision = _primitive_collision() if args.profile == "primitives" else _mesh_collision()
    caster = uniray.create_ray_caster(
        num_envs=args.num_envs,
        num_rays=args.num_rays,
        collision=collision,
        device="mps",
    )
    caster.materialize(collision.scene)
    caster.bind_pose_layout(collision.scene.body_names)
    pos = torch.zeros((args.num_envs, 1, 3), device="mps")
    quat = torch.zeros((args.num_envs, 1, 4), device="mps")
    quat[..., 0] = 1.0
    pose = PoseTensorView(collision.scene.body_names, pos, quat)
    caster.update_pose_tensor(pose)
    origins, directions = _rays(args.num_rays)
    outputs = RayTraceOutputs(normal=args.normal)

    def call() -> Any:
        if args.include_pose_update:
            caster.update_pose_tensor(pose)
        return caster.trace_tensor(
            origins, directions, 10.0, min_distance=0.1, outputs=outputs
        )

    for _ in range(5):
        call()
    torch.mps.synchronize()
    samples = np.zeros(args.iters, dtype=np.float64)
    for index in range(args.iters):
        start = time.perf_counter()
        call()
        torch.mps.synchronize()
        samples[index] = time.perf_counter() - start
    result = call()
    torch.mps.synchronize()
    hit_fraction = float(result.hit.float().mean().item())
    caster.close()
    milliseconds = samples * 1.0e3
    mean_ms = float(milliseconds.mean())
    ray_count = args.num_envs * args.num_rays
    return {
        "backend": "metal",
        "profile": args.profile,
        "system": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "num_envs": args.num_envs,
        "num_rays": args.num_rays,
        "normal": args.normal,
        "include_pose_update": args.include_pose_update,
        "iterations": args.iters,
        "timing_boundary": "Python dispatch + MPS completion (sync-scoped e2e)",
        "mean_ms": mean_ms,
        "std_ms": float(milliseconds.std()),
        "min_ms": float(milliseconds.min()),
        "median_ms": float(np.median(milliseconds)),
        "million_rays_per_second": ray_count / mean_ms / 1.0e3,
        "hit_fraction": hit_fraction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("primitives", "mesh"), default="primitives")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-rays", type=int, default=512)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--normal", action="store_true")
    parser.add_argument("--include-pose-update", action="store_true")
    args = parser.parse_args()
    if args.num_envs <= 0 or args.num_rays <= 0 or args.iters <= 0:
        parser.error("batch sizes and iterations must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()

"""Compare two UniRay src trees in one ROCm process, using paired ABBA blocks."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from benchmarks.bench_metal import _mesh_collision, _primitive_collision, _rays
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RaySceneDescription,
    RayTraceOutputs,
)


def load_tree(path, name):
    spec = importlib.util.spec_from_file_location(name, path / "uniray" / "__init__.py")
    assert spec and spec.loader
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


def terrain():
    """A non-flat 64 x 64 grid, two triangles per cell."""
    coord = np.linspace(-4, 4, 65)
    x, y = np.meshgrid(coord, coord)
    z = 0.25 * np.sin(4 * x) * np.cos(2 * y)
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    cells = np.arange(x.size, dtype=np.int32).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
    faces = cells + np.array([0, 1, 66, 0, 66, 65], dtype=np.int32)
    scene = RaySceneDescription(
        num_bodies=1,
        body_names=("world",),
        geom_types=("mesh",),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
    )
    return RayCollisionDescription(
        scene=scene,
        meshes=(MeshDescription("grid", points, faces.reshape(-1)),),
        geom_mesh_ids=np.array([0], dtype=np.intp),
    )


def compare(packages, scene, args):
    mesh = not scene.startswith("primitive")
    collision = _mesh_collision() if mesh else _primitive_collision()
    if scene == "primitive-sparse":
        collision = RayCollisionDescription(
            scene=RaySceneDescription(
                num_bodies=1,
                body_names=("world",),
                geom_types=("capsule",) * 8,
                geom_sizes=np.tile([0.1, 0.3, 0.0], (8, 1)),
                geom_local_pos=np.arange(24).reshape(8, 3).astype(np.float64),
                geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (8, 1)),
                geom_body_ids=np.zeros(8, dtype=np.intp),
            )
        )
    if scene.startswith("terrain"):
        collision = terrain()
    n, r = args.envs, args.rays
    origins, directions = _rays(r, "cuda:0")
    if scene in ("grid", "primitive-grid"):
        index = np.arange(r)
        side = int(np.ceil(np.sqrt(r)))
        xy = np.stack([index % side, index // side], axis=1) * (3.6 / side) - 1.8
        origins = torch.tensor(np.c_[xy, np.full(r, 3)], dtype=torch.float32, device="cuda")
        directions = torch.tensor([[0.0, 0.0, -1.0]] * r, device="cuda")
    if scene in ("independent", "terrain-independent"):
        rng = np.random.default_rng(113)
        xyz = origins.cpu().numpy() + rng.uniform(-0.2, 0.2, (n, r, 3))
        origins = torch.tensor(xyz, dtype=torch.float32, device="cuda")
        directions = torch.tensor(np.tile(directions.cpu().numpy(), (n, 1, 1)), device="cuda")
    names = collision.scene.body_names
    poses = []
    for z in (0.0, 0.1):
        packet = np.zeros((n, 1, 7), np.float32)
        packet[:, 0, 2] = z
        packet[:, 0, 3] = 1
        if scene in ("varying", "primitive-varying"):
            packet[:, 0, 0] = np.random.default_rng(37).uniform(-1, 1, n)
        data = torch.tensor(packet, device="cuda")
        poses.append(PoseTensorView(names, data[..., :3], data[..., 3:]))
    casters = {}

    def step(key, i, outputs=None):
        caster = casters[key]
        caster.update_pose_tensor(poses[i % 2])
        return caster.trace_tensor(origins, directions, 10.0, min_distance=0.1, outputs=outputs)

    try:
        for key, package in packages.items():
            caster = package.create_ray_caster(n, r, collision=collision, backend="hip")
            casters[key] = caster
            caster.materialize(collision.scene)
            caster.bind_pose_layout(names)
        rich = RayTraceOutputs(geom_id=True, body_id=True, normal=True, hit_point=True)
        for i in range(2):
            for outputs in (None, rich):
                a, b = (step(k, i, outputs) for k in "AB")
                for field in ("hit", "distance", "geom_id", "body_id", "normal", "hit_point"):
                    x, y = getattr(a, field), getattr(b, field)
                    if x is not None:
                        torch.testing.assert_close(x.cpu(), y.cpu(), rtol=0, atol=1e-5)
        for i in range(20):
            step("AB"[i % 2], i)
        torch.cuda.synchronize()
        blocks = []
        for _ in range(args.rounds):
            block = []
            for key in "ABBA":
                for i in range(4):
                    step(key, i)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for i in range(args.iters):
                    step(key, i)
                    torch.cuda.synchronize()
                block.append((time.perf_counter() - t) * 1000 / args.iters)
            blocks.append(block)
        data = np.array(blocks)
        a_ms = data[:, [0, 3]].mean(axis=1)
        b_ms = data[:, [1, 2]].mean(axis=1)
        print(
            json.dumps(
                dict(
                    scene=scene,
                    envs=n,
                    rays=r,
                    iters=args.iters,
                    abba_ms=blocks,
                    a_ms=np.median(a_ms),
                    b_ms=np.median(b_ms),
                    reduction_pct=100 * np.median(1 - b_ms / a_ms),
                    wins=int((b_ms < a_ms).sum()),
                )
            ),
            flush=True,
        )
    finally:
        for caster in casters.values():
            caster.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--rays", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--scenes", nargs="+", default=["mesh", "varying", "independent", "grid", "primitive"]
    )
    args = parser.parse_args()
    torch.cuda.set_device(0)
    packages = {key: load_tree(root, "variant_" + key) for key, root in zip("AB", (args.a, args.b))}
    for scene in args.scenes:
        compare(packages, scene, args)

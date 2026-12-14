"""Numerical parity between native Metal and the existing Warp CPU path."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
import torch
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RaySceneDescription,
    RayTraceOutputs,
)

import uniray

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not torch.backends.mps.is_available(),
    reason="Metal parity requires an available MPS device",
)
wp = pytest.importorskip("warp", reason="Warp CPU is the numerical reference")


def _caster(collision: RayCollisionDescription, backend: str, rays: int) -> Any:
    device = "mps" if backend == "metal" else "cpu"
    caster = uniray.create_ray_caster(
        num_envs=2,
        num_rays=rays,
        collision=collision,
        device=device,
        backend=backend,
    )
    caster.materialize(collision.scene)
    caster.bind_pose_layout(collision.scene.body_names)
    names = collision.scene.body_names
    pos = torch.tensor(
        [[[0.0, 0.0, 0.0]], [[0.2, -0.1, 0.3]]], dtype=torch.float32, device=device
    )
    quat = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0]], [[0.9238795, 0.0, 0.0, 0.3826834]]],
        dtype=torch.float32,
        device=device,
    )
    caster.update_pose_tensor(PoseTensorView(names, pos, quat))
    return caster


def _trace_pair(
    collision: RayCollisionDescription,
    origins: np.ndarray,
    directions: np.ndarray,
    min_distance: float = 0.0,
):
    metal = _caster(collision, "metal", origins.shape[0])
    warp = _caster(collision, "warp", origins.shape[0])
    try:
        outputs = RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True)
        metal_result = metal.trace_tensor(
            torch.tensor(origins, device="mps"),
            torch.tensor(directions, device="mps"),
            20.0,
            outputs=outputs,
            min_distance=min_distance,
        )
        warp_result = warp.trace_tensor(
            torch.tensor(origins, device="cpu"),
            torch.tensor(directions, device="cpu"),
            20.0,
            outputs=outputs,
            min_distance=min_distance,
        )
        torch.mps.synchronize()
        return metal_result, warp_result
    finally:
        metal.close()
        warp.close()


def _assert_result_parity(metal: Any, warp: Any) -> None:
    metal_hit = metal.hit.cpu().numpy()
    warp_hit = warp.hit.cpu().numpy()
    np.testing.assert_array_equal(metal_hit, warp_hit)
    np.testing.assert_allclose(
        metal.distance.cpu().numpy(), warp.distance.cpu().numpy(), atol=1.0e-4, rtol=0.0
    )
    np.testing.assert_array_equal(metal.geom_id.cpu().numpy(), warp.geom_id.cpu().numpy())
    np.testing.assert_array_equal(metal.body_id.cpu().numpy(), warp.body_id.cpu().numpy())
    np.testing.assert_allclose(
        metal.hit_point.cpu().numpy(), warp.hit_point.cpu().numpy(), atol=1.0e-4, rtol=0.0
    )
    np.testing.assert_allclose(
        metal.normal.cpu().numpy(), warp.normal.cpu().numpy(), atol=2.0e-3, rtol=0.0
    )


def test_all_primitives_random_pose_parity() -> None:
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("plane", "sphere", "box", "cylinder", "capsule", "ellipsoid"),
        geom_sizes=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.55, 0.0, 0.0],
                [0.5, 0.4, 0.3],
                [0.4, 0.6, 0.0],
                [0.35, 0.5, 0.0],
                [0.5, 0.4, 0.3],
            ]
        ),
        geom_local_pos=np.array(
            [
                [0.0, 0.0, 0.0],
                [-4.0, 0.0, 1.0],
                [-2.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [2.0, 0.0, 1.0],
                [4.0, 0.0, 1.0],
            ]
        ),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)),
        geom_body_ids=np.zeros(6, dtype=np.intp),
        body_names=("world",),
    )
    collision = RayCollisionDescription(scene=scene)
    rng = np.random.default_rng(472)
    origins = rng.uniform([-5.0, -2.0, 1.5], [5.0, 2.0, 4.0], size=(512, 3))
    targets = rng.uniform([-5.0, -1.0, -0.2], [5.0, 1.0, 1.5], size=(512, 3))
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    metal, warp = _trace_pair(collision, origins.astype(np.float32), directions.astype(np.float32))
    _assert_result_parity(metal, warp)


def test_mesh_random_rays_and_min_distance_parity() -> None:
    points = np.array(
        [
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("mesh",),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
        body_names=("world",),
    )
    collision = RayCollisionDescription(
        scene=scene,
        meshes=(MeshDescription("double_plane", points, np.arange(6, dtype=np.int32)),),
        geom_mesh_ids=np.array([0], dtype=np.intp),
    )
    rng = np.random.default_rng(7)
    origins = np.column_stack(
        [rng.uniform(-1.5, 1.5, 256), rng.uniform(-1.5, 1.5, 256), np.full(256, 3.0)]
    ).astype(np.float32)
    directions = np.tile([0.0, 0.0, -1.0], (256, 1)).astype(np.float32)
    metal, warp = _trace_pair(collision, origins, directions)
    _assert_result_parity(metal, warp)
    metal, warp = _trace_pair(collision, origins, directions, min_distance=2.1)
    _assert_result_parity(metal, warp)


def test_multiple_mesh_instances_keep_hit_geom_id() -> None:
    from benchmarks.bench_metal import _mesh_collision

    collision = _mesh_collision()
    rng = np.random.default_rng(7)
    origins = np.zeros((512, 3), dtype=np.float32)
    origins[:, 0] = rng.uniform(-4.0, 4.0, 512)
    origins[:, 1] = rng.uniform(-4.0, 4.0, 512)
    origins[:, 2] = rng.uniform(2.0, 4.0, 512)
    targets = rng.uniform(-1.0, 1.0, (512, 3)).astype(np.float32)
    targets[:, 2] = rng.uniform(0.0, 0.8, 512)
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    metal, warp = _trace_pair(collision, origins, directions)
    _assert_result_parity(metal, warp)

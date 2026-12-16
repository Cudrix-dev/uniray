"""Native OptiX/HIP parity with Warp and caller-stream integration."""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
import pytest
import torch
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RayGeometryTensorView,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
)

import uniray

_BACKEND = "hip" if torch.version.hip else "optix"
_REFERENCE_DEVICE = "cpu" if torch.version.hip else "cuda:0"
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or (_BACKEND == "optix" and shutil.which("nvcc") is None),
    reason="Requires ROCm or CUDA with nvcc",
)
wp = pytest.importorskip("warp", reason="Warp is the numerical reference")


def _caster(collision: RayCollisionDescription, backend: str, rays: int) -> Any:
    device = _REFERENCE_DEVICE if backend == "warp" else "cuda:0"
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
    pos = torch.tensor([[[0.0, 0.0, 0.0]], [[0.2, -0.1, 0.3]]], dtype=torch.float32, device=device)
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
    max_distance: float = 20.0,
    ray_filter: RayTraceFilter | None = None,
) -> tuple[Any, Any]:
    native = _caster(collision, _BACKEND, origins.shape[0])
    warp = _caster(collision, "warp", origins.shape[0])
    try:
        outputs = RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True)
        kwargs = {"outputs": outputs, "min_distance": min_distance, "ray_filter": ray_filter}
        native_result = native.trace_tensor(
            torch.tensor(origins, device="cuda"),
            torch.tensor(directions, device="cuda"),
            max_distance,
            **kwargs,
        )
        warp_result = warp.trace_tensor(
            torch.tensor(origins, device=_REFERENCE_DEVICE),
            torch.tensor(directions, device=_REFERENCE_DEVICE),
            max_distance,
            **kwargs,
        )
        torch.cuda.synchronize()
        return native_result, warp_result
    finally:
        native.close()
        warp.close()


def _assert_result_parity(native: Any, warp: Any) -> None:
    native_hit = native.hit.cpu().numpy()
    warp_hit = warp.hit.cpu().numpy()
    np.testing.assert_array_equal(native_hit, warp_hit)
    np.testing.assert_allclose(
        native.distance.cpu().numpy(), warp.distance.cpu().numpy(), atol=1.0e-4, rtol=0.0
    )
    np.testing.assert_array_equal(native.geom_id.cpu().numpy(), warp.geom_id.cpu().numpy())
    np.testing.assert_array_equal(native.body_id.cpu().numpy(), warp.body_id.cpu().numpy())
    np.testing.assert_allclose(
        native.hit_point.cpu().numpy(), warp.hit_point.cpu().numpy(), atol=1.0e-4, rtol=0.0
    )
    np.testing.assert_allclose(
        native.normal.cpu().numpy(), warp.normal.cpu().numpy(), atol=2.0e-3, rtol=0.0
    )


def _primitive_collision() -> RayCollisionDescription:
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
    return RayCollisionDescription(scene=scene)


def test_all_primitives_random_pose_parity() -> None:
    collision = _primitive_collision()
    rng = np.random.default_rng(472)
    origins = rng.uniform([-5.0, -2.0, 1.5], [5.0, 2.0, 4.0], size=(512, 3))
    targets = rng.uniform([-5.0, -1.0, -0.2], [5.0, 1.0, 1.5], size=(512, 3))
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    native, warp = _trace_pair(collision, origins.astype(np.float32), directions.astype(np.float32))
    _assert_result_parity(native, warp)


def test_mesh_random_rays_min_distance_and_filter_parity() -> None:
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
    native, warp = _trace_pair(collision, origins, directions)
    _assert_result_parity(native, warp)
    native, warp = _trace_pair(collision, origins, directions, min_distance=2.1)
    _assert_result_parity(native, warp)
    native, warp = _trace_pair(collision, origins, directions, min_distance=2.0)
    _assert_result_parity(native, warp)
    native, warp = _trace_pair(collision, origins, directions, max_distance=2.0)
    _assert_result_parity(native, warp)
    native, warp = _trace_pair(
        collision, origins, directions, ray_filter=RayTraceFilter(excluded_body_ids=(0,))
    )
    _assert_result_parity(native, warp)


def test_mixed_mesh_and_primitive_uses_distinct_gas_slots() -> None:
    points = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("mesh", "sphere"),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0]]),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        geom_body_ids=np.zeros(2, dtype=np.intp),
        body_names=("world",),
    )
    collision = RayCollisionDescription(
        scene=scene,
        meshes=(MeshDescription("triangle", points, np.arange(3, dtype=np.int32)),),
        geom_mesh_ids=np.array([0, -1], dtype=np.intp),
    )
    native, warp = _trace_pair(
        collision,
        np.array([[2.0, 0.0, 3.0], [0.0, 0.0, 3.0]], dtype=np.float32),
        np.tile([0.0, 0.0, -1.0], (2, 1)).astype(np.float32),
    )
    _assert_result_parity(native, warp)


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
    native, warp = _trace_pair(collision, origins, directions)
    _assert_result_parity(native, warp)


def test_dynamic_geometry_preserves_pose() -> None:
    scene = RaySceneDescription(
        num_bodies=2,
        geom_types=("sphere",),
        geom_sizes=np.array([[0.5, 0.0, 0.0]]),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([1], dtype=np.intp),
        body_names=("world", "ball"),
    )
    collision = RayCollisionDescription(scene=scene)
    caster = uniray.create_ray_caster(
        num_envs=2, num_rays=1, collision=collision, backend=_BACKEND, device="cuda:0"
    )
    caster.materialize(scene)
    caster.bind_pose_layout(scene.body_names)
    pos = torch.zeros((2, 2, 3))
    pos[:, 1, 2] = 2.0
    quat = torch.zeros((2, 2, 4))
    quat[..., 0] = 1.0
    caster.update_pose_tensor(PoseTensorView(scene.body_names, pos.cuda(), quat.cuda()))
    caster.update_geometry_tensor(
        RayGeometryTensorView(
            geom_sizes=torch.tensor([[[0.5, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], device="cuda"),
            geom_local_pos=torch.zeros((2, 1, 3)).cuda(),
            geom_local_quat=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * 2, device="cuda"),
            geom_enabled=torch.ones((2, 1), dtype=torch.bool).cuda(),
            geom_mesh_ids=torch.full((2, 1), -1, dtype=torch.int32).cuda(),
        )
    )
    result = caster.trace_tensor(
        torch.tensor([[[0.0, 0.0, 5.0]]] * 2, device="cuda"),
        torch.tensor([[[0.0, 0.0, -1.0]]] * 2, device="cuda"),
        10.0,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(result.distance.cpu(), torch.tensor([[2.5], [2.0]]))
    caster.close()


def test_equal_distance_hits_choose_lower_geom_id() -> None:
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("sphere", "sphere"),
        geom_sizes=np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        geom_local_pos=np.zeros((2, 3)),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        geom_body_ids=np.zeros(2, dtype=np.intp),
        body_names=("world",),
    )
    native, warp = _trace_pair(
        RayCollisionDescription(scene=scene),
        np.array([[0.0, 0.0, 2.0]], dtype=np.float32),
        np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
    )
    _assert_result_parity(native, warp)
    assert native.geom_id.cpu().tolist() == [[0], [0]]


def test_empty_and_plane_only_scenes() -> None:
    for geom_types in ((), ("plane",)):
        count = len(geom_types)
        sizes = np.zeros((count, 3))
        sizes[:] = 0.0
        scene = RaySceneDescription(
            num_bodies=1,
            geom_types=geom_types,
            geom_sizes=sizes,
            geom_local_pos=np.zeros((count, 3)),
            geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
            geom_body_ids=np.zeros(count, dtype=np.intp),
            body_names=("world",),
        )
        collision = RayCollisionDescription(scene=scene)
        caster = uniray.create_ray_caster(
            num_envs=2, num_rays=1, collision=collision, backend=_BACKEND, device="cuda:0"
        )
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        pos = torch.zeros((2, 1, 3)).cuda()
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * 2, device="cuda")
        caster.update_pose_tensor(PoseTensorView(scene.body_names, pos, quat))
        result = caster.trace_tensor(
            torch.tensor([[[0.0, 0.0, 2.0]]] * 2, device="cuda"),
            torch.tensor([[[0.0, 0.0, -1.0]]] * 2, device="cuda"),
            10.0,
        )
        torch.cuda.synchronize()
        expected = 10.0 if not geom_types else 2.0
        torch.testing.assert_close(result.distance.cpu(), torch.full((2, 1), expected))
        caster.close()


def test_selected_env_ids_and_caller_stream() -> None:
    collision = _primitive_collision()
    caster = _caster(collision, _BACKEND, 2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        origins = torch.tensor([[[0.0, 0.0, 3.0], [8.0, 8.0, 3.0]]], device="cuda").clone()
        directions = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]], device="cuda")
        result = caster.trace_tensor(
            origins,
            directions,
            10.0,
            env_ids=torch.tensor([1], dtype=torch.int64, device="cuda"),
        )
        checked = result.distance.clone()
    stream.synchronize()
    assert result.distance.shape == (1, 2)
    torch.testing.assert_close(checked.cpu(), torch.tensor([[1.1, 2.7]]), atol=1e-5, rtol=0)
    caster.close()

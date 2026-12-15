"""Native Metal/MPS conformance tests; run only on an available Apple GPU."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
import torch
from unisim.errors import BackendError
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RayGeometryTensorView,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
)

from uniray.backends.metal import MetalRayCaster

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not torch.backends.mps.is_available(),
    reason="Metal tests require macOS with an available MPS device",
)


def _primitive_collision() -> RayCollisionDescription:
    scene = RaySceneDescription(
        num_bodies=2,
        geom_types=("plane", "sphere"),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0, 1], dtype=np.intp),
        body_names=("world", "ball"),
    )
    return RayCollisionDescription(
        scene=scene,
        geom_names=("ground", "ball"),
        geom_tags=(("terrain",), ("robot",)),
        body_parent_ids=np.array([-1, -1], dtype=np.intp),
    )


def _bind(collision: RayCollisionDescription, envs: int = 2, rays: int = 3) -> Any:
    caster = MetalRayCaster(num_envs=envs, num_rays=rays, collision=collision, device="mps")
    caster.materialize(collision.scene)
    caster.bind_pose_layout(collision.scene.body_names)
    names = collision.scene.body_names
    pos = torch.zeros((envs, len(names), 3), dtype=torch.float32, device="mps")
    quat = torch.zeros((envs, len(names), 4), dtype=torch.float32, device="mps")
    quat[..., 0] = 1.0
    caster.update_pose_tensor(PoseTensorView(names, pos, quat))
    return caster


def _rays(rows: int | None = None) -> tuple[Any, Any]:
    origins = torch.tensor(
        [[0.0, 0.0, 2.0], [4.0, 4.0, 2.0], [0.0, 0.0, 2.0]],
        dtype=torch.float32,
        device="mps",
    )
    directions = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="mps",
    )
    if rows is not None:
        origins = origins.unsqueeze(0).repeat(rows, 1, 1)
        directions = directions.unsqueeze(0).repeat(rows, 1, 1)
    return origins, directions


def test_primitive_trace_rich_outputs_and_reuse() -> None:
    caster = _bind(_primitive_collision())
    try:
        result = caster.trace_tensor(
            *_rays(),
            10.0,
            outputs=RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True),
        )
        torch.mps.synchronize()
        np.testing.assert_allclose(result.distance[0].cpu(), [0.5, 2.0, 10.0], atol=2e-5)
        assert result.hit[0].cpu().tolist() == [True, True, False]
        assert result.geom_id[0].cpu().tolist() == [1, 0, -1]
        assert result.body_id[0].cpu().tolist() == [1, 0, -1]
        np.testing.assert_allclose(result.hit_point[0, 0].cpu(), [0.0, 0.0, 1.5], atol=2e-5)
        np.testing.assert_allclose(
            result.normal[0].cpu(), [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
        )
        again = caster.trace_tensor(
            *_rays(),
            5.0,
            outputs=RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True),
        )
        assert again.distance is result.distance
        assert again.hit is result.hit
    finally:
        caster.close()


def test_pose_selected_rows_shared_and_per_env_rays() -> None:
    caster = _bind(_primitive_collision())
    try:
        pose = PoseTensorView(
            ("world", "ball"),
            torch.tensor(
                [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]],
                device="mps",
            ),
            torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * 2,
                device="mps",
            ),
        )
        caster.update_pose_tensor(pose)
        origins, directions = _rays(2)
        selected = caster.trace_tensor(
            origins[1:], directions[1:], 10.0, env_ids=torch.tensor([1], device="mps")
        )
        torch.mps.synchronize()
        np.testing.assert_allclose(selected.distance.cpu(), [[2.0, 2.0, 3.5]], atol=2e-5)
    finally:
        caster.close()


def test_filter_min_distance_and_cutoff() -> None:
    caster = _bind(_primitive_collision(), envs=1, rays=1)
    try:
        origins = torch.tensor([[0.0, 0.0, 2.0]], device="mps")
        directions = torch.tensor([[0.0, 0.0, -1.0]], device="mps")
        result = caster.trace_tensor(
            origins,
            directions,
            10.0,
            min_distance=1.5,
            ray_filter=RayTraceFilter(allowed_tags=("terrain",)),
        )
        filtered_distance = result.distance.clone()
        boundary = caster.trace_tensor(origins, directions, 0.5)
        torch.mps.synchronize()
        assert filtered_distance.item() == pytest.approx(2.0, abs=1e-6)
        assert not boundary.hit.item()
        assert boundary.distance.item() == 0.5
    finally:
        caster.close()


def test_mesh_and_dynamic_geometry() -> None:
    points = np.array(
        [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32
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
        meshes=(MeshDescription("triangle", points, np.array([0, 1, 2], dtype=np.int32)),),
        geom_mesh_ids=np.array([0], dtype=np.intp),
    )
    caster = _bind(collision, envs=2, rays=1)
    try:
        caster.update_geometry_tensor(
            RayGeometryTensorView(
                geom_sizes=torch.zeros((2, 1, 3), device="mps"),
                geom_local_pos=torch.tensor(
                    [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]], device="mps"
                ),
                geom_local_quat=torch.tensor(
                    [[[1.0, 0.0, 0.0, 0.0]]] * 2, device="mps"
                ),
                geom_enabled=torch.ones((2, 1), dtype=torch.bool, device="mps"),
                geom_mesh_ids=torch.zeros((2, 1), dtype=torch.int32, device="mps"),
            )
        )
        result = caster.trace_tensor(
            torch.tensor([[[0.0, 0.0, 3.0]]] * 2, device="mps"),
            torch.tensor([[[0.0, 0.0, -1.0]]] * 2, device="mps"),
            10.0,
            outputs=RayTraceOutputs(normal=True),
        )
        torch.mps.synchronize()
        np.testing.assert_allclose(result.distance.cpu(), [[2.0], [1.0]], atol=2e-5)
        np.testing.assert_allclose(result.normal.cpu(), [[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]])
    finally:
        caster.close()


def test_packet_pose_strides_and_deferred_env_validation() -> None:
    caster = _bind(_primitive_collision())
    try:
        packed = torch.zeros((2, 14), dtype=torch.float32, device="mps")
        pos = packed[:, :6].reshape(2, 2, 3)
        quat = packed[:, 6:].reshape(2, 2, 4)
        quat[..., 0] = 1.0
        caster.update_pose_tensor(PoseTensorView(("world", "ball"), pos, quat))
        result = caster.trace_tensor(*_rays(), 10.0)
        torch.mps.synchronize()
        np.testing.assert_allclose(result.distance[0].cpu(), [0.5, 2.0, 10.0], atol=2e-5)
        caster.trace_tensor(*_rays(), 10.0, env_ids=torch.tensor([2, 2], device="mps"))
        with pytest.raises(ValueError, match="prior tensor trace"):
            caster.close()
    finally:
        caster.close()


def test_close_is_idempotent_and_blocks_trace() -> None:
    caster = _bind(_primitive_collision())
    caster.close()
    caster.close()
    with pytest.raises(BackendError, match="closed"):
        caster.trace_tensor(*_rays(), 2.0)


def test_zero_geom_and_empty_environment_selection() -> None:
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=(),
        geom_sizes=np.zeros((0, 3)),
        geom_local_pos=np.zeros((0, 3)),
        geom_local_quat=np.zeros((0, 4)),
        geom_body_ids=np.zeros((0,), dtype=np.intp),
        body_names=("world",),
    )
    caster = _bind(RayCollisionDescription(scene=scene), envs=2, rays=2)
    try:
        result = caster.trace_tensor(
            torch.zeros((2, 3), device="mps"),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="mps"),
            3.0,
            outputs=RayTraceOutputs(normal=True, body_id=True),
        )
        empty = caster.trace_tensor(
            torch.zeros((0, 2, 3), device="mps"),
            torch.zeros((0, 2, 3), device="mps"),
            3.0,
            env_ids=torch.empty((0,), dtype=torch.int64, device="mps"),
        )
        torch.mps.synchronize()
        assert not result.hit.any()
        np.testing.assert_array_equal(result.distance.cpu(), np.full((2, 2), 3.0))
        np.testing.assert_array_equal(result.body_id.cpu(), np.full((2, 2), -1))
        assert empty.distance.shape == (0, 2)
    finally:
        caster.close()


def test_rebuild_resets_identity_and_result_profiles() -> None:
    collision = _primitive_collision()
    caster = _bind(collision)
    try:
        caster.update_pose_tensor(
            PoseTensorView(
                ("world", "ball"),
                torch.tensor(
                    [[[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]] * 2, device="mps"
                ),
                torch.tensor(
                    [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * 2,
                    device="mps",
                ),
            )
        )
        caster.trace_tensor(*_rays(), 10.0)
        caster.rebuild(collision)
        caster.bind_pose_layout(collision.scene.body_names)
        result = caster.trace_tensor(*_rays(), 10.0)
        torch.mps.synchronize()
        np.testing.assert_allclose(result.distance[0].cpu(), [0.5, 2.0, 10.0], atol=2e-5)
    finally:
        caster.close()


def test_factory_declares_mps() -> None:
    import uniray

    caster = uniray.create_ray_caster(num_envs=1, num_rays=1, device="mps")
    try:
        assert isinstance(caster, MetalRayCaster)
        assert caster.get_ray_capabilities().torch_devices == ("mps",)
        assert caster.get_ray_capabilities().stream_event_ownership == "caller"
        assert caster.get_ray_capabilities().supports_rebuild
    finally:
        caster.close()

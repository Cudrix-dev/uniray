"""Exercise HIP without requiring Warp, nvcc, or PyTorch arithmetic kernels."""

import numpy as np
import pytest
import torch
from unisim.errors import OptionalDependencyError
from unisim.perception.ray_query import (
    PoseTensorView,
    RayCollisionDescription,
    RaySceneDescription,
    RayTraceOutputs,
)

import uniray

requires_hip = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm GPU required"
)


def test_hip_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(OptionalDependencyError, match="ROCm"):
        uniray.create_ray_caster(backend="hip")


def _scene(n):
    return RaySceneDescription(
        num_bodies=n,
        body_names=tuple(f"b{i}" for i in range(n)),
        geom_types=("sphere",) * n,
        geom_body_ids=np.arange(n, dtype=np.intp),
        geom_sizes=np.tile([0.25, 0.0, 0.0], (n, 1)),
        geom_local_pos=np.zeros((n, 3)),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
    )


@requires_hip
def test_refit_strided_pose_selected_rows_rebuild():
    # Multiple blocks must publish child bounds before the parent is read.
    n = 257
    scene = _scene(n)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        caster = uniray.create_ray_caster(3, n, backend="hip", device="cuda")
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        origins = np.zeros((n, 3), dtype=np.float32)
        origins[:, 0] = np.arange(n)
        origins[:, 2] = 8
        o = torch.tensor(origins, device="cuda")
        d = torch.tensor([[0.0, 0.0, -1.0]] * n, device="cuda")
        rows = torch.tensor([2, 0], device="cuda")
        packet = np.zeros((3, n, 7), np.float32)
        packet[..., 3] = 1
        packet[..., 2] = np.arange(3)[:, None]
        for order in (np.arange(n), np.arange(n)[::-1]):
            packet[..., 0] = order
            p = torch.tensor(packet, device="cuda")
            caster.update_pose_tensor(PoseTensorView(scene.body_names, p[..., :3], p[..., 3:]))
            result = caster.trace_tensor(
                o,
                d,
                10.0,
                env_ids=rows,
                outputs=RayTraceOutputs(geom_id=True, body_id=True, normal=True, hit_point=True),
            )
            np.testing.assert_array_equal(result.geom_id.cpu(), np.tile(order, (2, 1)))
            np.testing.assert_array_equal(result.body_id.cpu(), np.tile(order, (2, 1)))
            np.testing.assert_allclose(result.distance.cpu(), np.tile([[5.75], [7.75]], (1, n)))
            np.testing.assert_allclose(result.normal.cpu().numpy()[..., 2], 1)
        caster.rebuild(collision=RayCollisionDescription(scene=_scene(1)))
        caster.bind_pose_layout(("b0",))
        after = caster.trace_tensor(o, d, 10.0)
        assert after.hit.cpu().numpy().sum() == 3
        caster.close()


@requires_hip
@pytest.mark.parametrize("ids", [[0, 0], [-1], [2]])
def test_invalid_selection_deferred(ids):
    caster = uniray.create_ray_caster(2, 1, backend="hip")
    scene = _scene(1)
    caster.materialize(scene)
    caster.bind_pose_layout(scene.body_names)
    caster.trace_tensor(
        torch.tensor([[0.0, 0.0, 2.0]], device="cuda"),
        torch.tensor([[0.0, 0.0, -1.0]], device="cuda"),
        4.0,
        env_ids=torch.tensor(ids, device="cuda"),
    )
    with pytest.raises(ValueError, match="distinct and in range"):
        caster.close()
    caster.close()


@requires_hip
@pytest.mark.parametrize("rows", [31, 32, 64])
def test_shared_mesh_wave_matches_independent_rays(rows):
    from benchmarks.bench_metal import _mesh_collision, _rays

    collision = _mesh_collision()
    caster = uniray.create_ray_caster(65, 37, backend="hip", collision=collision)
    try:
        caster.materialize(collision.scene)
        names = collision.scene.body_names
        caster.bind_pose_layout(names)
        packet = np.zeros((65, 1, 7), np.float32)
        packet[:, 0, 2] = np.linspace(-0.5, 0.5, 65)
        packet[..., 3] = 1
        data = torch.tensor(packet, device="cuda")
        caster.update_pose_tensor(PoseTensorView(names, data[..., :3], data[..., 3:]))
        ids = torch.tensor(list(range(64, 64 - rows, -1)), device="cuda")
        rays = _rays(37, "cuda")
        dense = [torch.tensor(np.tile(t.cpu().numpy(), (rows, 1, 1)), device="cuda") for t in rays]
        expected = caster.trace_tensor(*dense, 10.0, env_ids=ids).distance.cpu()
        actual = caster.trace_tensor(*rays, 10.0, env_ids=ids).distance.cpu()
        torch.testing.assert_close(actual, expected)
    finally:
        caster.close()


def test_mesh_roots_and_exits_stay_within_each_asset() -> None:
    from benchmarks.bench_metal import _uv_sphere

    from uniray.backends.hip.native import _mesh_nodes, _mesh_triangles
    from uniray.bvh import build_mesh_data

    mesh = build_mesh_data((_uv_sphere(5, 8), _uv_sphere(7, 12)), sah=True)
    roots, nodes = _mesh_nodes(mesh)
    links = nodes.view(np.int32)
    assert len(nodes) < len(mesh.links)
    visited = []
    for root, end in zip(roots, [roots[1], len(nodes)], strict=True):
        node = root
        while node >= 0:
            assert root <= node < end
            triangle, escape = links[node, [3, 7]]
            assert escape == -1 or node < escape < end
            if triangle >= 0:
                visited.append(triangle)
                node = escape
            else:
                node += 1
    assert visited == list(range(len(_mesh_triangles(mesh))))

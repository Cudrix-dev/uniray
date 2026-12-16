"""Cold-path BVH layout invariants shared by native GPU backends."""

from __future__ import annotations

import numpy as np
import pytest
from unisim.perception.ray_query import MeshDescription

from uniray.bvh import build_bvh, build_mesh_data, empty_bvh


def test_empty_and_single_primitive_bvh() -> None:
    empty = empty_bvh()
    assert empty.lower.shape == (0, 3)
    assert empty.links.shape == (0, 4)
    lower = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    upper = lower + 1.0
    single = build_bvh(lower, upper)
    np.testing.assert_array_equal(single.lower, lower)
    np.testing.assert_array_equal(single.upper, upper)
    np.testing.assert_array_equal(single.links, [[-1, -1, -1, 0]])
    np.testing.assert_array_equal(single.leaf_nodes, [0])


@pytest.mark.parametrize("sah", [False, True])
def test_every_node_bounds_its_subtree_and_parents_are_consistent(sah: bool) -> None:
    rng = np.random.default_rng(19)
    lower = rng.uniform(-5.0, 5.0, size=(65, 3)).astype(np.float32)
    upper = lower + rng.uniform(0.01, 1.0, size=(65, 3)).astype(np.float32)
    bvh = build_bvh(lower, upper, sah=sah)
    assert bvh.links.shape[0] == 129
    assert bvh.lower.shape == bvh.links.shape[:1] + (3,)
    for node, (left, right, parent, primitive) in enumerate(bvh.links):
        if primitive >= 0:
            assert left == right == -1
            assert bvh.leaf_nodes[primitive] == node
            np.testing.assert_array_equal(bvh.lower[node], lower[primitive])
            np.testing.assert_array_equal(bvh.upper[node], upper[primitive])
        else:
            assert left >= 0 and right >= 0
            assert bvh.links[left, 2] == node
            assert bvh.links[right, 2] == node
            np.testing.assert_array_equal(
                bvh.lower[node], np.minimum(bvh.lower[left], bvh.lower[right])
            )
            np.testing.assert_array_equal(
                bvh.upper[node], np.maximum(bvh.upper[left], bvh.upper[right])
            )
        if node == 0:
            assert parent == -1
        else:
            assert parent >= 0


def test_mesh_assets_use_global_node_triangle_and_point_indices() -> None:
    first = MeshDescription(
        "first",
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.int32),
    )
    second = MeshDescription(
        "second",
        np.array(
            [[0, 0, 2], [1, 0, 2], [0, 1, 2], [1, 1, 2]], dtype=np.float32
        )
        + 3.0,
        np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
    )
    data = build_mesh_data((first, second))
    np.testing.assert_array_equal(data.roots, [0, 1])
    assert data.links.shape == (4, 4)
    assert data.triangles.min() == 0
    assert data.triangles.max() == 6
    second_primitives = data.links[1:, 3]
    assert set(second_primitives[second_primitives >= 0]) == {1, 2}
    second_links = data.links[1:]
    child_indices = second_links[:, :2][second_links[:, :2] >= 0]
    assert np.all(child_indices >= 1)


def test_bvh_rejects_inverted_or_nonfinite_bounds() -> None:
    with np.testing.assert_raises(ValueError):
        build_bvh(np.ones((1, 3)), np.zeros((1, 3)))
    with np.testing.assert_raises(ValueError):
        build_bvh(np.full((1, 3), np.nan), np.ones((1, 3)))


def test_sah_isolates_outlier_and_handles_identical_centers() -> None:
    lower = np.zeros((16, 3))
    lower[-1, 0] = 100
    tree = build_bvh(lower, lower + 1, sah=True)
    assert tree.links[tree.links[0, 1], 3] == 15
    assert tree.depth <= 5

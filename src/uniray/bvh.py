"""Backend-neutral, cold-path BVH construction.

The same flat node layout is consumed by Metal and HIP.
Only topology is built on the host; per-environment top-level bounds
are refit on device after every pose/geometry update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from unisim.perception.ray_query import GeomType, RayCollisionDescription

if TYPE_CHECKING:
    from collections.abc import Sequence

    from unisim.perception.ray_query import MeshDescription

MAX_BVH_DEPTH = 64
_KERNEL_GEOM_TYPES = {
    GeomType.PLANE: 0,
    GeomType.SPHERE: 2,
    GeomType.CAPSULE: 3,
    GeomType.ELLIPSOID: 4,
    GeomType.CYLINDER: 5,
    GeomType.BOX: 6,
    GeomType.MESH: 7,
}


@dataclass(frozen=True)
class BvhData:
    lower: np.ndarray
    upper: np.ndarray
    # left, right, parent, primitive. Internal nodes have primitive == -1;
    # leaves have left == right == -1.
    links: np.ndarray
    # Public primitive index -> flat node index.
    leaf_nodes: np.ndarray
    depth: int


@dataclass(frozen=True)
class MeshDeviceData:
    roots: np.ndarray
    points: np.ndarray
    triangles: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    links: np.ndarray
    centers: np.ndarray
    sizes: np.ndarray


def empty_bvh() -> BvhData:
    return BvhData(
        lower=np.zeros((0, 3), dtype=np.float32),
        upper=np.zeros((0, 3), dtype=np.float32),
        links=np.zeros((0, 4), dtype=np.int32),
        leaf_nodes=np.zeros((0,), dtype=np.int32),
        depth=0,
    )


def _sah_partition(
    ids: np.ndarray, centers: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, int] | None:
    """Minimize the area-weighted triangle count over 15 cuts on each axis."""
    def area(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        x, y, z = (hi - lo).T
        return x * y + x * z + z * y

    best = np.inf
    selected = None
    for values in centers[ids].T:
        span = values.max() - values.min()
        if span <= 0:
            continue
        bins = np.minimum(((values - values.min()) * (16 / span)).astype(np.int32), 15)
        lo = np.full((16, 3), np.inf)
        hi = np.full((16, 3), -np.inf)
        np.minimum.at(lo, bins, lower[ids])
        np.maximum.at(hi, bins, upper[ids])
        # Both extreme bins contain a centroid. Every candidate has two children.
        counts = np.bincount(bins, minlength=16).cumsum()[:-1]
        left = area(np.minimum.accumulate(lo), np.maximum.accumulate(hi))[:-1]
        right = area(np.minimum.accumulate(lo[::-1]), np.maximum.accumulate(hi[::-1]))[-2::-1]
        costs = counts * left + (len(ids) - counts) * right
        cut = int(costs.argmin())
        if costs[cut] < best:
            best = costs[cut]
            selected = bins <= cut
    if selected is None:
        return None
    return np.concatenate((ids[selected], ids[~selected])), int(selected.sum())


def build_bvh(lower: np.ndarray, upper: np.ndarray, *, sah: bool = False) -> BvhData:
    """Build a deterministic BVH with optional binned surface-area splits.

    Stable primitive-ID tie breaking keeps topology deterministic across
    backends and Python versions. The resulting depth is bounded because the
    device traversal uses a fixed-size, register-friendly stack.
    """
    lower = np.ascontiguousarray(lower, dtype=np.float32).reshape(-1, 3)
    upper = np.ascontiguousarray(upper, dtype=np.float32).reshape(-1, 3)
    if lower.shape != upper.shape:
        raise ValueError(f"BVH lower/upper shapes differ: {lower.shape} vs {upper.shape}")
    count = lower.shape[0]
    if count == 0:
        return empty_bvh()
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("cold-path BVH bounds must be finite")
    if np.any(lower > upper):
        raise ValueError("cold-path BVH lower bounds must not exceed upper bounds")

    node_capacity = count * 2 - 1
    links = np.full((node_capacity, 4), -1, dtype=np.int32)
    node_lower = np.zeros((node_capacity, 3), dtype=np.float32)
    node_upper = np.zeros((node_capacity, 3), dtype=np.float32)
    leaf_nodes = np.full(count, -1, dtype=np.int32)
    centers = (lower.astype(np.float64) + upper.astype(np.float64)) * 0.5
    node_count = 0
    maximum_depth = 0

    def build(primitives: np.ndarray, depth: int) -> int:
        nonlocal node_count, maximum_depth
        node = node_count
        node_count += 1
        maximum_depth = max(maximum_depth, depth)
        node_lower[node] = lower[primitives].min(axis=0)
        node_upper[node] = upper[primitives].max(axis=0)
        links[node, 2] = -1
        if primitives.size == 1:
            primitive = int(primitives[0])
            links[node, 3] = primitive
            leaf_nodes[primitive] = node
            return node
        # Reserve enough depth for balanced splits even on pathological input.
        split = None
        if sah and primitives.size >= 8 and depth < 28:
            split = _sah_partition(primitives, centers, lower, upper)
        if split is None:
            axis = int(np.argmax(np.ptp(centers[primitives], axis=0)))
            ordered = np.sort(primitives)
            ordered = ordered[np.argsort(centers[ordered, axis], kind="stable")]
            middle = ordered.size // 2
        else:
            ordered, middle = split
        left = build(ordered[:middle], depth + 1)
        right = build(ordered[middle:], depth + 1)
        links[node, 0] = left
        links[node, 1] = right
        links[left, 2] = node
        links[right, 2] = node
        return node

    root = build(np.arange(count, dtype=np.int32), 0)
    if root != 0:
        raise AssertionError("BVH root must be node zero")
    if maximum_depth >= MAX_BVH_DEPTH:
        raise ValueError(
            f"BVH depth {maximum_depth} exceeds the fixed traversal limit {MAX_BVH_DEPTH}"
        )
    return BvhData(
        node_lower[:node_count].copy(),
        node_upper[:node_count].copy(),
        links[:node_count].copy(),
        leaf_nodes,
        maximum_depth,
    )


def quaternion_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert one wxyz quaternion to a float64 row-major rotation matrix."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    scale = 2.0 / (norm * norm) if norm > 1.0e-20 else 0.0
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    return np.array(
        [
            [1.0 - yy - zz, xy - wz, xz + wy],
            [xy + wz, 1.0 - xx - zz, yz - wx],
            [xz - wy, yz + wx, 1.0 - xx - yy],
        ],
        dtype=np.float64,
    )


def _oriented_bounds(
    center: np.ndarray, size: np.ndarray, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    extent = np.abs(rotation) @ np.asarray(size, dtype=np.float64)
    return center - extent, center + extent


def initial_scene_bounds(collision: RayCollisionDescription) -> tuple[np.ndarray, np.ndarray]:
    """Compute identity-body geom bounds used only for top-level topology."""
    scene = collision.scene
    count = scene.num_geoms
    lower = np.zeros((count, 3), dtype=np.float32)
    upper = np.zeros((count, 3), dtype=np.float32)
    for geom_id, (geom_type, size, center, quaternion) in enumerate(
        zip(
            scene.geom_types,
            scene.geom_sizes,
            scene.geom_local_pos,
            scene.geom_local_quat,
            strict=True,
        )
    ):
        rotation = quaternion_matrix(quaternion)
        size = np.asarray(size, dtype=np.float64)
        center = np.asarray(center, dtype=np.float64)
        if geom_type == GeomType.PLANE:
            bounds = _oriented_bounds(center, np.array([1000.0, 1000.0, 1.0e-3]), rotation)
        elif geom_type == GeomType.MESH:
            mesh_index = int(collision.geom_mesh_ids[geom_id])
            if mesh_index < 0:
                # Optional mesh slots may start disabled/unbound; device refit
                # turns them into empty bounds until geometry sync selects one.
                lower[geom_id] = center - 1.0e-4
                upper[geom_id] = center + 1.0e-4
                continue
            points = np.asarray(collision.meshes[mesh_index].points, dtype=np.float64)
            mesh_lower = points.min(axis=0)
            mesh_upper = points.max(axis=0)
            mesh_center = (mesh_lower + mesh_upper) * 0.5
            mesh_size = (mesh_upper - mesh_lower) * 0.5
            bounds = _oriented_bounds(center + rotation @ mesh_center, mesh_size, rotation)
        elif geom_type == GeomType.SPHERE:
            bounds = _oriented_bounds(center, np.repeat(size[0], 3), rotation)
        elif geom_type in (GeomType.BOX, GeomType.ELLIPSOID):
            bounds = _oriented_bounds(center, size, rotation)
        elif geom_type == GeomType.CYLINDER:
            bounds = _oriented_bounds(center, np.array([size[0], size[0], size[1]]), rotation)
        elif geom_type == GeomType.CAPSULE:
            bounds = _oriented_bounds(
                center, np.array([size[0], size[0], size[1] + size[0]]), rotation
            )
        else:
            raise ValueError(f"unsupported geom type {geom_type!r}")
        lower[geom_id] = bounds[0] - 1.0e-4
        upper[geom_id] = bounds[1] + 1.0e-4
    return lower, upper


def build_mesh_data(meshes: Sequence[MeshDescription], *, sah: bool = False) -> MeshDeviceData:
    """Build and concatenate immutable bottom-level triangle BVHs."""
    roots: list[int] = []
    point_parts: list[np.ndarray] = []
    triangle_parts: list[np.ndarray] = []
    lower_parts: list[np.ndarray] = []
    upper_parts: list[np.ndarray] = []
    link_parts: list[np.ndarray] = []
    centers = np.zeros((len(meshes), 3), dtype=np.float32)
    sizes = np.zeros((len(meshes), 3), dtype=np.float32)
    point_offset = 0
    triangle_offset = 0
    node_offset = 0
    for mesh_id, mesh in enumerate(meshes):
        points = np.ascontiguousarray(mesh.points, dtype=np.float32).reshape(-1, 3)
        triangles = np.ascontiguousarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
        if points.shape[0] == 0 or triangles.shape[0] == 0:
            raise ValueError(f"mesh asset {mesh.asset_id!r} must have points and triangles")
        if triangles.min() < 0 or triangles.max() >= points.shape[0]:
            raise ValueError(f"mesh asset {mesh.asset_id!r} has out-of-range indices")
        local_lower = points.min(axis=0)
        local_upper = points.max(axis=0)
        centers[mesh_id] = (local_lower + local_upper) * 0.5
        sizes[mesh_id] = (local_upper - local_lower) * 0.5
        triangle_points = points[triangles]
        bounds_lower = triangle_points.min(axis=1) - 1.0e-6
        bounds_upper = triangle_points.max(axis=1) + 1.0e-6
        bvh = build_bvh(bounds_lower, bounds_upper, sah=sah)
        links = bvh.links.copy()
        child_mask = links[:, :2] >= 0
        links[:, :2][child_mask] += node_offset
        parent_mask = links[:, 2] >= 0
        links[parent_mask, 2] += node_offset
        primitive_mask = links[:, 3] >= 0
        links[primitive_mask, 3] += triangle_offset
        roots.append(node_offset)
        point_parts.append(points)
        triangle_parts.append(triangles + point_offset)
        lower_parts.append(bvh.lower)
        upper_parts.append(bvh.upper)
        link_parts.append(links)
        point_offset += points.shape[0]
        triangle_offset += triangles.shape[0]
        node_offset += bvh.links.shape[0]

    def concatenate(parts: list[np.ndarray], columns: int, dtype: np.dtype) -> np.ndarray:
        if not parts:
            return np.zeros((0, columns), dtype=dtype)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=dtype)

    return MeshDeviceData(
        roots=np.asarray(roots, dtype=np.int32),
        points=concatenate(point_parts, 3, np.dtype(np.float32)),
        triangles=concatenate(triangle_parts, 3, np.dtype(np.int32)),
        lower=concatenate(lower_parts, 3, np.dtype(np.float32)),
        upper=concatenate(upper_parts, 3, np.dtype(np.float32)),
        links=concatenate(link_parts, 4, np.dtype(np.int32)),
        centers=centers,
        sizes=sizes,
    )


def geom_type_codes(collision: RayCollisionDescription) -> np.ndarray:
    return np.asarray(
        [_KERNEL_GEOM_TYPES[geom_type] for geom_type in collision.scene.geom_types],
        dtype=np.int32,
    )


__all__ = [
    "MAX_BVH_DEPTH",
    "BvhData",
    "MeshDeviceData",
    "build_bvh",
    "build_mesh_data",
    "empty_bvh",
    "geom_type_codes",
    "initial_scene_bounds",
    "quaternion_matrix",
]

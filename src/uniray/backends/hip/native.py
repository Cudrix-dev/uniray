"""Persistent PyTorch storage for the HIP two-level BVH."""

import ctypes as ct

import numpy as np
import torch

from .runtime import Module

_Layout = ct.c_uint64 * 2


class _TraceParams(ct.Structure):
    _fields_ = [
        ("minimum", ct.c_float),
        ("maximum", ct.c_float),
        ("rays", ct.c_uint),
        ("geoms", ct.c_uint),
        ("nodes", ct.c_uint),
        ("meshes", ct.c_uint),
        ("shared", ct.c_uint),
        ("points", ct.c_uint),
        ("normals", ct.c_uint),
        ("bodies", ct.c_uint),
        ("linear", ct.c_uint),
    ]


def _escape_links(links):
    """Next node after skipping each subtree, for stackless depth-first traversal."""
    skip = np.full(len(links), -1, dtype=np.int32)
    # Preorder guarantees the parent's escape is known before either child.
    for node, (left, right) in enumerate(links[:, :2]):
        if left >= 0:
            skip[left] = right
            skip[right] = skip[node]
    return skip


def _mesh_nodes(mesh):
    """Pack lower/primitive and upper/escape into two 16-byte loads."""
    nodes = np.empty((len(mesh.links), 8), dtype=np.float32)
    nodes[:, :3] = mesh.lower
    nodes[:, 4:7] = mesh.upper
    leaves = mesh.links[:, 3] >= 0
    nodes.view(np.int32)[:, 3] = -1
    nodes.view(np.int32)[leaves, 3] = np.arange(leaves.sum(), dtype=np.int32)
    nodes.view(np.int32)[:, 7] = _escape_links(mesh.links)
    levels = np.zeros(len(nodes), dtype=np.int32)
    for node, parent in enumerate(mesh.links[:, 2]):
        if parent >= 0:
            levels[node] = levels[parent] + 1
    keep = leaves | (levels % 2 == 0)
    # Removing a binary level exposes up to four children per retained parent.
    # Map each exit to the first retained node at or after its old target.
    offsets = np.cumsum(keep, dtype=np.int32) - keep
    targets = nodes.view(np.int32)[:, 7]
    valid = targets >= 0
    targets[valid] = offsets[targets[valid]]
    return offsets[mesh.roots], nodes[keep]


def _mesh_triangles(mesh):
    ids = mesh.links[:, 3]
    triangles = mesh.points[mesh.triangles[ids[ids >= 0]]]
    return triangles


class HipContext:
    def __init__(self, envs, rays, index):
        self.module = Module(index)
        self.device = torch.device("cuda", index)
        self.envs = envs
        self.rays = rays

    def _upload(self, array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    def _empty(self, *shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def materialize(
        self, types, sizes, mesh_ids, body_ids, local_pos, local_quat, mesh, top, bodies
    ):
        self.geoms = len(types)
        self.nodes = len(top.links)
        self.meshes = len(mesh.roots)
        self.bodies = bodies
        # An infinite plane prevents pruning at the root. Keep sparse, bounded
        # scenes on the BVH path even for small geometry counts.
        self.linear = not self.meshes and self.geoms <= 6 and bool(np.any(types == 0))
        self.types, self.sizes, self.mesh_ids, self.body_ids, self.local_pos, self.local_quat = map(
            self._upload, (types, sizes, mesh_ids, body_ids, local_pos, local_quat)
        )
        self.centers = self._upload(mesh.centers)
        self.extents = self._upload(mesh.sizes)
        roots, nodes = _mesh_nodes(mesh)
        self.mesh = tuple(
            map(
                self._upload,
                (roots, _mesh_triangles(mesh), nodes),
            )
        )
        self.links = self._upload(top.links)
        self.top_skip = self._upload(_escape_links(top.links))
        self.leaves = self._upload(top.leaf_nodes)
        self.lower = self._empty(self.envs, self.nodes, 3)
        self.upper = self._empty(self.envs, self.nodes, 3)
        self.arrivals = self._empty(self.envs, self.nodes, dtype=torch.int32)
        self.enabled = self._upload(np.ones((self.envs, self.geoms), np.uint8))
        self.filters = [self._upload(np.ones(self.geoms, np.int32))]
        self.body_pos = self._upload(np.zeros((self.envs, bodies, 3), np.float32))
        quat = np.zeros((self.envs, bodies, 4), np.float32)
        quat[..., 0] = 1
        self.body_quat = self._upload(quat)
        self.pos = self._empty(self.envs, self.geoms, 3)
        self.mat = self._empty(self.envs, self.geoms, 9)
        self.error = self._upload(np.zeros(1, np.int32))
        self.seen = self._empty(self.envs, dtype=torch.int32)
        self.selected = self._empty(self.envs, dtype=torch.int32)
        self.all_rows = self._upload(np.arange(self.envs, dtype=np.int32))
        self._refit()

    def _refit(self):
        count = self.envs * self.geoms
        if not count:
            return
        self.module.clear(self.arrivals)
        self.module.launch(
            "refit_bvh",
            count,
            self.types,
            self.sizes,
            self.mesh_ids,
            self.centers,
            self.extents,
            self.enabled,
            self.pos,
            self.mat,
            self.links,
            self.leaves,
            self.lower,
            self.upper,
            self.arrivals,
            self.body_ids,
            self.local_pos,
            self.local_quat,
            self.body_pos,
            self.body_quat,
            self.bodies,
            self.geoms,
            self.nodes,
            self.meshes,
        )

    def update_pose(self, pos, quat, p0, p1, q0, q1):
        self.module.launch(
            "write_body_poses",
            self.envs * self.bodies,
            self.body_pos,
            self.body_quat,
            pos,
            quat,
            _Layout(p0, p1),
            _Layout(q0, q1),
            self.bodies,
        )
        self._refit()

    def update_geometry(self, sizes, pos, quat, enabled, mesh_ids, s0, s1, p0, p1, q0, q1):
        self.module.launch(
            "write_geometry",
            self.envs * self.geoms,
            self.sizes,
            self.local_pos,
            self.local_quat,
            self.enabled,
            self.mesh_ids,
            sizes,
            pos,
            quat,
            enabled,
            mesh_ids,
            _Layout(s0, s1),
            _Layout(p0, p1),
            _Layout(q0, q1),
            self.geoms,
        )
        self._refit()

    def upload_filter(self, mask):
        self.filters.append(self._upload(mask))
        return len(self.filters) - 1

    def trace(
        self,
        origins,
        directions,
        ids,
        distance,
        hit,
        geoms,
        points,
        normals,
        bodies,
        rows,
        minimum,
        maximum,
        shared,
        write_points,
        write_normals,
        write_bodies,
        filter_index,
        full,
    ):
        env_map = self.all_rows
        if not full:
            self.module.clear(self.seen)
            self.module.launch(
                "validate_ids", rows, ids, self.seen, self.selected, self.error, self.envs
            )
            env_map = self.selected
        params = _TraceParams(
            minimum,
            maximum,
            self.rays,
            self.geoms,
            self.nodes,
            self.meshes,
            shared,
            write_points,
            write_normals,
            write_bodies,
            self.linear,
        )
        self.module.launch(
            "trace_rays",
            rows * self.rays,
            params,
            origins,
            directions,
            env_map,
            self.types,
            self.sizes,
            self.mesh_ids,
            self.enabled,
            self.pos,
            self.mat,
            self.filters[filter_index],
            self.body_ids,
            self.links,
            self.lower,
            self.upper,
            *self.mesh,
            self.top_skip,
            distance,
            hit,
            geoms,
            points,
            normals,
            bodies,
            block=32 if shared and self.meshes else 128,
        )

    def take_validation_error(self):
        error = self.error.item()
        if error:
            self.module.clear(self.error)
        return error

    def close(self):
        self.module.close()

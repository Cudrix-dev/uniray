"""NVIDIA OptiX scene upload and native context."""

import numpy as np

from ...bvh import geom_type_codes
from .._gpu import NativeGpuRayCaster
from .native import OptixContext, load_native


class OptixRayCaster(NativeGpuRayCaster):
    backend_name = "optix"

    def _create_context(self, num_envs: int, num_rays: int, index: int) -> OptixContext:
        return OptixContext(num_envs, num_rays, index, load_native(index))

    def _upload_scene(
        self, scene, collision, mesh_data, geom_sizes, geom_mesh_ids, local_pos, local_quat
    ):
        triangle_counts = np.asarray(
            [mesh.indices.size // 3 for mesh in collision.meshes], dtype=np.int32
        )
        triangle_offsets = np.zeros(len(collision.meshes), dtype=np.int32)
        if len(triangle_counts) > 1:
            np.cumsum(triangle_counts[:-1], out=triangle_offsets[1:])
        self._native.materialize(
            geom_type_codes(collision),
            geom_sizes,
            geom_mesh_ids,
            scene.geom_body_ids.astype(np.int32),
            local_pos,
            local_quat,
            mesh_data.points,
            mesh_data.triangles,
            triangle_offsets,
            triangle_counts,
            scene.num_bodies,
            scene.num_geoms,
            len(collision.meshes),
        )


__all__ = ["OptixRayCaster"]

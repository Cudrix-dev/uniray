"""Native ROCm ray caster. HIP libraries are loaded only on construction."""

from dataclasses import replace

from unisim.errors import OptionalDependencyError

from ...bvh import build_bvh, empty_bvh, geom_type_codes, initial_scene_bounds
from .._gpu import NativeGpuRayCaster


class HipRayCaster(NativeGpuRayCaster):
    backend_name = "hip"
    _ray_capabilities = replace(NativeGpuRayCaster._ray_capabilities, supports_rebuild=True)

    def __init__(self, num_envs=1, num_rays=1, *, collision=None, device=None):
        try:
            import torch
        except ImportError as exc:
            raise OptionalDependencyError("HIP requires ROCm PyTorch") from exc
        if not torch.version.hip or not torch.cuda.is_available():
            raise OptionalDependencyError("HIP requires ROCm PyTorch and an available AMD GPU")
        if device is not None and str(device) == "cuda":
            device = None
        super().__init__(num_envs, num_rays, collision=collision, device=device)

    def _create_context(self, num_envs, num_rays, index):
        from .native import HipContext

        return HipContext(num_envs, num_rays, index)

    def _upload_scene(
        self, scene, collision, mesh_data, geom_sizes, geom_mesh_ids, local_pos, local_quat
    ):
        top = build_bvh(*initial_scene_bounds(collision)) if scene.num_geoms else empty_bvh()
        self._native.materialize(
            geom_type_codes(collision),
            geom_sizes,
            geom_mesh_ids,
            scene.geom_body_ids.astype("int32"),
            local_pos,
            local_quat,
            mesh_data,
            top,
            scene.num_bodies,
        )
        self._tensor_all_env_ids = self._native.all_rows


__all__ = ["HipRayCaster"]

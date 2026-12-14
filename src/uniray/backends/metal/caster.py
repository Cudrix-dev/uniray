"""Apple-silicon batch ray caster using native Metal and PyTorch MPS storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from unisim.errors import BackendError, UnsupportedCapabilityError
from unisim.perception.ray_query import (
    GeomType,
    PoseTensorView,
    RayCaster,
    RayCasterCapabilities,
    RayCollisionDescription,
    RayGeometryTensorView,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
    RayTraceTensorResult,
)

from ...bvh import (
    build_bvh,
    build_mesh_data,
    empty_bvh,
    geom_type_codes,
    initial_scene_bounds,
)
from ...tensor import (
    TensorResultCache,
    resolve_environment_rows,
    resolve_ray_batch,
    validate_pose_tensor,
)
from .native import load_native


class _MPSRayCasterCapabilities(RayCasterCapabilities):
    """Ray capabilities with an MPS device label on unisim-core 2.10.

    unisim-core 2.10's device-label grammar predates MPS and rejects it before
    the caster is constructed. This subclass preserves every semantic/profile
    invariant while extending only that grammar; it can be removed once the
    upstream contract accepts ``mps`` natively.
    """

    def __post_init__(self) -> None:
        if self.supports_tensor_geometry_sync and not self.supports_tensor_pose_sync:
            raise ValueError("supports_tensor_geometry_sync requires supports_tensor_pose_sync")
        if self.supports_tensor_rays and not self.supports_per_env_rays:
            raise ValueError("supports_tensor_rays requires supports_per_env_rays")
        if self.supports_tensor_normal and not self.supports_tensor_rays:
            raise ValueError("supports_tensor_normal requires supports_tensor_rays")
        if self.supports_tensor_normal and not self.supports_device_output:
            raise ValueError("supports_tensor_normal requires supports_device_output")
        if self.supports_device_output != bool(self.torch_devices):
            raise ValueError("torch_devices must be declared if and only if device output is used")
        if any(device != "mps" for device in self.torch_devices):
            raise ValueError("MPS ray capabilities accept only the 'mps' device label")
        if self.supports_device_output and self.stream_event_ownership != "caller":
            raise ValueError("device output requires caller stream/event ownership")


_POSITIVE_SIZE_DIMS = {
    GeomType.SPHERE: (0,),
    GeomType.BOX: (0, 1, 2),
    GeomType.CYLINDER: (0, 1),
    GeomType.CAPSULE: (0, 1),
    GeomType.ELLIPSOID: (0, 1, 2),
}


class MetalRayCaster(RayCaster):
    """Device-resident Metal caster with the same public semantics as Warp.

    Host work is restricted to validation and immutable cold-path BVH builds.
    Pose/geometry updates, top-level refit, traversal, and all outputs are
    enqueued on the caller's current MPS stream without host synchronization.
    """

    caster_type = "uniray"
    backend_name = "metal"
    _ray_capabilities = _MPSRayCasterCapabilities(
        supports_per_env_rays=True,
        supports_device_output=True,
        supports_tensor_pose_sync=True,
        supports_tensor_geometry_sync=True,
        supports_tensor_rays=True,
        torch_devices=("mps",),
        stream_event_ownership="caller",
        supports_hit_point=True,
        supports_tensor_normal=True,
        supports_geom_id=True,
        supports_body_id=True,
        supports_static_filter=True,
        supports_min_distance=True,
        supports_rebuild=True,
    )

    def __init__(
        self,
        num_envs: int = 1,
        num_rays: int = 1,
        *,
        collision: RayCollisionDescription | None = None,
        device: str | Any | None = None,
    ) -> None:
        for name, value in (("num_envs", num_envs), ("num_rays", num_rays)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if collision is not None and not isinstance(collision, RayCollisionDescription):
            raise TypeError("collision must be a RayCollisionDescription or None")
        if device is not None and str(device) not in ("mps", "mps:0"):
            raise ValueError(f"uniray Metal requires device='mps', got {device!r}")
        self._num_envs = num_envs
        self._num_rays = num_rays
        self._collision = collision
        self._device = "mps"
        self._scene: RaySceneDescription | None = None
        self._closed = False
        self._tensor_layout: tuple[str, ...] | None = None
        self._tensor_pose_device: str | None = None
        self._tensor_pos: Any | None = None
        self._tensor_quat: Any | None = None
        self._tensor_geometry: dict[str, Any] | None = None
        self._tensor_results = TensorResultCache()
        self._tensor_hit_geoms: Any | None = None
        self._tensor_all_env_ids: Any | None = None
        self._filter_indices: dict[RayTraceFilter, int] = {}
        self._native_module = load_native()
        self._native = self._native_module.MetalContext(
            num_envs, num_rays, self._native_module.__uniray_shader_source__
        )

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_rays(self) -> int:
        return self._num_rays

    def materialize(self, scene: RaySceneDescription) -> None:
        self._require_open()
        if self._scene is not None:
            raise BackendError(
                "uniray caster is already materialized; use rebuild() to replace the scene"
            )
        if not isinstance(scene, RaySceneDescription):
            raise TypeError("scene must be a RaySceneDescription")
        if self._collision is not None and self._collision.scene is not scene:
            raise ValueError(
                "collision descriptor does not match the bound scene; materialize collision.scene"
            )
        self._bind_scene(scene, self._collision)

    def rebuild(
        self,
        collision: RayCollisionDescription | None = None,
        *,
        scene: RaySceneDescription | None = None,
    ) -> None:
        """Replace scene geometry on the cold path, resetting poses to identity."""
        self._require_open()
        self._require_materialized()
        self._check_pending_env_id_error()
        if (collision is None) == (scene is None):
            raise ValueError("rebuild takes exactly one of collision= or scene=")
        if collision is not None:
            if not isinstance(collision, RayCollisionDescription):
                raise TypeError("collision must be a RayCollisionDescription")
            self._collision = collision
            self._bind_scene(collision.scene, collision)
        else:
            assert scene is not None
            if not isinstance(scene, RaySceneDescription):
                raise TypeError("scene must be a RaySceneDescription")
            self._bind_scene(scene, self._collision)

    def _bind_scene(
        self, scene: RaySceneDescription, collision: RayCollisionDescription | None
    ) -> None:
        if GeomType.MESH in scene.geom_types and collision is None:
            raise UnsupportedCapabilityError(
                "uniray mesh support requires a public RayCollisionDescription passed as "
                "create_ray_caster(..., collision=...) or rebuild(collision=...)"
            )
        if collision is not None:
            if (
                collision.scene.num_geoms != scene.num_geoms
                or collision.scene.num_bodies != scene.num_bodies
            ):
                raise ValueError(
                    "collision descriptor does not match the bound scene; bind the "
                    "collision.scene of the descriptor the caster was created or rebuilt with"
                )
            if (
                collision.scene.geom_types != scene.geom_types
                or collision.scene.body_names != scene.body_names
                or not np.array_equal(collision.scene.geom_body_ids, scene.geom_body_ids)
            ):
                raise ValueError(
                    "scene rebuild may change only geom sizes/local poses; geom types, "
                    "body mapping, body names, and mesh mapping must match the collision"
                )
        else:
            collision = RayCollisionDescription(scene=scene)
        self._collision = collision
        for geom_type, size in zip(scene.geom_types, scene.geom_sizes, strict=True):
            required = _POSITIVE_SIZE_DIMS.get(geom_type, ())
            if any(float(size[dim]) <= 0.0 for dim in required):
                raise ValueError(
                    f"uniray requires positive sizes for geom type '{geom_type.value}' "
                    f"dims {required}, got {tuple(size)}"
                )

        self._scene = scene
        self._tensor_layout = None
        self._tensor_pose_device = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._tensor_geometry = None
        self._tensor_results.clear()
        self._tensor_hit_geoms = None
        self._filter_indices.clear()

        num_envs = self._num_envs
        num_geoms = scene.num_geoms
        geom_sizes = np.broadcast_to(
            scene.geom_sizes.astype(np.float32), (num_envs, num_geoms, 3)
        ).copy()
        local_pos = np.broadcast_to(
            scene.geom_local_pos.astype(np.float32), (num_envs, num_geoms, 3)
        ).copy()
        local_quat = np.broadcast_to(
            scene.geom_local_quat.astype(np.float32), (num_envs, num_geoms, 4)
        ).copy()
        geom_mesh_ids = np.broadcast_to(
            collision.geom_mesh_ids.astype(np.int32), (num_envs, num_geoms)
        ).copy()
        mesh_data = build_mesh_data(collision.meshes)
        if num_geoms:
            top = build_bvh(*initial_scene_bounds(collision))
        else:
            top = empty_bvh()
        self._native.materialize(
            geom_type_codes(collision),
            geom_sizes,
            geom_mesh_ids,
            mesh_data.centers,
            mesh_data.sizes,
            scene.geom_body_ids.astype(np.int32),
            local_pos,
            local_quat,
            mesh_data.roots,
            mesh_data.points,
            mesh_data.triangles,
            mesh_data.lower,
            mesh_data.upper,
            mesh_data.links,
            top.links,
            top.leaf_nodes,
            scene.num_bodies,
            num_geoms,
            top.links.shape[0],
        )

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        self._require_open()
        scene = self._require_materialized()
        if self._tensor_layout is not None:
            raise BackendError("uniray caster tensor pose layout is already bound")
        if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
            raise TypeError("ray tensor body_names must be a sequence of strings")
        names = tuple(body_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise TypeError("ray tensor body names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"ray tensor body names must be unique: {names}")
        if names != scene.body_names:
            raise ValueError(
                f"ray tensor body_names must equal the scene body layout {scene.body_names}, "
                f"got {names}"
            )
        self._tensor_layout = names
        self._tensor_pose_device = "mps"

    def update_pose_tensor(self, pose: PoseTensorView) -> None:
        import torch

        self._require_open()
        self._require_materialized()
        layout = self._require_tensor_layout()
        if not isinstance(pose, PoseTensorView):
            raise TypeError("pose must be a PoseTensorView")
        if pose.body_names != layout:
            raise ValueError(
                f"ray tensor pose body order {pose.body_names} does not match bound layout {layout}"
            )
        pos = validate_pose_tensor(
            pose.pos_w,
            "pos_w",
            torch,
            device="mps",
            device_resolver=self._resolve_torch_device,
            expected_shape=(self._num_envs, len(layout), 3),
        )
        quat = validate_pose_tensor(
            pose.quat_w,
            "quat_w",
            torch,
            device="mps",
            device_resolver=self._resolve_torch_device,
            expected_shape=(self._num_envs, len(layout), 4),
        )
        self._tensor_pos = pos
        self._tensor_quat = quat
        self._native.update_pose(pos, quat, *pos.stride()[:2], *quat.stride()[:2])

    def update_geometry_tensor(self, geometry: RayGeometryTensorView) -> None:
        import torch

        self._require_open()
        scene = self._require_materialized()
        self._require_tensor_layout()
        if not isinstance(geometry, RayGeometryTensorView):
            raise TypeError("geometry must be a RayGeometryTensorView")
        values: dict[str, Any] = {}
        for name, tensor, components in (
            ("sizes", geometry.geom_sizes, 3),
            ("local_pos", geometry.geom_local_pos, 3),
            ("local_quat", geometry.geom_local_quat, 4),
        ):
            values[name] = validate_pose_tensor(
                tensor,
                f"geometry_{name}",
                torch,
                device="mps",
                device_resolver=self._resolve_torch_device,
                expected_shape=(self._num_envs, scene.num_geoms, components),
            )
        for name, dtype in (("enabled", torch.bool), ("mesh_ids", torch.int32)):
            value = getattr(geometry, f"geom_{name}")
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"ray tensor geometry_{name} must be a torch.Tensor")
            if value.dtype != dtype:
                raise TypeError(f"ray tensor geometry_{name} must have dtype {dtype}")
            expected = (self._num_envs, scene.num_geoms)
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"ray tensor geometry_{name} must have shape {expected}, "
                    f"got {tuple(value.shape)}"
                )
            if not value.is_contiguous():
                raise ValueError(f"ray tensor geometry_{name} must be contiguous")
            if self._resolve_torch_device(value.device, f"geometry_{name}") != "mps":
                raise ValueError(f"ray tensor geometry_{name} must live on mps")
            values[name] = value
        self._tensor_geometry = values
        self._native.update_geometry(
            values["sizes"],
            values["local_pos"],
            values["local_quat"],
            values["enabled"],
            values["mesh_ids"],
            *values["sizes"].stride()[:2],
            *values["local_pos"].stride()[:2],
            *values["local_quat"].stride()[:2],
        )

    def trace_tensor(
        self,
        ray_origins: Any,
        ray_directions: Any,
        max_distance: float,
        env_ids: Any | None = None,
        outputs: RayTraceOutputs | None = None,
        *,
        min_distance: float = 0.0,
        ray_filter: RayTraceFilter | None = None,
    ) -> RayTraceTensorResult:
        import torch

        self._require_open()
        self._require_materialized()
        self._require_tensor_layout()
        request = self._check_trace_outputs(outputs)
        minimum = self._check_trace_query(max_distance, min_distance, ray_filter)
        limit = self._resolve_max_distance(max_distance)
        if env_ids is None:
            if self._tensor_all_env_ids is None:
                self._tensor_all_env_ids = torch.arange(
                    self._num_envs, dtype=torch.int64, device="mps"
                )
            rows = self._tensor_all_env_ids
        else:
            rows = resolve_environment_rows(
                env_ids,
                torch,
                device="mps",
                num_envs=self._num_envs,
                device_resolver=self._resolve_torch_device,
            )
        origins, directions, shared = resolve_ray_batch(
            ray_origins,
            ray_directions,
            torch,
            device="mps",
            rows=rows.shape[0],
            num_rays=self._num_rays,
            device_resolver=self._resolve_torch_device,
        )
        result = self._tensor_results.get(
            torch,
            "mps",
            rows.shape[0],
            self._num_rays,
            request.hit_point,
            request.normal,
            request.geom_id,
            request.body_id,
        )
        if result.geom_id is None:
            if self._tensor_hit_geoms is None:
                self._tensor_hit_geoms = torch.empty(
                    (self._num_envs, self._num_rays), dtype=torch.int32, device="mps"
                )
            hit_geoms = self._tensor_hit_geoms[: rows.shape[0]]
        else:
            hit_geoms = result.geom_id
        if rows.shape[0] == 0:
            return result
        self._native.trace(
            origins,
            directions,
            rows,
            result.distance,
            result.hit,
            hit_geoms,
            result.hit_point if result.hit_point is not None else result.distance,
            result.normal if result.normal is not None else result.distance,
            result.body_id if result.body_id is not None else hit_geoms,
            rows.shape[0],
            float(minimum),
            float(limit),
            shared,
            request.hit_point,
            request.normal,
            request.body_id,
            self._filter_index(ray_filter),
        )
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._check_pending_env_id_error()
        self._closed = True
        self._scene = None
        self._collision = None
        self._tensor_layout = None
        self._tensor_pose_device = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._tensor_geometry = None
        self._tensor_results.clear()
        self._tensor_hit_geoms = None
        self._tensor_all_env_ids = None
        self._filter_indices.clear()
        self._native = None

    def _filter_index(self, ray_filter: RayTraceFilter | None) -> int:
        if ray_filter is None or not ray_filter.has_constraints():
            return 0
        cached = self._filter_indices.get(ray_filter)
        if cached is not None:
            return cached
        assert self._collision is not None
        mask = np.ascontiguousarray(ray_filter.geom_mask(self._collision), dtype=np.int32)
        index = int(self._native.upload_filter(mask))
        self._filter_indices[ray_filter] = index
        return index

    def _check_pending_env_id_error(self) -> None:
        if self._native is not None and self._scene is not None:
            if self._native.take_validation_error():
                raise ValueError(
                    "ray tensor environment IDs must be distinct and in range "
                    f"[0, {self._num_envs}); prior tensor trace detected an invalid ID"
                )

    def _resolve_torch_device(self, device: Any, name: str) -> str:
        if device.type != "mps":
            raise ValueError(f"ray tensor {name} must live on mps, got {str(device)!r}")
        return "mps"

    def _required_tensor_device(self) -> str:
        if self._tensor_pose_device is None:
            raise BackendError("uniray caster requires update_pose_tensor before tensor queries")
        return self._tensor_pose_device

    def _require_tensor_layout(self) -> tuple[str, ...]:
        if self._tensor_layout is None:
            raise BackendError("uniray caster requires bind_pose_layout before tensor queries")
        return self._tensor_layout

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("uniray caster is closed")

    def _require_materialized(self) -> RaySceneDescription:
        if self._scene is None:
            raise BackendError("uniray caster must be materialized before querying")
        return self._scene


__all__ = ["MetalRayCaster"]

"""Shared Torch-side validation and persistent output-buffer policy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from unisim.perception.ray_query import RayTraceTensorResult

TensorResultKey = tuple[int, bool, bool, bool, bool]


def has_non_overlapping_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Return whether positive axis strides map logical indices injectively."""
    active = sorted((stride, size) for size, stride in zip(shape, strides, strict=True) if size > 1)
    extent = 1
    for stride, size in active:
        if stride < extent:
            return False
        extent = (size - 1) * stride + 1
    return True


def validate_tensor(
    value: Any,
    name: str,
    torch: Any,
    *,
    device: str,
    device_resolver: Callable[[Any, str], str],
    expected_shape: tuple[int, ...] | None = None,
    require_contiguous: bool = True,
) -> Any:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"ray tensor {name} must be a torch.Tensor")
    if value.dtype != torch.float32:
        raise TypeError(f"ray tensor {name} must have dtype float32")
    if require_contiguous and not bool(value.is_contiguous()):
        raise ValueError(f"ray tensor {name} must be contiguous; caller materialization required")
    if device_resolver(value.device, name) != device:
        raise ValueError(f"ray tensor {name} must live on {device}, got {value.device}")
    if expected_shape is not None and tuple(value.shape) != expected_shape:
        raise ValueError(
            f"ray tensor {name} must have shape {expected_shape}, got {tuple(value.shape)}"
        )
    return value


def validate_pose_tensor(
    value: Any,
    name: str,
    torch: Any,
    *,
    device: str,
    device_resolver: Callable[[Any, str], str],
    expected_shape: tuple[int, ...],
) -> Any:
    value = validate_tensor(
        value,
        name,
        torch,
        device=device,
        device_resolver=device_resolver,
        expected_shape=expected_shape,
        require_contiguous=False,
    )
    shape = tuple(value.shape)
    strides = tuple(value.stride())
    if any(stride <= 0 for extent, stride in zip(shape, strides, strict=True) if extent > 1):
        raise ValueError(
            f"ray tensor {name} must have positive non-overlapping strides, "
            f"got shape {shape} with strides {strides}"
        )
    if strides[-1] != 1:
        raise ValueError(f"ray tensor {name} requires an innermost stride of 1")
    if not has_non_overlapping_strides(shape, strides):
        raise ValueError(
            f"ray tensor {name} must have positive non-overlapping strides, "
            f"got shape {shape} with strides {strides}"
        )
    return value


def resolve_environment_rows(
    env_ids: Any,
    torch: Any,
    *,
    device: str,
    num_envs: int,
    device_resolver: Callable[[Any, str], str],
) -> Any:
    if env_ids is None:
        return torch.arange(num_envs, dtype=torch.int64, device=device)
    if not isinstance(env_ids, torch.Tensor):
        raise TypeError("ray tensor env_ids must be a torch.Tensor or None")
    if env_ids.dtype != torch.int64 or env_ids.ndim != 1 or not bool(env_ids.is_contiguous()):
        raise TypeError("ray tensor env_ids must be a contiguous 1-D int64 tensor")
    if device_resolver(env_ids.device, "env_ids") != device:
        raise ValueError(f"ray tensor env_ids must live on {device}, got {env_ids.device}")
    return env_ids


def resolve_ray_batch(
    ray_origins: Any,
    ray_directions: Any,
    torch: Any,
    *,
    device: str,
    rows: int,
    num_rays: int,
    device_resolver: Callable[[Any, str], str],
) -> tuple[Any, Any, bool]:
    origins = validate_tensor(
        ray_origins,
        "ray_origins",
        torch,
        device=device,
        device_resolver=device_resolver,
    )
    directions = validate_tensor(
        ray_directions,
        "ray_directions",
        torch,
        device=device,
        device_resolver=device_resolver,
    )
    origin_shape = tuple(origins.shape)
    if origin_shape != tuple(directions.shape):
        raise ValueError(
            f"ray origins shape {origin_shape} does not match directions shape "
            f"{tuple(directions.shape)}"
        )
    allowed = ((num_rays, 3), (rows, num_rays, 3))
    if origin_shape not in allowed:
        raise ValueError(
            f"ray tensor batches must have one of shapes {allowed}, got {origin_shape}"
        )
    return origins, directions, origin_shape == (num_rays, 3)


class TensorResultCache:
    """Own result tensors keyed by row count and requested optional fields."""

    def __init__(self) -> None:
        self._results: dict[TensorResultKey, RayTraceTensorResult] = {}

    def get(
        self,
        torch: Any,
        device: str,
        rows: int,
        num_rays: int,
        hit_point: bool,
        normal: bool,
        geom_id: bool,
        body_id: bool,
    ) -> RayTraceTensorResult:
        key: TensorResultKey = (rows, hit_point, normal, geom_id, body_id)
        result = self._results.get(key)
        if result is None:
            distance = torch.empty((rows, num_rays), dtype=torch.float32, device=device)
            hit = torch.empty(distance.shape, dtype=torch.bool, device=device)
            result = RayTraceTensorResult(
                distance=distance,
                hit=hit,
                hit_point=(
                    torch.empty((*distance.shape, 3), dtype=torch.float32, device=device)
                    if hit_point
                    else None
                ),
                normal=(
                    torch.empty((*distance.shape, 3), dtype=torch.float32, device=device)
                    if normal
                    else None
                ),
                geom_id=(
                    torch.empty(distance.shape, dtype=torch.int32, device=device)
                    if geom_id
                    else None
                ),
                body_id=(
                    torch.empty(distance.shape, dtype=torch.int32, device=device)
                    if body_id
                    else None
                ),
            )
            self._results[key] = result
        return result

    def clear(self) -> None:
        self._results.clear()


__all__ = [
    "TensorResultCache",
    "has_non_overlapping_strides",
    "resolve_environment_rows",
    "resolve_ray_batch",
    "validate_pose_tensor",
    "validate_tensor",
]

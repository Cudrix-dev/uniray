"""uniray: device-resident batch ray casting for the UniSim contract.

The public factory selects native Metal for ``device='mps'`` / ``backend='metal'``
and NVIDIA Warp otherwise. Optional runtimes are imported only after selection;
OptiX is available explicitly on CUDA; HIP is a declared, fail-closed extension point.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from unisim.errors import OptionalDependencyError

if TYPE_CHECKING:
    from unisim.perception.ray_query import RayCaster

__version__ = "0.3.0"

#: The UniSim perception contract version this package was built against
#: (#632): the ``RayCaster`` interface, the descriptors it consumes, and the
#: body-pose plane it reads. ``unisim.create_ray_caster("uniray", ...)``
#: refuses a package built against another version.
UNISIM_PERCEPTION_CONTRACT_VERSION = 1

__all__ = ["UNISIM_PERCEPTION_CONTRACT_VERSION", "__version__", "create_ray_caster"]


def _resolve_backend(backend: str, device: Any | None) -> str:
    if not isinstance(backend, str):
        raise TypeError("backend must be 'auto', 'warp', 'metal', 'optix', or 'hip'")
    normalized = backend.lower()
    if normalized not in ("auto", "warp", "metal", "optix", "hip"):
        raise ValueError(
            f"unknown uniray backend {backend!r}; expected 'auto', 'warp', 'metal', "
            "'optix', or 'hip'"
        )
    is_mps = device is not None and str(device) in ("mps", "mps:0")
    if normalized == "auto":
        return "metal" if is_mps else "warp"
    if normalized == "metal" and device is not None and not is_mps:
        raise ValueError(f"backend='metal' requires device='mps', got {device!r}")
    if normalized == "warp" and is_mps:
        raise ValueError("backend='warp' does not accept MPS tensors; use backend='metal'")
    return normalized


def create_ray_caster(num_envs: int = 1, num_rays: int = 1, **kwargs: Any) -> RayCaster:
    """Create a uniray caster through the UniSim plugin entry point.

    ``backend='auto'`` preserves the existing Warp default and selects Metal
    when an MPS device is explicitly requested. Pass ``device='mps'`` on Apple
    silicon, or ``backend='metal'`` with no device argument. HIP is reserved
    and currently raises :class:`UnsupportedCapabilityError` on selection.
    """
    backend = _resolve_backend(kwargs.pop("backend", "auto"), kwargs.get("device"))
    if backend == "metal":
        if sys.platform != "darwin":
            raise OptionalDependencyError("uniray backend 'metal' requires macOS")
        from .backends.metal import MetalRayCaster

        return MetalRayCaster(num_envs=num_envs, num_rays=num_rays, **kwargs)
    if backend == "optix":
        from .backends.optix import OptixRayCaster

        return OptixRayCaster(num_envs=num_envs, num_rays=num_rays, **kwargs)
    if backend == "hip":
        from .backends.hip import HipRayCaster

        return HipRayCaster(num_envs=num_envs, num_rays=num_rays, **kwargs)

    try:
        import warp  # noqa: F401
    except ImportError as error:
        raise OptionalDependencyError(
            "ray caster backend 'warp' requires the optional dependency 'warp-lang>=1.15', "
            "which is not installed; install the 'uniray[warp]' extra or use "
            "device='mps' on Apple silicon"
        ) from error
    from .backends.warp import WarpRayCaster

    return WarpRayCaster(num_envs=num_envs, num_rays=num_rays, **kwargs)

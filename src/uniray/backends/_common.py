"""Small backend-neutral checks shared by cold-path descriptor adapters."""

from __future__ import annotations

from typing import Any


def require_rebuildable_caster(caster: Any) -> Any:
    """Accept either native runtime without importing its optional SDK."""
    from .metal import MetalRayCaster
    from .warp import WarpRayCaster

    if not isinstance(caster, (WarpRayCaster, MetalRayCaster)):
        raise TypeError(
            "caster must be a WarpRayCaster or MetalRayCaster, "
            f"got {type(caster).__name__}"
        )
    return caster


__all__ = ["require_rebuildable_caster"]

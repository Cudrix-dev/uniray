"""Reserved HIP backend.

The public factory knows this backend name so adding the implementation does
not require another API migration. Selection fails closed until native kernels
and Torch HIP stream interop are implemented.
"""

from typing import Any

from unisim.errors import UnsupportedCapabilityError


class HipRayCaster:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise UnsupportedCapabilityError(
            "ray caster backend 'hip' is reserved but not implemented; "
            "use backend='warp' on NVIDIA or backend='metal' on Apple silicon"
        )


__all__ = ["HipRayCaster"]

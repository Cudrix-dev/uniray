"""Profile HIP dispatch durations in microseconds with start/stop events."""

import collections
import ctypes as ct

import numpy as np
from benchmarks.bench_hip import _mesh_collision, _primitive_collision, run

from uniray.backends.hip.runtime import Module, _check

records = collections.defaultdict(list)
original = Module.launch


def profile(self, name, count, *args, **kwargs):
    hip = self.hip
    old = hip.hipModuleLaunchKernel

    def timed(fn, gx, gy, gz, bx, by, bz, sm, stream, params, extra):
        a, b = ct.c_void_p(), ct.c_void_p()
        for e in (a, b):
            _check(hip.hipEventCreate(ct.byref(e)), "event")
        records[name].append((hip, a, b))
        return hip.hipExtModuleLaunchKernel(
            fn,
            gx * bx,
            gy * by,
            gz * bz,
            bx,
            by,
            bz,
            ct.c_size_t(sm),
            stream,
            params,
            extra,
            a,
            b,
            0,
        )

    hip.hipModuleLaunchKernel = timed
    try:
        original(self, name, count, *args, **kwargs)
    finally:
        hip.hipModuleLaunchKernel = old


if __name__ == "__main__":
    Module.launch = profile
    try:
        scenes = [("mesh", _mesh_collision()), ("primitive", _primitive_collision())]
        for name, scene in scenes:
            records.clear()
            run(scene, 1024, 512, 30)
            for k, v in records.items():
                times = []
                for hip, a, b in v:
                    ms = ct.c_float()
                    _check(hip.hipEventElapsedTime(ct.byref(ms), a, b), "elapsed")
                    times.append(ms.value * 1000)
                    for e in (a, b):
                        hip.hipEventDestroy(e)
                print(name, k, "us", np.round(np.percentile(times[-30:], [10, 50, 90]), 3))
    finally:
        Module.launch = original

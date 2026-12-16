# uniray

[简体中文](README_zh.md)

`uniray` is a HIP-, Metal-, OptiX-, and Warp-accelerated, GPU-resident ray caster plugin for the
[UniSim](https://github.com/unilabsim/unisim) `RayCaster` contract
(`unisim.perception.ray_query`). It is constructed lazily through
`unisim.factory.create_ray_caster("uniray", ...)` and exposes only the Torch
lifecycle: `materialize` → `bind_pose_layout` / `update_pose_tensor` →
`trace_tensor` → `close`.

## Features

- Fixed `(num_envs, num_rays)` batches with per-environment BVH groups and
  persistent device buffers.
- Device pose sync from caller-owned `pos_w` and `wxyz` quaternion tensors,
  followed by BVH refit. The hot path does not parse XML or access
  `mujoco.MjData`.
- Analytic planes, spheres, boxes, cylinders, capsules, ellipsoids, static
  meshes, and height fields. Dynamic per-frame meshes fail closed.
- Shared and per-environment rays, geom/body/tag filters, inclusive
  `min_distance`, and optional world-space against-ray normals.
- Cold-path `rebuild(...)` for updated descriptors or `MjModel` without
  recreating the caster.
- Tensor-only host-free runtime: no NumPy pose updates, host ray inputs, or
  host result readback API. Caller-owned tensors stay on the current device
  and stream; invalid CUDA environment IDs are reported at the next cold
  boundary.

## Runtime backends

| Runtime | Selection | Status |
| --- | --- | --- |
| Native Metal | `device="mps"` or `backend="metal"` | Apple silicon; analytic geoms, two-level mesh BVH, dynamic refit, rich outputs |
| NVIDIA OptiX | `backend="optix"` | CUDA; hardware mesh traversal, analytic geoms, per-environment TLAS refit, rich outputs |
| NVIDIA Warp | `backend="warp"` / default | CUDA and CPU reference path |
| AMD HIP | `backend="hip"` | Linux ROCm PyTorch, HIPRTC, stackless two-level BVH and parallel refit |

Metal uses native compute kernels and zero-copy Torch MPS storage on the
caller's current stream. Host-built static topology, device-side parallel BVH
refit, persistent outputs, packet-strided poses, static filters, and cold-path
rebuild are supported. See [native backend architecture and the CUDA
trade-off](docs/native-backends.md).

## Scene adapters

| Profile | Entry points |
| --- | --- |
| MuJoCo `MjModel` | `uniray.backends.mjbatch.build_collision_description`, `rebuild_caster_from_model` |
| mujoco-warp | `uniray.backends.mjwarp.build_collision_description`, `create_ray_caster`, `rebuild_caster_from_mjwarp` |
| MotrixSim | `uniray.backends.motrix.build_collision_description` |

Each builder validates its model and delegates to the public UniSim
projection of its engine; uniray holds no engine-to-contract conversion of
its own, so a builder returns the descriptor the matching UniSim backend
serves. With a backend, skip the builders and bind the caster to the
backend's pose plane, the same code for every engine:

```python
import unisim
from unisim.perception import PerceptionStack

unisim.require_perception_support(
    backend.get_perception_capabilities(), "body_pose", "ray_collision"
)
stack = PerceptionStack(
    backend,
    ray_caster=lambda collision: unisim.create_ray_caster(
        "uniray", num_envs=256, num_rays=512, collision=collision, device="cuda"
    ),
    device="cuda",
)
backend.step_tensor(ctrl)
stack.publish()  # one pose-plane read; aliased on MJWarp, one packet on MuJoCo and Motrix
hits = stack.ray_caster.trace_tensor(origins, directions, 10.0)
stack.close()
```

See [docs/backends.md](docs/backends.md) for capability details and
[docs/perception-codesign.md](docs/perception-codesign.md) for the impact
assessment of the co-design on this repository.

## Install

Requires Python `>=3.11,<3.14`.

```bash
uv pip install uniray                 # Warp backend
uv pip install 'uniray[metal]'        # Apple Metal + Torch MPS
uv pip install 'uniray[optix]'        # NVIDIA OptiX + Torch CUDA
uv pip install 'uniray[hip]'          # AMD HIP + Torch ROCm
```

On Linux, install a ROCm build of PyTorch for your AMD GPU before installing
`uniray[hip]`. Select `backend="hip", device="cuda:0"` and verify the installation
with `uniray smoke-test --backend hip`.

OptiX is opt-in (`backend="optix"`, `device="cuda:0"`) and currently supports
Linux. The `manylinux_2_28_x86_64` wheel includes a prebuilt core and PTX shared
by CPython 3.11–3.13, so normal installs need neither `nvcc` nor a separate SDK
download. Other Linux environments use the universal source/JIT wheel and need
the CUDA toolkit; its cache is `~/.cache/uniray/optix`. A driver compatible with
OptiX 9.0 is required. Use `uniray info`, `uniray compile --backend optix`, and
`uniray smoke-test --backend optix` for installation diagnostics. Warp remains
the default. See the pose-refit performance trade-off in
[native backend architecture](docs/native-backends.md).

On Apple silicon, pass `device="mps"` (or `backend="metal"`) to the same
quickstart lifecycle. Release builds include native Apple-silicon wheels for
CPython 3.11–3.13. When the installed Python, PyTorch, and native-source
manifest match the wheel, the bridge loads directly and Xcode command-line
tools are not required. Other environments automatically use the cached source
build and require Xcode command-line tools and `ninja`.

```bash
uniray info          # show prebuilt compatibility and cache diagnostics
uniray compile       # explicitly load or build the native backend
uniray smoke-test    # trace a real ray through the installed Metal backend
```

The default JIT cache is `~/Library/Caches/uniray` on macOS. Set
`UNIRAY_CACHE_DIR` to override it, `UNIRAY_FORCE_JIT=1` to ignore prebuilt
binaries, or `UNIRAY_REQUIRE_PREBUILT=1` to fail instead of using JIT.

For development, clone with submodules and install the optional runtimes:

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniray.git
cd uniray
uv sync --extra warp --extra mujoco   # or just `uv sync` (the dev group includes all runtimes)
```

The MuJoCo and mujoco-warp extras use the MuJoCo 4.1 line and require Python
3.11 or newer. The pinned `third_party/unisim` submodule provides the
development contract.

## Quickstart

```python
import torch
import uniray
from unisim import PoseTensorView
from unisim.perception.ray_query import RayTraceFilter, RayTraceOutputs

collision = backend.get_ray_collision_description()
device = torch.device("cuda:0")

caster = uniray.create_ray_caster(
    num_envs=4, num_rays=64, collision=collision, device=device
)
caster.materialize(collision.scene)
caster.bind_pose_layout(collision.scene.body_names)
caster.update_pose_tensor(
    PoseTensorView(
        collision.scene.body_names,
        torch.as_tensor(body_pos, dtype=torch.float32, device=device),
        torch.as_tensor(body_quat, dtype=torch.float32, device=device),
    )
)
result = caster.trace_tensor(
    torch.as_tensor(origins, dtype=torch.float32, device=device),
    torch.as_tensor(directions, dtype=torch.float32, device=device),
    max_distance=10.0,
    min_distance=0.1,
    ray_filter=RayTraceFilter(excluded_body_ids=(attachment_body_id,)),
    outputs=RayTraceOutputs(normal=True),
)
print(result.distance, result.hit)
caster.close()
```

The same caster is available through
`create_ray_caster("uniray", num_envs=4, num_rays=64, collision=collision)`.

Result tensors are views into caster-owned device buffers reused by the next
`trace_tensor` call with the same profile. Copy results that must outlive that
call. `min_distance` is inclusive and `max_distance` is exclusive. A filtered
or too-near hit is a normal miss.

To randomize geometry between episodes, mutate the model and rebuild on the
cold path:

```python
from uniray.backends.mjbatch import rebuild_caster_from_model

model.geom_size[geom_id] = [0.5, 0.4, 0.3]
rebuild_caster_from_model(caster, model)
```

## Documentation and example

- [Native Metal architecture, HIP runtime, and CUDA evaluation](docs/native-backends.md)
- [Backends and capability audit](docs/backends.md)
- [Conformance and known semantics](docs/conformance.md)
- [Impact assessment of the UniSim perception co-design (#632)](docs/perception-codesign.md)
- [Benchmark vs mujoco-warp](docs/benchmark-mjwarp.md)
- [Release process](docs/release.md)

`examples/visualize_pointcloud.py` streams a world-frame hit-point cloud using
[viser](https://github.com/nerfstudio-project/viser):

```bash
uv sync --extra warp --extra mujoco --extra viz
uv run python examples/visualize_pointcloud.py --num-envs 4 --num-rays 512
```

## Development

```bash
make check
```

## License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). See
[NOTICE](NOTICE) for third-party attributions, including
[MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR) (MIT), from
which the ray-primitive intersections and BVH/AABB trace kernels in
`src/uniray/backends/warp/geometry.py` and `src/uniray/backends/warp/kernels.py`
are adapted.

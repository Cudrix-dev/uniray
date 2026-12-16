# uniray

[English](README.md)

`uniray` 是基于原生 HIP、Metal、OptiX 和 Warp、GPU 常驻的光线投射插件，实现
[UniSim](https://github.com/unilabsim/unisim) 的 `RayCaster` 契约
（`unisim.perception.ray_query`）。它通过
`unisim.factory.create_ray_caster("uniray", ...)` 惰性构造，只提供 Torch 生命周期：
`materialize` → `bind_pose_layout` / `update_pose_tensor` → `trace_tensor` → `close`。

## 功能

- 固定 `(num_envs, num_rays)` 批次，每环境独立 BVH 分组，设备 buffer 常驻。
- 直接读取调用方持有的 `pos_w` 和 `wxyz` 四元数 tensor，在设备端同步位姿并重构
  BVH；热路径不解析 XML，也不访问 `mujoco.MjData`。
- 支持解析平面、球、盒、圆柱、胶囊、椭球、静态 mesh 和高度场；逐帧动态 mesh
  fail closed。
- 支持共享和逐环境 ray、geom/body/tag 过滤、含下界 `min_distance`，以及可选的世界
  坐标系反向法线。
- 冷路径 `rebuild(...)` 可从更新后的 descriptor 或 `MjModel` 重新绑定几何，无需重建
  caster。
- 运行时只提供 tensor 路径：没有 NumPy 位姿更新、host ray 输入或 host 结果读回接口。
  调用方的 tensor 保持在当前设备和 stream 上；非法 CUDA 环境 ID 在下一个冷路径边界
  报告。

## 运行时后端

| 运行时 | 选择方式 | 状态 |
| --- | --- | --- |
| 原生 Metal | `device="mps"` 或 `backend="metal"` | Apple 芯片；解析图元、两层 mesh BVH、动态 refit、完整输出 |
| NVIDIA OptiX | `backend="optix"` | CUDA；硬件 mesh 遍历、解析图元、逐环境 TLAS refit、完整输出 |
| NVIDIA Warp | `backend="warp"` / 默认 | CUDA 和 CPU 参考路径 |
| AMD HIP | `backend="hip"` | Linux ROCm PyTorch，HIPRTC 编译、双层无栈 BVH、并行 refit |

Metal 使用原生 compute kernel 和 Torch MPS 零拷贝存储，在调用方当前队列执行。
支持主机静态建树、设备并行 BVH refit、持久输出、packet stride 位姿、静态过滤和
冷路径 rebuild。架构与 CUDA 取舍见 [原生后端设计](docs/native-backends.md)。

## 场景适配器

| 后端 | 入口 |
| --- | --- |
| MuJoCo `MjModel` | `uniray.backends.mjbatch.build_collision_description`、`rebuild_caster_from_model` |
| mujoco-warp | `uniray.backends.mjwarp.build_collision_description`、`create_ray_caster`、`rebuild_caster_from_mjwarp` |
| MotrixSim | `uniray.backends.motrix.build_collision_description` |

每个 builder 校验自己的模型，然后委托给对应引擎的 UniSim 公共投影；uniray 自身不持有任何
从引擎到契约的转换，因此 builder 返回的正是对应 UniSim 后端所提供的描述符。已有后端时无需
builder，直接把 caster 绑定到后端的 pose plane，所有引擎用同一段代码：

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
stack.publish()  # 一次 pose-plane 读取；MJWarp 上为别名，MuJoCo 与 Motrix 上为一个 packet
hits = stack.ray_caster.trace_tensor(origins, directions, 10.0)
stack.close()
```

能力细节见 [docs/backends.md](docs/backends.md)，本次 co-design 对本仓库的影响评估见
[docs/perception-codesign.md](docs/perception-codesign.md)。

## 安装

要求 Python `>=3.11,<3.14`。

```bash
uv pip install uniray                 # Warp 后端
uv pip install 'uniray[metal]'        # Apple Metal + Torch MPS
uv pip install 'uniray[optix]'        # NVIDIA OptiX + Torch CUDA
uv pip install 'uniray[hip]'          # AMD HIP + Torch ROCm
```

Linux 上使用 AMD GPU 时，请先安装支持目标显卡的 ROCm 版 PyTorch，再安装
`uniray[hip]`。显式传入 `backend="hip", device="cuda:0"`，运行
`uniray smoke-test --backend hip` 验证安装。

OptiX 通过 `backend="optix"`、`device="cuda:0"` 显式启用，目前支持 Linux。
`manylinux_2_28_x86_64` wheel 自带 CPython 3.11–3.13 共用的预编译核心和 PTX，
常规安装不需要 `nvcc`，也无需单独下载 SDK。其他 Linux 环境使用 universal
源码/JIT wheel，需要 CUDA 工具链，缓存位于 `~/.cache/uniray/optix`。驱动需兼容
OptiX 9.0。可用 `uniray info`、`uniray compile --backend optix` 和
`uniray smoke-test --backend optix` 检查安装。默认后端仍是 Warp；逐环境姿态
refit 的性能取舍见 [原生后端设计](docs/native-backends.md)。

Apple 芯片上沿用同一个生命周期，传入 `device="mps"`（或 `backend="metal"`）即可。
发布流程为 CPython 3.11–3.13 构建 Apple 芯片原生 wheel。当 Python、PyTorch
和原生源码清单与 wheel 匹配时，直接加载预编译桥接库，不需要 Xcode 命令行工具。
其他环境自动使用带缓存的源码构建，需要 Xcode 命令行工具和 `ninja`。

```bash
uniray info          # 查看预编译兼容性与缓存诊断
uniray compile       # 显式加载或构建原生后端
uniray smoke-test    # 通过已安装的 Metal 后端执行真实求交
```

macOS 默认 JIT 缓存位于 `~/Library/Caches/uniray`。可通过
`UNIRAY_CACHE_DIR` 修改位置，通过 `UNIRAY_FORCE_JIT=1` 忽略预编译库，
或通过 `UNIRAY_REQUIRE_PREBUILT=1` 禁止 JIT 回退。

开发时请连同子模块克隆并安装可选运行时：

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniray.git
cd uniray
uv sync --extra warp --extra mujoco   # 或仅 `uv sync`（dev 组已包含所有运行时）
```

MuJoCo 和 mujoco-warp extra 使用 MuJoCo 4.1 依赖线，要求 Python 3.11 或更新版本。
`third_party/unisim` 子模块固定开发契约。

## 快速上手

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

也可以通过 `create_ray_caster("uniray", num_envs=4, num_rays=64,
collision=collision)` 构造同一个 caster。

结果 tensor 是 caster 持有的设备 buffer 的视图，下一次相同 profile 的
`trace_tensor` 会复用它们；需要跨调用保留结果时请自行复制。`min_distance` 为含下界，
`max_distance` 为不含上界；被过滤或过近的命中视为正常未命中。

若要在 episode 之间随机化几何，请在冷路径修改模型并重建：

```python
from uniray.backends.mjbatch import rebuild_caster_from_model

model.geom_size[geom_id] = [0.5, 0.4, 0.3]
rebuild_caster_from_model(caster, model)
```

## 文档与示例

- [原生 Metal 架构、HIP 后端与 CUDA 评估](docs/native-backends.md)
- [后端与能力审计](docs/backends.md)
- [一致性与已知语义](docs/conformance.md)
- [UniSim 感知 co-design 的影响评估（#632）](docs/perception-codesign.md)
- [与 mujoco-warp 的基准对比](docs/benchmark-mjwarp.md)
- [发布流程](docs/release.md)

`examples/visualize_pointcloud.py` 使用
[viser](https://github.com/nerfstudio-project/viser) 将世界坐标系下的命中点云推流到
浏览器：

```bash
uv sync --extra warp --extra mujoco --extra viz
uv run python examples/visualize_pointcloud.py --num-envs 4 --num-rays 512
```

## 开发

```bash
make check
```

## 许可证

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。第三方归属见
[NOTICE](NOTICE)，包括 [MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR)
（MIT）；`src/uniray/backends/warp/geometry.py` 与 `src/uniray/backends/warp/kernels.py`
中的光线-图元求交与 BVH/AABB 追踪 kernel 即改编自该项目。

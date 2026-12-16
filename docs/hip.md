# AMD HIP 射线后端

## 使用

在 Linux 上先安装支持目标 GPU 的 ROCm 版 PyTorch。确认
`torch.version.hip` 非空且 `torch.cuda.is_available()` 为真。在仓库根目录执行：

```bash
python -m pip install '.[hip]'
uniray info
uniray compile --backend hip
uniray smoke-test --backend hip
```

```python
import uniray

caster = uniray.create_ray_caster(
    backend="hip", device="cuda:0",
    num_envs=256, num_rays=512, collision=collision,
)
try:
    caster.materialize(collision.scene)
    caster.bind_pose_layout(collision.scene.body_names)
    caster.update_pose_tensor(pose)
    result = caster.trace_tensor(origins, directions, 10.0)
finally:
    caster.close()
```

ROCm 沿用 PyTorch 的 `cuda` 设备名称。显式选择 `hip`，默认选择策略保持不变。
运行时优先使用 Torch 自带的 `libhiprtc.so` 和 `libamdhip64.so`，也可以使用动态
链接器可发现的兼容库。首次构造时按 GPU 架构编译，编译结果缓存在当前进程内。
CLI 的 compile 命令验证编译和加载，不会为其他进程预热缓存。

位姿和几何更新、包围盒更新、双层 BVH 遍历以及输出写入均在调用方当前流上执行。
跨流访问同一个 caster 时由调用方建立依赖。相同查询配置复用输出，需要历史结果时请复制。
显式传入的环境 ID 必须互异且在合法范围内，设备端发现的异常会在 rebuild 或 close 时报告。
支持切换已有网格资产，改变顶点或拓扑需 rebuild。

## Radeon 890M 实测

最新结果见 [HIP 内核分析、逐项优化与 ABBA 对照](hip-profile.md)。

### 优化前的基线（605dee8）

AMD Ryzen AI 9 HX PRO 370，Radeon 890M 核显，Linux x86_64，Python 3.12，
PyTorch 2.9.1+rocm6.3，HIP 6.3，UniSim Core 2.11.1。
HIPRTC 目标为原生 `gfx1150`，未设置 `HSA_OVERRIDE_GFX_VERSION`。
该机现有 PyTorch wheel 缺少部分 gfx1150 预编译算子，直接在 GPU 上执行
`torch.rand` 等操作可能报 invalid device function。基准在 CPU 生成固定输入后上传，
计时期间只调用 UniRay 及设备事件。完整训练需另行验证所用 PyTorch 算子。

每个环境 512 条共享射线，距离范围 [0.1, 10)，输出距离和命中标志。解析场景含平面、
球、盒、圆柱、胶囊和椭球各一个。网格场景含平面和四个共享球网格的实例，每实例
960 个三角形。两者均为每环境一个刚体。动态模式在两组预加载位姿之间交替，
每步更新位姿并 refit，再执行查询。每种配置预热 10 次、采样 50 次。

| 场景 | 环境数 | 仅查询均值 ms | 动态均值 ms | 动态 P95 ms | 动态流事件均值 ms | 动态百万射线/s |
|---|---:|---:|---:|---:|---:|---:|
| 解析几何 | 64 | 0.092 | 0.129 | 0.189 | 0.109 | 254.869 |
| 解析几何 | 256 | 0.241 | 0.264 | 0.299 | 0.246 | 496.528 |
| 解析几何 | 1024 | 0.592 | 0.574 | 0.640 | 0.555 | 913.695 |
| 解析几何 | 4096 | 2.051 | 2.131 | 2.357 | 2.109 | 984.142 |
| 三角网格 | 64 | 0.605 | 0.592 | 0.603 | 0.571 | 55.374 |
| 三角网格 | 256 | 1.984 | 2.009 | 2.034 | 1.987 | 65.237 |
| 三角网格 | 1024 | 7.655 | 7.700 | 7.787 | 7.680 | 68.092 |
| 三角网格 | 4096 | 30.300 | 30.644 | 31.035 | 30.626 | 68.435 |

均值和 P95 采用逐步同步的主机计时，包含 Python 调用和等待。流事件计时包含两次
事件之间的排队间隔。吞吐量按动态平均耗时计算。冷启动、场景构建、输入准备、
物理仿真和结果读回均不计入。不同用例独立采样，短调用受频率及调度波动影响。
此数据只代表该机和给定场景，无法直接推算多刚体机器人或任意地形的速度。

## 复现

在仓库根目录、装好项目及测试依赖的环境执行。跨后端测试使用 Warp CPU 作为参考。
`test_optix.py` 根据 PyTorch 构建选择原生 HIP 或 OptiX。

```bash
python -m pytest -q tests/test_hip.py tests/test_optix.py tests/test_bvh.py
python -m benchmarks.bench_hip --envs 64 256 1024 4096 --rays 512 --iters 50
```

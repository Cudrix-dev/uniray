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

## 复现

在仓库根目录、装好项目及测试依赖的环境执行。跨后端测试使用 Warp CPU 作为参考。
`test_optix.py` 根据 PyTorch 构建选择原生 HIP 或 OptiX。

```bash
python -m pytest -q tests/test_hip.py tests/test_optix.py tests/test_bvh.py
python -m benchmarks.bench_hip --envs 64 256 1024 4096 --rays 512 --iters 50
```

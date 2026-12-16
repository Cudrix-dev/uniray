# Radeon 890M 的 HIP 内核分析和 ABBA 对照

基线为 `605dee8`，最终代码为 `417ac0f`。最明显的收益来自同一组线程在相邻环境中处理相同的射线。
不同环境的场景差异越大，遍历路径越难保持一致。不能用共享射线的加速比预测独立射线。

## 最终对照

每环境 512 条射线。每个版本每轮两个区块，4096 环境每区块 6 步，1024 环境每区块 10 步。
耗时包括位姿更新和查询。胜出指 B 版本本轮平均耗时较小。

| 环境数 | 场景 | A 基线 ms | B 最终 ms | 配对降幅 | B 胜出 |
|---:|---|---:|---:|---:|---:|
| 4096 | mesh | 30.991 | 3.793 | 87.7% | 5/5 |
| 4096 | varying | 25.200 | 10.078 | 59.9% | 5/5 |
| 4096 | independent | 29.127 | 17.346 | 40.5% | 5/5 |
| 4096 | grid | 12.640 | 2.418 | 80.9% | 5/5 |
| 4096 | primitive | 1.971 | 0.940 | 52.1% | 5/5 |
| 1024 | mesh | 7.672 | 0.983 | 87.2% | 5/5 |
| 1024 | varying | 7.181 | 2.775 | 61.4% | 5/5 |
| 1024 | independent | 7.948 | 4.614 | 42.0% | 5/5 |
| 1024 | grid | 3.566 | 0.714 | 80.0% | 5/5 |
| 1024 | primitive | 0.575 | 0.291 | 49.6% | 5/5 |
| 1024 | primitive-varying | 0.548 | 0.306 | 44.1% | 4/5 |
| 1024 | primitive-grid | 0.376 | 0.252 | 33.3% | 5/5 |
| 1024 | primitive-sparse | 0.286 | 0.276 | 1.9% | 4/5 |
| 1024 | terrain | 3.177 | 0.751 | 76.4% | 5/5 |
| 1024 | terrain-independent | 3.374 | 1.903 | 43.6% | 5/5 |

稀疏解析场景变化很小，不计为稳定加速。对照标签为 release1024、release4096。

## 采集与计时

在 Radeon 890M、原生 gfx1150、Linux、PyTorch 2.9.1+rocm6.3 上执行，环境变量
`HSA_OVERRIDE_GFX_VERSION` 未设置。使用 HIPRTC 编译，测试均在同一 GPU 上串行运行。
机器没有 rocprof，Torch Profiler 在这套环境中只记录到主机 API。为取得设备侧时间，
[分派分析脚本](../benchmarks/profile_hip.py) 将启动改为 hipExtModuleLaunchKernel，
使用每次分派的起止事件，取最后 30 个样本的中位数。常规 ABBA 不启用该插桩。
没有取得硬件缓存命中率、带宽或实际占用率计数器。

基线 1024×512 共享网格射线的 trace_rays 用时 7494 µs，位姿写入、几何变换和
refit 分别为 5、12、46 µs。查询占这四个内核耗时之和的约 99%。单独的计数实验中，
512 条固定射线平均访问 49.1 个网格节点，测试 3.8 个三角形。每 32 条连续射线
中最忙的线程平均访问 127.7 个节点、测试 14.7 个三角形。这是工作量差异的指标，
不能直接换算为硬件利用率。

[ABBA 脚本](../benchmarks/abba_hip.py) 在同一进程加载两个源码目录。每个场景先比较
两组位姿、基础与完整输出，整数和布尔值精确一致，浮点绝对误差上限 1e-5。
每个版本交替预热 10 次，每个区块另预热 4 次。每步更新位姿并查询后同步设备，
用主机墙钟计时，包含 Python 提交和等待。排除构建、输入生成和读回。每轮取
A1、A2 的均值与 B1、B2 的均值，分别跨轮取中位数。降幅是各轮 1−B/A 的中位数，
所以与两列中位数的比值可能稍有差异。每轮原始区块均值见 [CSV](hip-abba.csv)。

场景每环境一个刚体。mesh 为平面加四个共享球网格实例，varying 增加各环境独立的
X 平移。independent 为逐环境扰动的起点，方向相同。grid 是竖直向下的规则扫描。
terrain 使用 8192 个三角形的波状地面。primitive 包含平面及五种解析体，
primitive-sparse 为八个分散的胶囊。冷路径和多刚体成本需在目标场景另测。

最终版 1024×512 网格的查询中位数为 859 µs，融合后的变换和 refit 为 42 µs，位姿写入为 2.9 µs。
同规模解析场景的查询从 486 µs 降至 225 µs。分派计时与端到端 ABBA 是两组独立实验。

## 逐项实验

下列每行比较当前基线与一个改动，百分比为指定场景的配对耗时降幅，不能相加。
筛选用 3 轮，进入主线的改动以 5 或 7 轮验证。

| CSV 实验名 | 变更与取舍 | 代表结果 |
|---|---|---|
| wave | 32 个相邻环境共享同一射线。仅在选中行数为 32 的倍数且有网格时启用 | mesh 81.2%，varying 31.2% |
| compact | 将网格节点的两个界限、叶编号和跳转索引压到 32 字节 | independent 33.3% |
| vertices / repeatVertices | 按叶顺序存储顶点，消除索引寻址，保留原始浮点求交路径 | independent 8.6%，复测 7/7 |
| realSah | 16 桶 SAH 仅用于 HIP 网格。960 个三角形的构建中位数从 12.8 增至 29.6 ms | independent 9.9% |
| shared32 | 仅共享网格用 32 线程块，独立射线保留 128 | varying 6.5% |
| wide4 / wideRepeat | 折叠相邻两层，保留叶顺序和各资产出口 | varying 4.4%，复测 7/7 |
| smallFuse / fuse | 位姿变换合入叶节点 refit，少一次启动 | 64 环境 mesh 6.0%，1024 环境约持平 |
| plane | 含平面、无网格资产、至多 6 个解析体时直接遍历 | primitive 33.0% |
| special | 单独编译直接遍历内核，仅为最终命中计算法线 | primitive 再降 20.3%，7/7 |

### 未采用的方向与对照

- 预计算边向量改变了浮点路径。在 varying 的 524288 个结果中有一条距离相差约 0.198，数值检查中止，未计入有效性能结果。顶点展开方案保留原始坐标，代价是每个三角形存储 36 字节顶点，减少共享。
- leaf2/4/8 将多个三角形合成一叶。独立射线分别慢约 12%、32%、73%。wide8 在随机共享、独立射线上都慢约 5%。
- block32/64/256/512 用不同线程块和原先的 128 比较。mesh32 统一给网格用 32，独立射线慢 2.2%。pv 将跨环境重排推广到解析体，竖直网格扫描慢约 34%。
- near 尝试用已有命中距离收紧后续网格遍历上限，独立射线慢 5.4%。top、top2、axis、axisRepeat、axis2 将方向倒数预计算扩展到顶层并测试平行轴特例，部分场景明显回退。
- fast / fastRepeat 无条件对小场景直接遍历，稀疏胶囊场景慢 57.6%，因此限定启用条件。norefit 另行跳过直接遍历场景的 refit，没有稳定收益。
- all1024、all4096 和 sparseRepeat 对比初始版本与 7d49ecf。稀疏场景复测慢 2.3%，促成 special 的独立内核。sparseSpecial 为初始版本与独立内核版的额外对照。
- 这些实验聚焦当前 HIP 软件遍历。没有测硬件 HIP RT、原生高度场表示、静动态分树和多刚体真实训练负载。

## 复现

在安装好 ROCm PyTorch、UniSim 和当前项目的 Linux 环境中，从含两个提交的仓库根目录运行。
脚本参数为两个版本的 src 目录。只需换成相邻提交即可复查单项收益。

```bash
set -e
tmp=$(mktemp -d)
for rev in 605dee8 417ac0f; do
    mkdir "$tmp/$rev"
    git archive "$rev" src | tar -xf - -C "$tmp/$rev"
done
export PYTHONPATH="$tmp/417ac0f/src:${PYTHONPATH:-}"
python -m benchmarks.profile_hip
python -m benchmarks.abba_hip "$tmp/605dee8/src" "$tmp/417ac0f/src" \
    --envs 4096 --iters 6 --rounds 5 --scenes mesh varying independent grid primitive
python -m benchmarks.abba_hip "$tmp/605dee8/src" "$tmp/417ac0f/src" \
    --envs 1024 --iters 10 --rounds 5 --scenes mesh varying independent grid \
    primitive primitive-varying primitive-grid primitive-sparse terrain terrain-independent
```

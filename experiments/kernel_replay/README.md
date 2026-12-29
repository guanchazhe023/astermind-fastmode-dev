# GLM-5.3 的 Kernel 级回放实验

在仓库根目录通过 batch.sh 显式启动。普通 Fast Mode 和 Detail 的入口保持不变。回放使用 Fast 的事件队列、原生 vLLM 0.30 调度及独立 Cell 通信域，由单独的 SysPrism 进程提供计算时间。每次运行使用新的输出前缀。

## 在 Linux 上跑一次短窗

使用 Python 3.12 与本仓库 Fast 运行依赖、vLLM 0.30 源码（ced6857），以及独立的 SysPrism dev 8f3e0dcb44fe2b7f92a9d9f563b84b6c2242a30a 源码树。需要还原 Git LFS 文件。回放按内容指纹核验 src、evaluation、configs、microbench 和 launch_data。仓库内的裁剪版不满足此依赖。以下两个源码目录使用绝对路径。

```bash
export SYSPRISM_SRC=/path/to/midlayer_hw_model
export ORBITServe_VLLM030_SOURCE=/path/to/vllm
export PYTHON="$(command -v python3)"
K=experiments/kernel_replay
for tree in astermind/engine/compute/upstream "$SYSPRISM_SRC"; do
    (cd "$tree" && mkdir -p build && cc -O3 -fPIC -shared -o build/lru_sim.so src/kernel/csrc/lru_sim.c)
done
"$PYTHON" -m astermind.engine.comm.flow_allocator
"$PYTHON" -B -m unittest experiments.kernel_replay.test_replay experiments.kernel_replay.test_moe_reuse experiments.kernel_replay.test_preparation
export GLM53_CATALOG_DIR="$(mktemp -d)"
out="$(mktemp -d)"
for pp in 2 4; do
    bash "$K/run.sh" catalog "$GLM53_CATALOG_DIR/t8-p$pp.json" --tp 8 --pp "$pp" \
        --widths 1,2,3,4 --chunk-widths 1,2
    for mode in native burst; do
        bash "$K/batch.sh" 8 "$pp" "$out/$pp-$mode" --scheduler "$mode" \
            --workload "$K/workloads/four.json"
    done
    "$PYTHON" "$K/review.py" "$out/$pp-native" "$out/$pp-burst"
done
```

four.json 包含 4 条合成请求，覆盖 Prefill、Mixed、完整分块、尾块及 Decode。另可用 arrivals.json 检查短间隔到达，或用 interrupt.json 加 --prefix-caching --summary --delivery first_then_rest 检查 KV 页边界。要预生成宽度 1 至 64，改用 --widths all。模型、源码、硬件、并行布局或 KV 几何变化后需要重新生成。默认表目录为仓库根目录下的 catalog。未命中的形状在线构建。TP1 和 TP2 的非 Decode 用完整 78 层时间线。

## dev 原生预测准备缓存

`ordered` 回放默认启用。每个完成源码校验的计算进程为固定模型、硬件和部署持有一个 `PredictionPreparation`。每批单独进入 `prediction_cache_scope`，只跨批保留 dev 标记为可复用的构建结构，退出时释放该作用域内的临时价格和绑定。连续 Decode 仍按步串行求价，原有 Attention 和 MoE 精确缓存的判定不变。完整 78 层对照以及 TP1、TP2 的非 Decode 回退仍走原路径。切换源码或部署需重启计算进程。

该开关独立于 MoE 加速。现有 PR #3 离线目录可直接使用。查看 `.worker` 中的 `prediction_preparation` 确认配置。按上节准备环境后可进行逐批对照。

```bash
GLM53_PREDICTION_PREP=0 bash "$K/batch.sh" 8 2 "$out/prep-off" --workload "$K/workloads/four.json"
GLM53_PREDICTION_PREP=1 bash "$K/batch.sh" 8 2 "$out/prep-on" --workload "$K/workloads/four.json"
"$PYTHON" "$K/review.py" "$out/prep-off" "$out/prep-on"
```

## MoE 加速与对照

`batch.sh` 默认在每个 Batch 用当前步号和 TP 布局生成 Rank 0 的专家计数，所有 PP 段共用它。下一批重新采样，即使请求和 Batch Size 没变。切到 `--expert-scope stage` 时，各段仍用自己的 Rank。两种路由都支持以下加速，完整 78 层的 `strict.sh` 保持原样。

- 对至少 128 个 Token 的均匀路由，用 C 按 dev 的种子、组 ID、Token 序号和抽样顺序统计专家负载。每个 Token 从 256 个专家中无放回选 8 个。较小输入及非均匀分布走 dev。Linux 需要 C 编译器和 OpenSSL 开发文件（如 libssl-dev），编译或加载失败会告警并回到 Python。查看 .worker 中的 native_routes 可确认本地实现是否就绪。
- 同一个计算设备实例内，FP8 量化、填充、激活和求和各保留最近 4 个不同输入的结果。命中要求完整 KernelSpec 相等，包括形状、数据类型、启动配置、属性和内存上下文。W1、W2 和依赖分布的对齐操作仍由 dev 求价。Attention 不经过该缓存。用 --independent-moe 做逐段对照时同时禁用子 Kernel 缓存。
- 切换版本请重新生成离线目录。TP1、TP2 建表时省略 --chunk-widths，非默认布局需传入对应的 --block-count。两项优化均适用于当前回放支持的 TP/PP，仍限定 H200、DP1、EP1。

以下命令用相同离线目录验证开关前后的逐批结果。先按上节准备环境和目录。

```bash
GLM53_MOE_FAST=0 bash "$K/batch.sh" 8 2 "$out/before" --workload "$K/workloads/four.json"
GLM53_MOE_FAST=1 bash "$K/batch.sh" 8 2 "$out/after" --workload "$K/workloads/four.json"
"$PYTHON" "$K/review.py" "$out/before" "$out/after"
```

## 如何解释结果

- 支持 GLM-5.3 FP8、H200、DP1、EP1。离线保存三类层的静态项、动态 Kernel 规格与真实层累加顺序。Decode 按有序 KV 和 TopK 更新 Attention。完整 KV 相同才可复用该项。MoE 按步号与 Token 数采样。计算使用 dev 的 two_step 估时。没有整批时间缓存、单请求恒价、Kernel 插值或自写 Attention 公式。
- batch.sh 默认让各段共享本批 Rank 0 的专家分布。只在同一批内合并完整有效规格、硬件、启动配置和并发标记相同的专家调用。保留各段物理层数和 PP 收发。冷建图仍会执行原生求价。**共享负载是额外的路由假设，会改变相对 dev 的预测。** 用 --independent-moe 比较相同负载逐段求价，用 --expert-scope stage 恢复 dev 分段采样。three.sh 使用逐段采样和逐批原生调度。strict.sh 的参数为输出前缀、--tp、--pp 和 --workload，使用完整 78 层，默认原生调度。
- 连续 Decode 每批仍计算动态延时。仅在活跃队列、输出和 KV 容量允许时推进，最多 32 批，严格停在全局事件和网络边界前。临界预测仅供紧接着的同一次调度消费，要求开始时刻、步号、有序请求和输入行完全一致。带前缀缓存时，保留完整存储记录会退回原生调度。
- 计算与通信串行，设备内复制计入计算。跨 Rank 传输仅由外层计时。每段一星，TP 同星，星内解析，星间流级竞争。只在无背景流的独立 Cell 内、同一网络版本及同一载荷下复用解。网络版本变化清缓存。未覆盖共享跨 Cell 瓶颈或单批跨网络变更。
- review.py 比较逐批输入、预测、通信时长、KV 事件数和完成时刻等，也检查请求与事件结果。对照要求开启逐批记录。ms_batch 是仿真主循环的 CPU 墙钟耗时，cold_s 单列初始化，预建目录耗时另计。相等只代表给定仿真输入的对照结果，无法验证硬件精度。

调度复用了 jiateng 的稳定调度和 KV 页边界检查，临界步转交与存储模式的单步推进参考 Huangjinwen-Decode-PM 的 d246b48。

# Fast Mode 与 Decode 回放

本分支先看[集成配置与验证](INTEGRATION.md)。普通场景默认沿用 Explainable。以下说明对应实验入口或显式选用 `fast_backend="unsure"` 的场景。Detail 继续使用原来的计算流程。Fast 限 GLM-5.3 FP8、H200、vLLM 0.30、固定路由种子 20261225 和 SysPrism 5a4509d。旧的计算近似开关、内核表和环境变量 `ASTERMIND_PARALLEL`、`ASTERMIND_SYSPRISM_REPLAY` 不再选择预测器。

先看 [共享 MoE 和连续 Decode 的短窗验证](SHARED_DECODE.md)。同构 TP 默认按批次统一专家负载。分段对照加 `--expert-scope stage`。详见 [Prefill 和 Mixed 结构复用](SHAPES.md)、[旧版 Attention 源码核对](ATTENTION_AUDIT.md) 和 [旧版 1～64 验证结果](VALIDATION64.md)。

配置下方环境并编译原生库后，可在仓库根目录运行两组小例子。输出文件必须尚不存在。

```bash
K=experiments/kernel_replay
bash "$K/run.sh" fast_mode /tmp/tp2pp4.json --tp 2 --pp 4 --dp 1 --decode-tokens 5
bash "$K/run.sh" fast_mode /tmp/tp8.json --tp 8 --dp 1 --decode-tokens 5
```

默认按实际 Rank 和通信波次执行。通过 `--config FILE` 传入场景，使用自动或 Batch 时间线。命令行场景的带宽域缺省为 global，可在场景中明确指定。原生 Python 调用还需设置 `ORBITServe_GLM53_MEMORY_PROJECTION` 指向本目录的 `projection.json`。可选的离线表由 `SYSPRISM_CATALOG`、`SYSPRISM_LENGTH_PRICES`、`SYSPRISM_EXPERT_CLASSES` 指定。EP 不读取 TP 的表。

* 每个 Cell 的每个池只保留上一份通信布局。Rank 排列及归属、硬件、星内带宽、波次顺序、操作、字节数和分片相同时复用传输描述及依赖索引。每批重新绑定设备时间。
* 每个节点维护待完成前驱数量。并行的跨星传输全部完成后才放行下一波。每次提交仍使用当前任务 ID，时间线保留原优先级和顺序。
* 网络帧更新会使路径、容量和预算失效。共享链路仍逐次进入 ISLsim。独占链路的 `--private-trace` 实验按帧、PP 段和负载大小复用路径预算。
* 查看 `cells.<id>.wave_plans.<pool>` 的 `builds` 和 `hits`。这是结构命中，不能当作 Batch 时延命中。`--reference` 仅用于同输入的全层验证。

下文的 `--private-trace` 支持 TP8、TP8×PP2 和 TP8×PP4。单星 TP8 还支持传入完整的轨道场景。多星的固定网络假设见[并行实验](PARALLEL.md)。

## 单星 TP8 回放

按下文完成环境配置后，在仓库根目录执行。每个 Cell 需要同星 8 张 H200，TP8、PP1、DP1、EP1，开启前缀缓存。沿用上面的 GLM-5.3 和软件版本。单批最多 8,192 Token，最多 64 条并发。单星保留星内通信，不产生 PP 星间流。Gateway 转发仍由 Engine 按场景中的网络和调度策略处理。

```bash
K=experiments/kernel_replay
bash "$K/variant.sh" prepare ./tables/tp8 1 ./scenario.json
bash "$K/variant.sh" scene ./tables/tp8 1 ./results/tp8 ./scenario.json
```

`scenario.json` 为 `build_scene(...).model_dump_json(exclude_none=True)` 的输出，包含请求和物理数据集路径。请在运行环境中生成或更新路径。此入口使用请求级时间线、首 Token 与剩余输出分开发送、摘要输出和连续 Decode。模型的普通 Fast 入口也可复用 Prefill 和 Mixed 模板，但仅执行上述命令或显式指定同等参数才开启整套加速。比较两次结果时保持输出发送方式一致。

传入场景时，prepare 启动一个原生调度器读取实际 KV 页数，写入 `p1.blocks`。同一套表要求各副本的部署及调度配置一致。表载入时校验部署和源码签名。调整并发上限、单批 Token 预算或显存配置后请用新目录重新建表。

静态地理样本可使用 `bash "$K/variant.sh" prepare ./tables/static 1` 和 `CELLS=16 bash "$K/variant.sh" replay ./tables/static 1 ./results/geo east 5-12`。该样例将会话固定分配到 Cell，默认表对应实测的 26,255 个 16 Token 页。

`bash "$K/test_tp8.sh" ./results/tp8-check` 在新目录运行短回归。先用 78 层图核验代表层价格，再对照 TP8 和 TP8×PP4 的组批、时延和请求时间戳。稳定 Decode 测试比较时延摘要。调度对照使用同一 Fast 计算模型，不能替代整条负载的 Detail 精度测试。

## 环境和首轮配对

在 Linux 或 WSL 的 ext4 目录中使用 LF 源码。基线为 jiateng `e676ab7`，参考 Operator-level-Code `01c02ca` 的通信分离和连续推进，设备分支为 SysPrism `5a4509d`，vLLM 为 `ced6857`。实测用 Python 3.12.3 和 CPU 版依赖，已有环境如下。其他机器可按同一版本设置这些路径，Python 环境需满足仓库和 dev 的依赖。

```bash
export PYTHON=/root/fast_roofline_1224/replayenv/bin/python
export ORBITServe_VLLM030_SOURCE=/root/orbitserve-vllm030-source
export SYSPRISM_SRC=/root/uni3dev_5a4509d/new
export SYSPRISM_VLLM_WHEEL_PYTHON=/root/.orbitserve-viz-20261120/bin/python
export MIDLAYER_VLLM030_PYTHON="$SYSPRISM_VLLM_WHEEL_PYTHON"
export ORBITServe_GLM53_MEMORY_PROJECTION="$PWD/experiments/kernel_replay/projection.json"
export PYTHONPATH="$PWD:$PWD/astermind/engine/compute/upstream:$ORBITServe_VLLM030_SOURCE"
export VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' VLLM_NO_USAGE_STATS=1
export ORBITServe_VLLM030_PYTHON="$PYTHON" HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
K=experiments/kernel_replay
"$PYTHON" -m astermind.common.build_native
"$PYTHON" -m unittest -v experiments.kernel_replay.test_replay tests.unit.runtime.test_fast_relay
taskset -c 2 bash "$K/pair.sh" /tmp/new-sysprism-pair
```

新版从 SYSPRISM_VLLM_WHEEL_PYTHON 所在环境的 vLLM 0.30.0 wheel 读取并校验 MoE 分块配置。dev 环境需要 `zstandard`、固定提交的 `third_party/protobridge` 子模块及其许可证，以及 `build/lru_sim.so`。新副本需先拉齐 LFS，再在其根目录中用 `mkdir -p build && gcc -O3 -shared -fPIC src/kernel/csrc/lru_sim.c -o build/lru_sim.so` 构建。实验入口核对五个目录中 3,712 个文件的内容，遇到错误版本时停止。甲乙两组使用同一场景，两个同时发出的请求经上行链路先后到达。输出 `profiles.csv`、`verified.json` 和每批明细。已有前缀不会覆盖。只测一个组合可用以下命令。

```bash
bash "$K/run.sh" fast_mode --private-trace --reference out/ref --fresh-wire --repeat
bash "$K/run.sh" fast_mode --private-trace out/native --scheduler native --workload "$K/workloads/cell105-4568.json"
bash "$K/run.sh" fast_mode --private-trace out/changed --scheduler burst --workload "$K/workloads/arrivals.json"
```

## 可以分别开关的机制

|选项|作用|
|---|---|
|`--pp 2` 或 `--pp 4`|每段 TP8，固定每星一段，H200、FP8、DP1、EP1、无 MTP、同步、固定种子。|
|`--scheduler native`|每个逻辑批调用 vLLM 0.30 原生调度并反馈，全新请求和变化边界始终由原生逻辑处理。默认开启。|
|`--scheduler pages`、`incremental`|无前缀共享时，分别只增量维护页窗口，或进一步投影同一驻留页内的稳定 Decode 决策。|
|`--scheduler burst --max-span 64`|在已确认的活跃集、KV 页、输出和外部事件边界内合并稳定步。每步仍有独立预测和完成时刻。候选不写活状态，提交严格早于上界的前缀。|
|`--residency frontier`、`check`|仅用于启用原生前缀缓存的存储控制器。已证明仍驻留的前缀页跳过复查，驱逐和上下文变化使证明失效。check 逐次与原全扫核对。|
|`--fresh-wire --repeat`|每批重算两波星间八流。去掉 repeat 只解第一波，乘二。两个选项都去掉时还可跨批复用。强制重算使用逐批调度。|
|`--delivery first_then_rest --summary`|首 token 单发，其他 token 在末尾交付，保留请求与计数，省略详细历史。轨迹入口默认 first_then_rest。只在交付和记录设置相同的运行之间比对。|
|`--no-trace`|额外省掉逐批 JSON，保留每个 Cell 有序的设备、星内和星间时长 SHA-256 及总计。可与有明细的运行复核。|
|`--count-outputs`|仅限单 Cell 单请求、无前缀、burst、summary 和 first_then_rest。在授权区间内把只更新计数的回调合并。多 Cell 会改变引擎边界，已禁止。|
|`--host-profile`|保存父进程 cProfile，显著干扰墙钟。可用 `--gc-burst` 申请原生离线 GC 策略，是否生效看 json 的 gc.active。|

## 可选的精确 CPU 加速和最后一步离线构建

```bash
mkdir -p build catalog out
bash "$K/build_routes.sh" "$PWD/build/route.so"
bash "$K/build_lru.sh" "$PWD/build/interval_lru.so"
export SYSPRISM_EXPERT_DRAWS="$PWD/build/route.so"
export SYSPRISM_INTERVAL_LRU="$PWD/build/interval_lru.so"
bash "$K/run.sh" lru-check
bash "$K/run.sh" catalog catalog/p2.json --pp 2 --project --widths all
bash "$K/run.sh" catalog catalog/p4.json --pp 4 --project --widths all
bash "$K/run.sh" sweep catalog/p2.json --pp 2 >out/sweep2.rows
bash "$K/run.sh" verify-fixed --pp 2 >out/fixed2.rows
bash "$K/run.sh" tiles >out/tiles.rows
```

可用绝对路径 `OPENSSL_INCLUDE=/root/serving64-lab/speed_build/headers/usr/include` 指向本机已有的 OpenSSL 3 头文件。第一个库重现 dev 的均匀 Top-8 抽样，第二个库将同大小且读写状态相同的连续缓存对象按区间推进，跟踪缺失、淘汰和写回。两个环境变量都可以取消。指定 `SYSPRISM_LRU_CHECK=1` 会对调用的每个缓存程序再跑一次原生 C 求解器，适合核验。离线文件只是按精确 Decode 宽度构建的静态部分和动态 Kernel 参数，可选 `--widths 1,2,3`。需要同时匹配版本、配置、启动规则、KV 几何和校验和，缺宽度时在线建。无整批延时表、GEMM 插值或模糊 KV 分桶。

## 256 卡实验与核验

```bash
for pp in 2 4; do
  for area in east west central; do
    taskset -c 2 bash "$K/run.sh" fast_mode --private-trace "out/ord${pp}_$area" \
      --pp "$pp" --cells "$((32/pp))" --prefix-caching --delivery first_then_rest --summary \
      --horizon-seconds 7200 --workload "$K/workloads/geo/$area-30-60.json" \
      --scheduler burst --residency frontier --catalog "catalog/p$pp.json"
  done
  bash "$K/run.sh" trace-check "$pp" out/ord${pp}_{east,west,central} >"out/actual$pp.rows"
  bash "$K/run.sh" recheck "out/actual$pp.rows" "catalog/p$pp.json" --pp "$pp" --warm >"out/check$pp.rows"
done
```

多 Cell 模式使用 jiateng 内联引擎，单线程串行推进，复用同配置的一个设备子进程。KV、活跃请求和网络状态均按 Cell 隔离。静态每星 TP8，本地 900 Gbps 解析 Ring，每个跨星 PP 边界两波同步，各 8 个并发流共享 400 Gbps 物理瓶颈。按版本、固定放置、负载和空闲前提复用，私有域存在额外活跃流或批次跨未建模的帧时直接报错。Cell 外流量交给公共引擎，不与私有 PP 链路共享带宽。各 Cell 的外接链路固定，保留原始网关到公共终端的竞争，没有真实星历和动态路由。

`.cfg` 保存输入，`.options` 保存运行选项，`.worker` 保存实际 KV 块大小和预测器版本，`.rows` 是逻辑批次，`.wire` 是实际调用流分配器的波次，`.kv` 记录驻留检查，`.totals` 汇总当前 Cell，`.json` 是完成回执。逐批契约以调度行、请求 ID、边界、KV 事件数、设备和两种网络时长以及完成时刻为准。真实核验命令为 `python3 experiments/kernel_replay/review.py results manifest.json review`。归档中的负对照应被检出，查看 verified.json 的 paired、reductions、fixed、digests 和 stock 区分验证口径。

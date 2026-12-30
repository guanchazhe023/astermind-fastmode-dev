# 同一 Batch 的 PP 各段共享专家负载

**三地区、两种布局共 249,132 批，新增优化打开后，平均仿真墙钟从 716 降到 694 μs/批。** 这是同一后端单轮配对，降幅约 3%，受机器负载影响。主要瓶颈在 Prefill 和 Mixed。

## 两项新增优化

- **按调度步离线算 MoE。** 同一批取第一段 Rank 0 的确定性 Top-8 专家计数，供所有 PP 段使用。固定部署、种子和模型，对并发 2～64、Cell 本地步号 0～2047 逐步调用现有采样器和预测器，按各段层数累加，保存每步的 MoE 计算项。并发 1 固定命中 8 个不同专家，沿用原有等价成本。换步号可以换负载。超过表长在线计算，绝不循环取模。Attention 仍逐批读当前 KV，通信另算。不同部署须重建表。
- **一次更新多步 Decode 状态。** 在启用原生前缀缓存的轨迹入口，原先已经能合并稳定步，但每组仍构造 vLLM 调度结果并经过完整反馈。现在只在同步、按长度生成、请求顺序不变、无排队或暂停、预算充足、尾页独占且无写时复制或待卸载时，调用原生请求追加 Token 的方法，更新已计算长度、调度步号和会话状态。分配或发布 KV 页、完成请求均交回原生调度。
- **保留全局时钟。** 逐批计算候选价格，只提交严格早于全局事件和网络帧边界的部分。提交前再查请求、步号、KV 与控制器版本。条件变了就丢弃候选，重新调度。64 只是上限，本轮实际 KV 页为 16 Token，页边界通常先到。公开 Rank 执行入口可读 MoE 表，批量调度只用于上述轨迹入口。

## 验证和计时

引擎起点 `ee6bdc1`，SysPrism [5a4509d](https://github.com/Popuffu/uni3sim-internal/tree/5a4509d4a615e45bf2a30e1884607a5614ed8cd3)，GLM-5.3 FP8、H200、TP8、PP2/4、DP1 EP1。原有三类代表层、Attention 条件化简、P/Mixed 在线模板与整块复用保留。新增优化不改 Kernel 公式或 tiling。共享专家负载是明确的建模假设，和按段独立抽样的 dev 会有差别。

- **短窗**。东、中、西每区 5 秒预热加 12 秒到达，随后排空。每种部署同一批 162 个请求，含预热。256 卡分别为 16 个 PP2 Cell 或 8 个 PP4 Cell。星内解析，Cell 内 PP 星间 400 Gbps 专用域按波次做八流竞争，外部网络在全局引擎另做流级竞争。回传 `first_then_rest`。
- **对照**。同一 5a4509d 下关闭两项优化并设上限 32，再打开并设上限 64。每轮六窗并行，每窗单核。按各窗循环墙钟之和除以批数，剔除初始化与离线准备。PP2 为 637 → 625 μs/批，PP4 为 814 → 780 μs/批。开启时每窗另计初始化等固定开销约 37～39 秒。不同机器与时段不能直接套用。
- **覆盖**。162,098 批批量推进，占 65.1%。两组推进批数相同。多请求 Decode 中 53,480 / 59,244 命中步号表，其余在线算。单请求走原有路径。路由与 MoE 求价合计从 0.89 降至 0.17 秒。
- **瓶颈**。605 批 P/Mixed 占总批数 0.24%，后端合计 120.3 秒，占循环 69.6%。普通模板首次 104 批平均 481 ms，命中 164 批平均 154 ms。8192 整块首次 33 批平均 465 ms，命中 304 批平均 98 ms。可优先研究按部署预热常用模板及重复的动态 Kernel 绑定。
- **精度边界**。六窗分别对照原分支存档和同版本关优化组，核验输入、每个 Cell 逐批计算与两段通信价格的有序摘要、请求结果、最终状态和事件计数。全层 dev 取相同共享负载口径的 20 个用例最大差 0 ps。3,047 组有效 Attention 输入与直接求价一致，超出 KV 池的组合排除。两种部署共 258,048 个 MoE 表项逐项核验，另在表内外抽查 630 组。以上是模拟器对照，未核验真实 GPU 精度，也未跑全天。

## 单 Cell 纯 Decode

每组同一时刻送入 BS 个 32 Token 请求，每个输出 513 Token。计时从首批 Prefill 反馈结束到第 512 个 Decode 反馈结束，含调度、通信估时、事件与状态推进。每组 448 / 512 批批量推进。以下按原生 vLLM 逐批、已有合并、打开新增优化的顺序给出墙钟 μs/批。

- BS1，PP2 为 179 → 28 → 42，PP4 为 189 → 32 → 27。
- BS16，PP2 为 1247 → 678 → 206，PP4 为 612 → 320 → 194。
- BS64，PP2 为 1110 → 431 → 404，PP4 为 1094 → 405 → 444。

共六组纯 Decode 和两组动态到达各测三条路径，逐组结果及价格摘要一致。均为短窗单轮，同时有其他实验在运行。BS1 的 PP2、BS64 的 PP4 相比已有合并更慢，不能推断所有负载都能加速。长 KV 超出 Attention 快速路径时会回到 dev。

## 复现

先按 [README](README.md) 设置环境，构建并导出采样器、LRU 库。使用新的绝对路径目录。离线表与代码、采样器、KV 容量及部署绑定。不同场景请用实际 `--blocks` 生成对应表，不能套用私有轨迹的默认块数。

```bash
set -eu
K=experiments/kernel_replay
D="$(mktemp -d)"
for pp in 2 4; do
    bash "$K/variant.sh" prepare "$D/tables" "$pp"
    b="$D/tables/p$pp"
    bash "$K/run.sh" check_bank "$b.cat" "$b.classes" --pp "$pp"
    bash "$K/run.sh" audit_decode "$b.cat" "$pp"
    bash "$K/run.sh" check_shared "$pp"
    bash "$K/validate_bulk.sh" "$D/tables" "$D/short" "$pp" arrivals 1 16 64
    for region in central east west; do
        name="p$pp-$region"
        SYSPRISM_DISABLE_BANK=1 SYSPRISM_DISABLE_BULK=1 MAX_SPAN=32 \
            bash "$K/variant.sh" replay "$D/tables" "$pp" "$D/off/$name" "$region"
        bash "$K/variant.sh" replay "$D/tables" "$pp" "$D/on/$name" "$region"
        PYTHONPATH="$K" "$PYTHON" -B -c 'import sys; from review_variant import paired_receipts; print([x["us"] for x in paired_receipts(*sys.argv[1:])])' "$D/off/$name" "$D/on/$name"
    done
done
```

上例顺序运行便于核验。可用 `EXPERT_STEPS` 调整离线步数。临时指定 `--expert-scope stage` 仅用于复现分段采样的对照，不读取共享步号表。

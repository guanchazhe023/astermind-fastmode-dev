# Engine 的 Session KV 目录与 Fast Decode 在线复用

> 历史记录。旧整批复用与离线估时表的配置已移除，当前运行入口见[执行说明](detail-acceleration.md)。

## 调度器读取状态

在 Engine 中调用 `sim.kv_view(cell_id, session_id)`。省略任一参数即可查询对应维度的全部记录。调度热路径可直接查 `sim.kv.rows[cell_id].get(session_id)`。查询快照会复制结果，避免在每次请求的打分循环里展开整张表。

`sim.global_state()` 返回同一仿真时钟下的 `kv`、`load`、`energy`、`links` 和 `topology`。链路视图使用全局 ISL 分配器，Cell 内的独立推理带宽域仍各自维护。拓扑沿用当前 Snapshot 的图、链路状态和有效期，调用方应只读。配置 `cell_power` 中每个 Cell 的 `active_w` 与 `idle_w` 以整 Cell 瓦数计，按批次占用时间积分得到焦耳。未配置时返回空值。这个可选模型不单独估算算子及链路能耗、太阳能或电池 SOC。

`result["session_kv"]` 和 `result["cell_energy"]` 保留最终状态。每个 Cell 的目录记录每个会话最近上报的上下文，包含已计算长度、可用连续前缀、按代表 Rank 核算的字节数及时间戳。已算 28 Token 时，16 Token 一页的普通缓存最多有 16 Token 的完整前缀。预留、已计算、可复用以及下一请求实际命中是四个不同量。最后一项由 vLLM 以真实请求长度确定。

子进程通过已有返回消息报告变动，用 vLLM 页池驱逐通知检查失效页。不会为每个 Decode Token 发额外的进程消息。两次上报之间主表表示上次已发布的状态。

## 迁移

继续使用场景中的 `migrations`、`after_request` 与可选 `before_request`。接收请求需指定目标 Cell 和对应父上下文。支持显式 Copy 和 Move，调度策略没有改为自动迁移。迁移会话使用共享的线性上下文历史，其他会话仍可使用本地历史。

1. Engine 查询源 Cell 的有效前缀，检查对应模型、块大小、TP/PP 布局和容量。只预留缺少的前缀。
2. Engine 按 Rank 通过全局网络提交传输，和请求、输出竞争带宽。迁移期间不暂停 Cell，也不向子进程调用迁移 RPC。
3. 各 Rank 全部到达并完成写入后再次核验。成功才发布目标前缀，Move 同时使源前缀失效。失败释放预留，已遭驱逐的页不会恢复。
4. 目标下次正常接收相应请求时，一并接收可用前缀长度，按本地准入时的容量登记到原生页池。若此时容量不足则重新计算。源端 Move 使用新缓存命名空间防止旧页重新命中，旧空闲页由分配器按需回收。

当前跨 Cell 迁移支持匹配的单组、各 Rank 等大 KV 布局。不同分片之间不做重排。多组滑窗或循环状态的原生查询可用于记录驻留，但不将它们当成普通完整页迁移。Detail 如需 0.30 请求级会话调度，请显式设置 `scheduler_adapter="vllm_0_30"`、`prefix_caching=true`，并按负载指定分块开关。

## 在线 Decode 表

```json
{
  "compute_mode": "fast_mode",
  "timeline_granularity": "request",
  "fast_isl_scope": "cell",
  "fast_decode_table": true,
  "fast_decode_batch_bucket": 4,
  "fast_decode_kv_bucket": 512
}
```

旧配置启用了 `fast_decode_reuse_window > 1` 且省略表开关时也使用新表。显式设为 false 可继续使用旧窗口。未开启任一选项时不复用整批 Decode。Prefill 和 Mixed 仍由 `fast_prefill_reuse` 独立控制。

- 每个 Cell 每次仿真从空表开始。第一次正常预测且成功完成后记录实际模拟耗时。查表不读取外部计时文件，不插值，不拟合。表满 1024 项时淘汰最久未用项。
- 原生 vLLM 先组批和管理 KV。纯 Decode 要求每行调度和输出各一个 Token。普通 HBM 分配与释放允许命中。抢占、恢复、重算、前缀回放、搬运、额外模型输入和 MTP 等绕过。命中仅替换 Batch 时延。
- 同一 Cell、调度池、KV 布局和输入类型内，稠密模型按并发 1–4、5–8 和 KV 1–512、513–1024 等分档。多种长度档混合时保留排序后的每行档位。带专家路由时按精确并发及最多 256 Token 一档。并发超过 8 或最长 KV 超过 4096 也按精确并发和最多 256 Token 一档。
- 仅支持已有的 DP1、无 EP、可复用算子图的原生请求 Worker。星间推理要求 Cell 独立 ISL 空闲。路径、容量、共享资源或服务属性变化后重新计时。各星间链路传播时延相对建表基准的容差由 `fast_isl_latency_tolerance` 控制，默认 1%。Snapshot 编号本身不作失效条件。预计结束跨越下个未知拓扑边界时正常求解。

## 可选的宽桶

在 Fast 场景顶层同时启用 `fast_decode_table`、`fast_prefill_reuse` 和 `fast_wide_batch_reuse`。最后一项默认关闭，只调整已经开启的表。宽桶属于近似复用，建议用对应部署的 Detail 检查上下界双向误差。

- 对 MoE，并发不超过 8、各请求 KV 同档且最长不超过 1024 时，并发最多每 2 个一组（1–2、3–4、5–6、7–8）。超过 1024 或出现多个 KV 档时保留每行档位和精确并发。稠密模型沿用原有并发规则。
- 并发不超过 8 时，长上下文也使用配置的 KV 桶宽，MoE 上限为 512。并发超过 8 时仍使用精确并发和最多 256 Token 一档。手动指定更小的桶宽仍然有效。
- Prefill 和 Mixed 的本批新增输入长度从 256 起按二进制量级划档，桶宽依次为 8、16、32、64、128，最多 128。小于 256 或 128 的整数倍要求精确匹配。已有 KV、前缀命中、分块结束标记和 Mixed 内的 Decode 行仍按原规则匹配。
- 宽桶不改变 vLLM 调度、网络检查或 Detail。合桶只复用首次正常预测得到的时延，不承诺任意模型和部署下的误差上界。

## 验证

在已有 vLLM 0.30 CPU 测试环境中运行 `python -m unittest tests.external.native_cells.test_engine_kv`。测试覆盖请求级 Fast Move、Detail Copy 和兼容 Batch Copy，均不手填前缀命中数。

`tests/scripts/measure_decode_buckets.py` 按相同顺序分别跑 Detail、Fast 旧窗口和 Fast 在线表，输出每个 Decode 的整数时钟差。以 Qwen3-8B 为例，分别用 0、1、2、3 替换下列参数的 0，即轮流让四个角先建表。

```sh
python tests/scripts/measure_decode_buckets.py qwen3-8b detail_mode --seed-corner 0 --output detail.json
python tests/scripts/measure_decode_buckets.py qwen3-8b fast_mode --seed-corner 0 --table --output table.json
python tests/scripts/measure_decode_buckets.py qwen3-8b fast_mode --seed-corner 0 --legacy-window --output window.json
```

双星 Llama 使用 `llama-3.1-8b-instruct` 加 `--cross`。MoE 使用 `qwen3-30b-a3b` 和 0、1 两个方向。样本覆盖指定边界，不能据此推断全部硬件、模型、桶内点和动态竞争下的数学误差上界。

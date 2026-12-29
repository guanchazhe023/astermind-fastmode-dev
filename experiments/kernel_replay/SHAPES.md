# Prefill 和 Mixed 的在线模板

`Huangjinwen-Decode-PM` 只在 `run.sh fast_mode` 及 `run.sh fast_mode --private-trace`（包括 `variant.sh replay`）自动开启本路径，限 GLM-5.3 FP8、H200、TP8、PP2 或 PP4、DP1。其他入口沿用 [基础分支的实现](PARALLEL.md)。两版共用 Decode 表，均保留原来的 8192 完整块优化。

## 一批有多条 Prefill 时

例如 3 条 Decode 加两条长度为 31 的 Prefill，共 65 个新 Token。模板按总请求数 5、Mixed、长且不能被 4 整除来选。换成 1 条 Decode 和 4 条长度为 16 的 Prefill，仍可使用这个结构。每批用 vLLM 对应的输入打包逻辑确定请求顺序，重填每条请求的查询和 KV 长度、索引分块、TopK、输出行位置以及矩阵行数。调用 dev 重新选择动态 Kernel 规格和 tiling，默认按当前步生成一份专家负载，各段共享，`--expert-scope stage` 按实际 Rank 分段采样。通信由原有网络模型处理。

## 首次使用和回退

1. Decode 和单条未完成 Prefill 填满 8192 Token 的原有路径优先。
2. 普通 P/M 要求至多 16 条请求，单 Token Decode 在前，随后每条 Prefill 至少 2 个 Token。当总 Token 数小于 32 时至多 14 条请求。
3. 模板键由请求条数、纯 Prefill 或 Mixed、总 Token 数类别组成。三档分别为小于 32、其余能被 4 整除、其余不能被 4 整除。每个键首次出现时用 31、4096 或 4093 个合成 Token 在线生成代表层结构，计为 `shape_cold`。同一进程后续命中计为 `shape`。不保存真实批次的计划或延时。
4. 不满足条件的合法 P/M 走原三类代表层在线建图与 KernelPlan 构建，计为 `shape_fallback`。例如 15 条 Decode 加两条 Prefill。输入非法、生成失败或重绑后结构异常会报错，以便审计。

## 验证

按 [环境配置](PARALLEL.md) 设置源码、原生扩展和新的绝对输出目录 T，在仓库根目录执行。

```bash
K=experiments/kernel_replay
for pp in 2 4; do
  bash "$K/run.sh" probe_shapes "$pp" >"$T/reference-$pp.jsonl"
  bash "$K/run.sh" paired_shapes "$pp" "$PWD/$K/workloads/pm_checks.json" "$T/kernels-$pp.jsonl"
done
```

两个验证命令按原生分段采样。第一组逐批核对完整 78 层的设备时间、通信操作及 Rank 顺序，并要求末两例走回退。第二组逐项核对在线三层的关键路径 KernelSpec 和价格。实际事件回放的配对命令见 [分支对照](PARALLEL.md#对照分支入口)。这些检查只覆盖测试样例和固定的模拟器配置，未覆盖所有输入组合或真实 GPU 测量。

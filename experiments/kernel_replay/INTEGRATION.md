# Unsure 与 Explainable 的系统对照

本地分支 `dev/-unsure-framework-but-fast` 集成 Unsure 16cb99d、原有 TP8 补丁和 Explainable e3203c4。保留 Explainable 的 Gateway 同步与评分、KV 迁移、应用层字节输入、星上文本与媒体处理、回传和能耗接口。

## 选择后端

旧场景沿用 Explainable。对 GLM-5.3 FP8、H200、TP8、DP1、EP1、每星一个 TP 组的场景，显式设置以下字段可启用 Unsure 的请求级预测。每个 Cell 使用 vLLM 0.30 和种子 20261225。可选 PP1、PP2 或 PP4，跨星 PP 使用专用 Cell 链路，要求同构部署。并发上限 64，单批最多 8192 Token，上下文上限 262144。投影服务沿用原有星内带宽约定，默认 900 Gbps，需按实验核对 SYSPRISM_LOCAL_GBPS。

```json
{
  "compute_mode": "fast_mode",
  "fast_backend": "unsure",
  "timeline_granularity": "request",
  "fast_isl_scope": "cell",
  "output_delivery": "first_then_rest",
  "energy": {"enabled": false}
}
```

在 [环境说明](README.md) 的基础上，将 SYSPRISM_SRC 指向已通过校验的 5a4509d4 导出目录。可选 SYSPRISM_CATALOG、SYSPRISM_LENGTH_PRICES、SYSPRISM_EXPERT_CLASSES 与 SYSPRISM_EXPERT_DRAWS 必须匹配部署与页池。原始版本的 Rank 回放入口仍可使用，需关闭能耗。Detail 继续走原计算路径。

```python
from astermind.engine.simulation import Simulation
from astermind.engine.compute.offline.summary import FastSummary

with Simulation(spec, replay_output_dir="new-trace-directory") as sim:
    FastSummary.for_offline(sim, count_communication_events=True)
    result = sim.run()
```

回放目录可省略，指定时使用尚不存在的目录，保存逐批明细。连续 Decode 依赖摘要模式、稳定队列和页状态，遇到事件边界交还 vLLM。开启能耗时，按批调用 Explainable 的计算后端取得硬件活动计数，使用 Unsure 的时延，并停用连续推进。此时额外的计算会降低仿真速度。双星的独立通信波次与完整 ISLsim 竞争模型有差异。能耗仅做了单星小样本检查。

## 对照实验

基线为干净的 Explainable e3203c4 Fast。集成版在相同的输入上使用 Unsure 预测。测试为单 Cell，32 条并发上限，KV 页 16 Token，开启前缀缓存，Chunked Prefill 上限 8192。使用同一台 WSL CPU，分别启动独立进程。计时覆盖 sim.run()，含首次绑定和预测进程启动，不含 Simulation 构造与离线建表。非能耗实验关闭能耗。TP8 离线表覆盖宽度 1–8、单请求长度 1–2048、专家步号 0–511。PP2 未加载离线表。

使用同一个 compare_system.py 和各自仓库的 PYTHONPATH 对照。先在仓库根目录配置环境，再调用下列命令。共享计算库需提前构建。对照版不需要 Unsure 的三张表。

```bash
python -m experiments.kernel_replay.compare_system fixture ref out/ref
python -m experiments.kernel_replay.compare_system fixture trial out/project --catalog "$SYSPRISM_CATALOG"
python -m experiments.kernel_replay.compare_system share trial out/share --slice "$SHARECHAT/session_requests.jsonl" --catalog "$SYSPRISM_CATALOG"
```

share 使用 UTC 12:00:02 至 12:00:04 的 4 条真实调用，保留到达间隔与输入输出长度，统一经静态 Gateway 服务到排空。切片前的历史按冷缓存补传，以每 Token 3.985845 字节折算。该窗口没有同一会话的连续两轮，不能验证长时间跨轮命中率。fixture 和 pipeline 为构造请求。相同请求顺序、阶段、调度 Token 和已计算长度逐批配对，统计相对 Explainable 的绝对相对误差。

| 测试 | 基线秒 | Unsure 秒 | 加速比 | 配对批数 | 平均误差 | 最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| TP8 构造 | 13.774 | 6.516 | 2.11× | 24 | 25.21% | 109.18% |
| TP8×PP2 构造 | 14.667 | 6.043 | 2.43× | 10 | 5.51% | 37.74% |
| TP8 ShareChat | 24.129 | 6.566 | 3.67× | 220 | 2.85% | 68.17% |
| TP8 能耗开启 | 7.691 | 10.993 | 0.70× | 4 | 6.99% | 14.05% |

ShareChat 两边分别为 369、368 批。220 个配对中有 219 个 Decode 和 1 个 Prefill。全部 4 个请求完成。逐请求平均 TTFT 为 38.71 / 51.49 ms，TPOT 为 10.72 / 10.26 ms，E2E 为 1.383 / 1.349 s。Unsure 的连续推进覆盖 289 批，关闭该功能后所有 368 批的预测及请求时间戳一致。

构造用例中，同一批的 1 个 Decode 和 3 个 Prefill 共调度 2207 Token，估时从 146.19 ms 增至 305.81 ms。当前未达到单批 10% 的验收标准。以上仅作短窗对照，不代表真实硬件精度或 16 Cell 全天速度。

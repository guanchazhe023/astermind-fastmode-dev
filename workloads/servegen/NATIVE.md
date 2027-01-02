# 7.1 原生分布 Workload Bundle

四组正式对照位于 [native/bundles](native/bundles/)，[逐组统计](native/trace-stats.csv) 分为 measure、warmup 和 all。旧版 [固定长度对照](README.md) 独立保留。单个 Bundle 严格为六个文件，配置指向整个目录。

## 默认对照

以下为正式窗口，长度单位为 Token，按每次模型调用平均。窗口从 UTC 08、12、16、20 时开始，每段 300 秒，另有此前 60 秒预热。四组按每个时段的 Codex 根任务所属窗口匹配模型调用总数。每组正式调用数依次为 861、1,013、896、478，另有 592 次预热。相同的调用量并不保证相同的到达时刻、计算量或利用率。

| Bundle | 正式任务 | 模型调用 | Prompt | 新增输入 | 总生成 | 可见输出 | 平均上传 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [chat](native/bundles/chat/session_requests.jsonl) | 3,248 | 3,248 | 687.0 | 687.0 | 125.8 | 125.8 | 3.18 KiB |
| [reasoning](native/bundles/reasoning/session_requests.jsonl) | 3,248 | 3,248 | 1,294.1 | 1,294.1 | 2,114.7 | 240.3 | 5.56 KiB |
| [multimodal](native/bundles/multimodal/session_requests.jsonl) | 3,248 | 3,248 | 1,479.5 | 1,479.5 | 133.9 | 133.9 | 219.02 KiB |
| [agent_codex](native/bundles/agent_codex/session_requests.jsonl) | 480 | 3,248 | 20,808.2 | 4,332.2 | 413.0 | 413.0 | 17.42 KiB |

- 前三组由 [ServeGen d70c8b2](https://github.com/alibaba/ServeGen/tree/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b) 的生产统计分布合成。使用 m-large、deepseek-r1 和 mm-image，时间对齐采用源数据第 1 天的同一相对小时。生成器只加载所需 Client 窗口的原始速率、间隔分布和直方图，调用 ClientPool 和 generate_workload。为满足精确配额，候选稍多于目标，过滤非正长度以及输入加输出超过 40,960 的请求，再等概率抽取并保留时序。默认推理组剔除 3 条候选。抽样会改变原始间隔分布。请求地区由 145 个地区工作日权重另行分配，固定接入 35 个网关，地区与 Client 身份没有绑定。
- 单轮行有 24 个字段，Session 相关字段允许空值。推理和图像的额外信息位于各自 workload_summary.json 的 request_features，以 request_id 查询，并纳入清单哈希。推理默认隐藏前缀长度取总生成量乘 reason_ratio 四舍到最近整数，至少保留一个可见 Token。第一个正式推理请求输入 222、生成 440，其中 332 个隐藏、108 个回传。研究首个可见 Token 时使用 by_batch。
- 图像输入包含文本和媒体 Token，保留逐张图片的长度。正式样本平均 1.63 张图，其中 22 次没有图片。上传按 512 字节开销、每文本 Token 4 字节和每媒体 Token 256 字节估计。媒体换算是可调实验假设，原始压缩文件字节数未知。只模拟视觉 Token 进入语言模型及其上传，没有单独建模视觉编码器。普通和多轮请求只上传新增输入。回传按可见输出每 Token 4 字节加 256 字节开销估计。
- Codex 采用 [TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab) 的匿名调用长度和轮间间隔，CC BY 4.0。28 字段，保留全链。首轮按绝对到达时间回放，后续按用户收到上轮结果加 inter_turn_gap_s 释放。总 Prompt 包含上下文，实际重算量取决于 KV 命中。按根任务归属计数，续轮可越过窗口边界。统计表中的 calls_per_window_s 和 Token 率是归属调用量除以窗口秒数，实际到达率和完成率从仿真时间线统计。

## 接入

在原生场景 JSON 中替换 requests 字段。路径相对场景文件，以下假定场景放在仓库根目录。

```json
{
  "workload_bundle": {
    "bundle": "workloads/servegen/native/bundles/reasoning"
  },
  "output_delivery": "by_batch"
}
```

实验按 GLM-5.3 和 40,960 上下文准备，实际模型及部署由场景选择。物理终端 ID 应与 gateways.json 一致，若不一致在 workload_bundle.devices 中填写网关 ID 到物理终端 ID 的映射。场景时间原点为 UTC 零点，需覆盖最后一个窗口和所有续轮、排队与回传。不要将四个窗口的空白段计入请求率分母。

## 生成与调量

在本机 Case-Study-III-Final 根目录运行下列 PowerShell 命令。输出目录须为新目录。

```powershell
$base = '../../能耗_散热分析建模'
& "$base/.venv-servegen/Scripts/python.exe" -B -m workloads.servegen.generate_native --servegen "$base/ServeGen" --out workloads/servegen/trial --chat-calls 500 --reasoning-calls 90 --multimodal-calls 240 --agent-tasks 120
```

- 移除四个数量参数即可复现默认组。也可用 --scale 2 将正式 Codex 任务数从 480 提到 960，未单独指定的三组按生成后的各窗调用数匹配。倍率作用于任务，实际调用数取决于抽到的任务链。各组明确指定的数量只含正式窗口，另加约 20% 预热，至少一个预热任务。
- --seed 默认 42。可用 --media-bytes-per-token 更换媒体字节假设。Codex 有 617 条候选任务链，超过后按轮次重新洗牌抽取完整链并赋新 ID，重复数量记录在 manifest 的 repeated_tasks。每个新生成目录生成独立统计表、地区表和国家表。
- 默认组四套完整配置已导入。使用 Qwen3-4B、H200、双 Cell 小场景，将网关映射到同一测试终端并平移首轮时间。Detail 验证一条普通请求、一条图像请求，Fast 验证一条推理请求和一条两轮 Agent 任务。验证了可见输出长度、用户收齐和因果间隔。未对 GLM 和全球星座完成全量仿真。

## 容量实验

建议固定 Cell 部署和各负载的 SLO，用同一地面基线按工作负载分别扫根任务率，记录达标吞吐、积压增长、排空时间和每个 Cell 的忙碌时间。将满足预先确定达标率且无持续积压的最大根任务率记为该负载的参考容量。按其 50%、80%、95% 和 110% 对地面和太空施加同一份请求，重复不同随机种子。单独报告两种系统的最大可持续容量。跨负载比较时不要直接把输入和输出 Token 等价相加。混合流量占比另作敏感性分析。

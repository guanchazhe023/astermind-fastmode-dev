# 四类全球推理负载

当前 7.1 使用 [四组动态长度 Bundle 和调量说明](NATIVE.md)。下表保留初版固定长度对照和 Codex。

本目录用于 7.1 的工作日实验。四组独立投放，采用同一份 work_weekday 日内曲线。ShareChat 工作日对照保留在 [main_composite_chat](../main_composite_chat/bundles/chatgpt_123c_all_work_weekday/)。此处的请求按当前本地仓库的 [Bundle 合同](../../astermind/workload/contract.py) 写入。

| 场景 | 正式任务 | 含预热任务 | 含预热模型调用 | 单次输入 / 生成 |
|---|---:|---:|---:|---|
| [短问答](bundles/short/session_requests.jsonl) | 43,200 | 51,840 | 51,840 | 256 / 64 |
| [长输入](bundles/long_input/session_requests.jsonl) | 8,000 | 9,600 | 9,600 | 8,192 / 256 |
| [隐藏推理](bundles/hidden/session_requests.jsonl) | 480 | 576 | 576 | 256 / 8,192，仅按 256 Token 回传 |
| [Codex](bundles/agent_codex/session_requests.jsonl) | 480 | 576 | 3,840 | TraceLab 逐轮真实长度，保留工具间隔 |

GLM-5.3、上下文上限 40,960。按原有 Token 数建模，未用 GLM 分词器重新分词。单轮使用 24 个基础字段。Codex 使用因果格式的 28 个字段。session_ttl_s 均为 null。沿用原生成器的 SLO 示例值与增量上传假设，每输入 Token 4 字节加 512 字节固定开销，回传每可见 Token 4 字节加 256 字节固定开销。输出字节数不决定首个可见 Token 的时间。

## 地区与时段

[国家任务率](country-rates.csv) 与 [地区任务率](region-rates.csv) 以 workload、utc_hour、phase 区分。每组覆盖 UTC 08、12、16、20 时整开始的 300 秒及紧邻的前 60 秒预热。其余时间没有新根任务。按根任务到达时段确定整条链的统计归属，保留窗末未完成的请求。

- 用原 ShareChat 的 123 个国家权重和地区拆分得到 145 个地区。采用 [工作日曲线](geography/profiles/work_weekday.csv)，按固定 UTC 偏移换算地区当地小时。四个大区模板以 Profound 为参考，属于合成负载假设。
- 以四段平均任务率 36、20/3、0.4、0.4 为基准，按全球时段权重重新分配总任务数。正式和预热独立分配。用最大余数法取整时段任务量，再按地区权重随机系统抽样。Gamma 间隔参数 CV 为 1.5，固定任务数后缩放到窗口内。种子 42。
- target_tasks_s 是期望根任务率，tasks 是实际抽取数，realized_tasks_s 为实际根任务数除以秒数。稀疏负载可能使部分地区在某个窗口内没有样本。没有重复按 AI 使用份额分配后续请求。
- Codex 来自 UW SyFi [TraceLab v0.0.1](https://github.com/uw-syfi/TraceLab)（CC BY 4.0）。从 617 个满足长度限制的匿名任务中无放回抽取 576 个。每个任务固定一个地区和网关，后续轮次应在前一轮端到端完成后加 inter_turn_gap_s 才释放。每条请求的 source_api_time_s 为 0 占位。分时统计采用名义时间。

## 复现与限制

仓库根目录运行 `python -B -m workloads.servegen.generate --out workloads/servegen/replay-check`，输出目录须不存在。依赖本地 geography 内的长度样本、国家表、地区拆分与小时分布，以及 ShareChat Bundle 中的地区和网关表。三组固定长度来自本地 ServeGen-demo/compare_lengths.py 的受控对照，本次通过 Python Gamma 采样重新生成全球时刻。所有 Bundle 各含六个文件，另有两个目录外汇总表。

## ServeGen 原生分布抽样

上表前三组来自本地固定长度对照，不能代表 ServeGen 自带的生产统计分布。本次另用本机 [ServeGen d70c8b2](https://github.com/alibaba/ServeGen/tree/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b) 做独立抽样，未覆盖现有 Bundle。

同一实验条件下，每个档位读取所有 Client 的第一个分布窗口，选取时间区间 [0, 600) 秒，用 `generate_workload(pool.span(0,600), {0:10.0}, 600, seed=42)` 生成。分位数用最近取值法。该窗口用于核实长度是否变化，各组请求率均为人工设定。未套用地区分配、上下文过滤或多轮回放。

| 负载 | 活跃 Client / 全部 | 请求数 | 输入 P50 / P95 | 输出 P50 / P95 | 不同长度对 |
|---|---:|---:|---:|---:|---:|
| m-small | 20 / 43 | 5,995 | 689 / 850 | 57 / 300 | 1,126 |
| m-mid | 55 / 109 | 5,993 | 379 / 1,610 | 93 / 959 | 3,145 |
| m-large | 43 / 162 | 5,990 | 108 / 2,608 | 77 / 486 | 2,240 |
| deepseek-r1 | 21 / 73 | 5,995 | 62 / 7,950 | 1,016 / 4,472 | 3,697 |
| mm-image | 15 / 35 | 5,995 | 1,369 / 4,561 | 112 / 378 | 4,231 |

- `ClientPool` 读取每个客户端的速率、到达间隔分布和长度直方图。生成器按窗口内相对速率分摊目标流量，以 Gamma 或 Weibull 采样间隔，再按各字段的累积分布采样。该实现对同一条请求的主要字段共用分位数，不能据此认定原始输入和输出的联合分布得到完整保留。
- `deepseek-r1` 的 `reason_ratio` 中位数为 0.700。多模态输入列是文本、图像、音频、视频 Token 之和，仅用于统计。图像数中位数为 1，P95 为 5。图像编码开销与图片上传字节需另外建模。
- m-small 和 m-mid 分别有 1 条和 6 条输入加输出超过 40,960 Token。表中保留了这些样本。
- 原生 `Request` 仅有 `request_id`、`timestamp`、`data`。Client 表示流量来源，没有提供 Session 的轮次和前驱。多轮对话样本另存于 `data/conversations/conversations_hashed.json`。

## 地区接入与多轮回放

前三组属于固定长度的单轮合成场景，适合分离输入与输出长度的影响。Codex 有 576 条任务链，每条 2 至 33 次调用。全量含预热共 65,856 条请求。

- 当前统一经 Gateway 接入，`ingress_id=gateway_id`。用户地区由 `user_region_id` 标识。
- 在原生场景文件中用以下配置项替换内联 `requests`，路径相对场景文件。示例假设场景位于仓库根目录，其他网关 ID 与物理终端同名。若不同，需在 `devices` 中逐个映射到对应地面终端。

```json
{
  "workload_bundle": {
    "bundle": "workloads/servegen/bundles/agent_codex",
    "gateway_by_region": {"country_kr": "gw_seoul"},
    "devices": {"gw_seoul": "terminal_seoul"},
    "speed_km_s": 200000
  }
}
```

- 导入旧文件时也统一经网关发送。网关优先级依次为 `gateway_by_region` 指定值、行内网关、按地区中心大圆距离最近的 Bundle 网关。现有 145 个地区与 35 个网关采用生成时的固定映射，不随卫星快照改变。
- `arrival_ns` 是用户发出请求的时刻。经网关时，单程地面传播时间为地区中心至网关的大圆距离除以传播速度，向上取整到纳秒。到达 `ingress_arrival_ns` 后才参与 Cell 选择。回传时每个输出分片再计算一次地面传播。TTFT、E2E 均含地面往返。暂未模拟地面排队、绕路、带宽和拥塞。
- `absolute` 及无时序模式的旧请求按 `arrival_time_s` 发出。Codex 续轮以 `depends_on_request_id` 的结果到达用户的时间加 `inter_turn_gap_s` 触发，名义时间只供离线统计。上轮失败时依赖它的续轮标记失败。关闭前缀缓存时仍保留时序依赖，按完整 Prompt 计算。仿真窗口需允许最后一轮和回传完成。
- 隐藏推理的清单通过 `visible_tail_tokens=256` 指定只发送末尾 256 个 Token，计算和 KV 历史仍计全部 8,192 个。要观察首个可见 Token，使用 `output_delivery=by_batch`。合并回传模式下，可见部分可能在整批输出完成时才发送。
- 上述语义由 `workload_bundle` 入口启用。原有内联 `requests` 未声明回放信息时仍从物理终端计时。

### 验证范围

[原生测试](../../tests/external/native_cells/test_bundle_access.py) 使用 two_cells、H200、Qwen3、vLLM 0.30，固定同一物理终端以隔离地面延迟。

| 场景 | 检查结果 |
|---|---|
| Detail、Batch 时间线、单轮 | 同址网关对比赤道经差 9° 的最近网关。首 Token 和完成时间均增加 10,007,544 ns，隐藏输出只计可见部分。 |
| Fast、Request 时间线、多轮 | 强制指定较远网关且关缓存，以及最近网关且开缓存。第二轮名义时刻 99 秒，窗口 6 秒，两者均在上一轮用户收齐后 15 ms 发出。 |

四个 Bundle 通过全量读取和转换。以上仿真测试采用小场景，未回放全部 65,856 条请求，未验证全球动态覆盖与地面拥塞。

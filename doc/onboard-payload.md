# 原始数据上传与星上预处理

六文件 Workload Bundle 使用原来的 Token 统计描述模型工作量，用字节描述无线链路的应用层负载。旧 Bundle 沿用原计量。新版在 workload_summary.json 中设置 `payload_format=raw_payload_v1` 和 `upload_scope=new_turn`。Fast 和 Detail 经过相同的 Engine 收发路径。

```text
地区 → Gateway → GSL / ISL → Cell 收齐本轮应用层载荷
                               ├─ 文本分词 ────┐
                               └─ 媒体解码及编码 ┤
                 等待两条路径、前驱和必要的 KV 迁移完成
                               ↓
           vLLM 按原 Prompt、输出长度与已有 KV 调度
                               ↓
               SysPrism 根据实际 Batch 估算推理时间
                               ↓
         可见输出反分词 → ISL / GSL → Gateway → 地区
```

## 生成

在仓库根目录运行。源目录不变，目标目录必须不存在。

```bash
python -m astermind.workload.convert_payload legacy/chat raw/chat --sizes measured.jsonl
python -m astermind.workload.convert_payload legacy/text raw/text --input-bytes-per-token 3.8 --output-bytes-per-token 4.1
python -m astermind.workload.convert_payload legacy/mm raw/mm --image-bytes-per-token 256
```

可选的 measured.jsonl 每行对应一个请求。文本可以给字节数或 UTF-8 原文，生成的 Bundle 只保留大小及测量来源。媒体传入实际编码后的文件大小和投影到语言模型的 Token 数，支持 image、audio、video。下面是三条独立的格式示例。

```jsonl
{"request_id":"r0","text_input":"你好","text_output":"你好！"}
{"request_id":"r1","text_input_bytes":49,"text_output_bytes":200}
{"request_id":"r2","text_input_bytes":12,"media":[{"kind":"image","size_bytes":351892,"tokens":1272}]}
```

- `new_user_tokens` 已包含媒体 Token。文本 Token 数为该值减去本轮全部媒体 Token。输入字节数为本轮文本字节与媒体文件字节之和。假定会话历史可由服务端取得，不对 KV 未命中的历史自动补传。完整 Prompt 长度和历史上限仍交给原调度器。KV 迁移按原路径单独传输。
- 没有原文时按 Token 乘系数向上取整。默认输入和输出系数分别来自 ShareChat 文本的 175815070 / 44109866 和 1616705093 / 371461580 字节每 Token。跨语言、模型和代码数据要单独标定。未提供实际媒体时需在原始 features 有对应的 image_tokens、audio_tokens 或 video_tokens 列表，并显式指定各类系数。示例的 256 是旧 ServeGen 图片估算假设。
- `request_features[request_id].payload` 保存文本大小、input_estimated、output_estimated 及各媒体的 estimated。下行只计可见文本。给定原文字节时须只提供可见部分。隐藏推理需已有 visible_output_tokens 或 visible_tail_tokens 标注，缺失时默认全部可见。按分块内可见 Token 占比分配下行字节，尾数自动补齐。
- 本口径不含 HTTP、JSON 封装、Base64 或额外报头。地区到 Gateway 仍按原地面传播延时，星地和星间链路使用上述字节数。

## 回放

在原场景中使用 workload_bundle 替代 requests，保留本场景的 Gateway 设备映射。下面给出多模态参数示例，数值仅说明配置方式，使用前应以目标设备的媒体编码器测量值替换。纯文本可省略 onboard_processing。

```json
{
  "workload_bundle": {
    "bundle": "../workloads-raw-jiateng/multimodal",
    "onboard_processing": {
      "tokenize_fixed_ns": 30468,
      "tokenize_ns_per_token": 1849,
      "detokenize_ns_per_token": 2153,
      "image": {"fixed_ns": 1000000, "ns_per_byte": 1, "ns_per_token": 10000}
    }
  },
  "output_delivery": "by_batch"
}
```

文本默认值取自仓库内 [SysPrism A800 主机微基准](../astermind/engine/compute/upstream/microbench/nvidia_a800/runtime/host_request_path/references/host_request_path_20260920.json) 的 encode intercept、encode per token 和 incremental detokenize。它们是 Xeon 8358 主机的代理值，未标定星载处理器。没有再加异步包装层、IPC 或流式服务框架开销。

每个 Cell 有三条独立 FIFO 队列，分别执行文本分词、媒体编码、输出反分词。各队列一次服务一个任务。非空文本耗时为固定开销加文本 Token 数乘单价。媒体按文件累加固定开销、压缩字节数乘单价、媒体 Token 数乘单价。音视频参数名为 audio、video。缺少相应媒体的时间参数会报错。反分词按可见 Token 计时，发送策略仍由 output_delivery 控制。测量流式 TTFT 和 TPOT 建议用 by_batch。

在结果 requests 中检查 upload_bytes、download_bytes（计划载荷）、upload_complete_ns、tokenize_ns、encode_media_ns、preprocess_ns（含排队和重叠）、input_ready_ns、cell_ready_ns、detokenize_ns、detokenize_wait_ns 和 last_detokenized_ns。TTFT 和 E2E 按用户实际收到输出的时刻计算。

本实现是基于 trace 长度的离散事件模拟，不执行真实分词、视觉网络或媒体生成。媒体编码器作为独立资源计时，尚未和推理 GPU 争用，也未额外计入其能耗。要做图像生成还需单独提供输出媒体大小、生成和编码模型。

## 六组工作负载的场景与量级

统计对象为上述原始字节口径下的一组实验 Bundle，含每条链的尾部调用和预热。前四组按首个 UTC 日的名义新增输入加全部生成 2,000 Token/s 抽样。后两组由 ServeGen 生成，取四个窗口，每窗预热 60 秒、测量 300 秒。各组的总调用数不能直接比较负载强度。

| 来源及场景 | 调用数 | 每会话调用 | 多轮会话 | 上行 / 下行 kB | 完整 Prompt | 新增输入 | 全部生成 / 可见生成 |
|---|---:|---:|---:|---:|---:|---:|---:|
| WildChat，短上下文通用对话 | 426,976 | 2.55 | 47.1% | 0.46 / 1.23 | 767 | 129 | 281 / 281 |
| ShareChat，ChatGPT 长回复助手 | 168,348 | 4.37 | 57.5% | 0.43 / 4.11 | 9,682 | 108 | 941 / 941 |
| Chutes GLM-5，长输入生产 API | 7,957 | 1.59 | 34.5% | 80.37 / 6.90 | 30,542 | 20,164 | 1,584 / 1,584 |
| TraceLab Codex，编程 Agent | 61,111 | 146.90 | 96.9% | 22.04 / 1.81 | 123,887 | 5,530 | 417 / 417 |
| ServeGen DeepSeek-R1，单轮推理 | 3,840 | 1.00 | 0% | 5.15 / 1.08 | 1,291 | 1,291 | 2,168 / 248 |
| ServeGen mm-image，图文理解、文本回复 | 3,840 | 1.00 | 0% | 222.04 / 0.59 | 1,473 | 1,473 | 135 / 135 |

最后四列为每次模型调用的算术均值，1 kB = 1,000 字节。调用数至少为 2 的会话计入多轮。WildChat、ShareChat 按原文计量，其余四组为估算。图像按每媒体 Token 256 字节换算。仅推理组标注隐藏输出，其他组按全部可见回放。模型名表示轨迹来源，仿真时的推理模型由部署配置指定。

- WildChat 和 ShareChat 均按绝对时间回放。前者回复短，适合观察固定网络延迟对 TTFT 的影响。后者生成量约为新增输入的 8.7 倍，适合测 Decode 吞吐、TPOT 和跨轮缓存。
- GLM-5 使用长度可用的 Chutes 子集，按时间和长度重建会话。它代表长输入，无法单凭长度断定具体任务。重点观察上行、Prefill 和长请求排队。
- Codex 每轮为一次 LLM 调用。续轮在收到上轮回复后再等待记录的间隔，中位数 2.17 秒。历史占完整 Prompt 总量的 95.5%，这描述可复用空间，实际 KV 命中率需另测。重点观察整条链的完成时间。
- 推理组约 88.6% 的生成 Token 不回传，适合比较首个可见 Token 时延、总生成开销与下行流量。图文组平均每次 1.62 张图，适合分离上行传输和媒体编码开销。

Token 数描述工作量的组成。要比较实际计算开销，还需固定服务模型和硬件，测量 KV 未命中的 Prefill、Decode 及媒体编码时间。

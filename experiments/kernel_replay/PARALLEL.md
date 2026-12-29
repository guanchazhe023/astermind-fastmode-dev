# GLM-5.3 的 Kernel 级复用与并行回放

本实验以 Huangjinwen 65f4ec5 为底座，沿用 jiateng 的事件框架。固定 SysPrism 8f3e0dc、GLM-5.3 FP8、H200、two_step、heuristic、graph NONE、路由种子 20261225。进程在启动时核验导出目录的内容。修改 dev 后需要重新核对版本和依赖，再重建表。

## 运行与校验

- `run.sh matrix` 在同一批输入上先跑 78 层，再跑优化版。核对计算皮秒、通信操作、分片字节、参与 Rank 及各 Rank 的先后顺序。测试输入中的 KV 块数用于限定形状，部署可服务容量还要由原生调度验收。
- `run.sh fast_mode` 使用 jiateng 的真实事件引擎。每批进入原生 vLLM 0.30 调度和更新，可指定场景文件或使用两星小负载。星内独占波次按解析模型计算。跨星波次和 KV 传输进入共享流调度器，禁止跨批缓存动态链路延时。设备和网络串行。P、D 池必须同构且 PP1。DP>1 使用 TP×DP 共享 EP。源端保留页面，目的端先预留，收到全部分片后进入 Decode，失败时释放。暂限无前缀复用的独立请求。
- `run.sh fast_mode --private-trace` 为 TP8 PP2/PP4 的独立 Cell 回放，支持原生调度和有边界的连续 Decode。单 Cell 具备专用的静态链路，星内解析，星间每次 PP 边界上 8 条流竞争。只在通信条件不变时缓存该解。多 Cell 的该项实验没有模拟跨 Cell 共享瓶颈。切勿把这里的速度套用到共享链路的 PD 或 Wide EP。

## 复用边界

1. 纯 TP 和 TP×PP 用 Dense+完整索引、MoE+共享索引、MoE+完整索引三种模板，按模型的实际层序和 PP 边界重建计算，计入段首元数据和接收拷贝。同构 TP 默认同批共享专家负载，分段对照使用 `--expert-scope stage`。DP×TP+EP 使用 18 层子图检查四层重复段，逐 Rank 更新，无法确认重复时回退全层。EP 的图仅在每个 DP 的 Decode 数目一致时复用，空分片也进键。
2. Decode 按宽度重新绑定 KV 长度、TopK 和专家路由。保留 Huangjinwen 的 8192 完整块在线复用，仅支持 Decode 前缀加一个未结束的 Prefill，合计 8192 个 Token。其余 Prefill 和 Mixed 在 TP8 PP2/4、DP1、EP1 下使用[在线结构复用](SHAPES.md)，未覆盖的批次在线构建三类代表层。没有按真实 P/M 轨迹训练或保存计划的入口。
3. 持久化表只含 Decode。主表按请求条数保存，支持 1 到 64，另有专家负载分类和单请求注意力价格。更换硬件、版本或配置时重新生成，旧的带 P/M 项的表会被拒绝。
4. 连续 Decode 只提交严格早于时间边界的前缀。超出预算的报价直接丢弃，下一次正常调度按实际输入重新估时。
5. `--local-single` 要求加载已校验的注意力表。仅在单请求 TP Decode 且长度在表内时，把静态分量、当前 KV 的注意力和八个不同专家的合计用原精度相加，省去进程间往返。越界和多请求仍进设备进程。
6. `--interior-step` 用于同时开启前缀缓存、汇总输出和连续 Decode 的 project 回放。只容得下一步时也允许增量更新。要求该步严格早于下一次外部事件，并且不改变活跃集合、不跨 KV 新增或发布边界。刚好同时发生就交回正常事件队列。
7. 对照双方将 vLLM 已调度请求规范化为相同的输入行、连续 KV 块编号和合成的步 ID。真实页面管理留在引擎中。没有保留物理页号对设备预测的影响。设备端关闭跨 Rank 通信计时，网络单独解算。测试比较该口径下的复用误差，不能验证真实 GPU 或在轨网络精度。

## 复现

按 [原回放环境](README.md) 配置 Python、源码、PYTHONPATH 和原生扩展。在仓库根目录的 Linux 文件系统运行。需要 C++17 和 OpenSSL 开发头文件。所有输出目录请使用新路径。

```bash
K=experiments/kernel_replay
T="$(mktemp -d)"
export SYSPRISM_EXPERT_DRAWS="$T/route.so" SYSPRISM_INTERVAL_LRU="$T/lru.so"
bash "$K/build_routes.sh" "$SYSPRISM_EXPERT_DRAWS"
bash "$K/build_lru.sh" "$SYSPRISM_INTERVAL_LRU"
bash "$K/run.sh" check_boundaries -v
bash "$K/run.sh" matrix 8_2 --cases "$PWD/$K/workloads/layers.json" >"$T/six.jsonl"
bash "$K/validate_live.sh" "$T/live" tp8pp2 ep8 pd-late
# 完整套件需要数小时，覆盖布局、两组 PP 表、实际到达、故障、短窗和重复实验。
bash "$K/validate_all.sh" "$T/all"
"$PYTHON" "$K/verify_parallel.py" "$T/all" >"$T/check.json"
```

## 专家负载与 PP 段首

`fast_mode` 及其 `--private-trace` 回放默认采用 `--expert-scope batch`，让同一个逻辑 Batch 里的所有 MoE 层和 PP 段共用第一组 Rank 的专家 Token 直方图。下一批会按新步号和 Token 数重采样。每段的实际 Rank、层数、启动条件、段首 Attention 元数据与接收端复制仍然单独处理。设备内通信按原方案分离。仅适用于同构 TP 或 TP×PP 且 DP1、EP1。它不适用于基于路由决定跨卡通信量的 EP。

使用 `--expert-scope stage` 复现 dev 的分段采样。完整参考、分片专家和多 DP 仍按原路由计算。两种假设共用同一套版本匹配的 Decode 静态表，切换本次代码需要先重建旧版表。对照应比较同一采样假设下的结果。完整图对照从 dev 的 78 层关键路径提取所有 75 次 routed MoE 调用，把对应的计算耗时替换成第一次的耗时，其他计算项保持不变。这样可以验证固定关键路径上的同构复用，无法证明这项假设等价于原生路由或实机。

```bash
K=experiments/kernel_replay
# T must be a new absolute directory. Configure the native helpers above.
for pp in 2 4; do
  bash "$K/variant.sh" prepare "$T/cert" "$pp"
  bash "$K/run.sh" check_shared "$pp"
  bash "$K/run.sh" check_shared "$pp" "$T/cert/p$pp.cat"
  for scope in stage batch; do
    bash "$K/variant.sh" replay "$T/cert" "$pp" "$T/p$pp-$scope" central 5-12 "$scope"
  done
done
```

## 对照分支入口

在 WSL/Linux 文件系统中配置好以上环境和扩展后使用以下入口。A 为 `Huangjinwen-Decode`。B 为 `Huangjinwen-Decode-PM`。两边分别按源码版本准备 Decode 表。两版使用相同采样口径和到达序列，输出前缀不同。

```bash
K=experiments/kernel_replay
# Set T to the same absolute, writable experiment folder in both shells.
bash "$K/variant.sh" prepare "$T/cert" 2
bash "$K/variant.sh" replay "$T/cert" 2 "$T/A-east" east 5-12
# In the B worktree
bash "$K/variant.sh" prepare "$T/certB" 2
bash "$K/variant.sh" replay "$T/certB" 2 "$T/B-east" east 5-12
"$PYTHON" -B "$K/review_variant.py" "$T/A-east" "$T/B-east"
```

将 PP 参数 2 换成 4 时重新 prepare。区域可选 east、central、west。窗口可选 5-12 或 30-60，分别表示预热秒数与到达秒数，随后排空。loop_s 计入首次模板生成，cold_s 单列启动。两版都使用独立静态 Cell 的流级竞争。汇总模式核对每 Cell 的有序价格摘要和请求级结果，完整事件另用 validate_window.sh。完整验证入口 validate_all.sh 的验收分组为 layouts、live、cert、windows、summaries、samples、geo、timing。

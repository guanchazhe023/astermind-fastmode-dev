# Decode Attention 的三个等价条件

核对 [SysPrism 8f3e0dc](https://github.com/Popuffu/midlayer_hw_model/tree/8f3e0dcb44fe2b7f92a9d9f563b84b6c2242a30a/src/kernel)，入口会校验 3675 个文件。结论限于这里的 GLM-5.3 FP8、H200、TP8、PP2/4、DP1 EP1、two_step、每行一个 Decode token、独立冷启动的预测上下文。比较对象是原始 Kernel 延时，不包含诊断报告或硬件实测精度。

下文路径相对原始 dev 的 src/kernel。B 是本批请求数，Lᵢ 是本次写入后的可见 KV 长度，Pᵢ = ceil(Lᵢ/256)。同一宽度固定硬件和 dev 的启动规格。换部署或版本须重新验证。

## 1. Logits 可以跳过逐对象 LRU，但仍按本批长度算访存和流水线

- memory_sparse_indexer.py:341–526 为每个请求分配不同的对象。单行时尾块可见范围等于尾块本身，Q 读 32×132+4 字节，KV 读 132Lᵢ 字节。物理输出写 2Pᵢ 个 512 字节块。合计 R=4228B+132ΣLᵢ，W=1024ΣPᵢ。
- R+W+(4+8192+16384)B 不超过 L2 容量是充分条件。括号包含长度、输出以及每行预留的最大同值处理区。即便所有对象同时保留也不会淘汰。首次读取全未命中，故 L2 读写为 R、W，HBM 读取 R，脏写回 0。超过上界时不能推出这个结论，走 dev。
- predictors/sparse_attn_indexer.py:530、957–1055、1366–1401 的物理 scores 使用空通用计算需求和 132 个 SM，对应 sm_fraction=1。新版直接调用 dev 的 source_stage_lru_memory_ns。每个工作单元的任务分配只取决于有序 Pᵢ，保留 dev 的分配和流水线函数。历史块数 Σ(Pᵢ−1)，故历史占多数等价于 ΣPᵢ>2B，另保留原权重挤出条件。按原顺序取流水线和访存较大值，再应用提交延时及下限。只缓存流水线部分。

## 2. TopK 可以复用短行结果，无需为 1 到 2048 分别存表

- predictors/sparse_attn_indexer.py:435–466、766–820、1055–1127。限定 cooperative、capacity_bound 和 K=2048。Lᵢ≤2048 的行直接跳过计数，短行额外下限只适用于 2048<Lᵢ≤16384。全部短行时相同 B 只有固定长度元数据读取和选中索引写入。一个值即可覆盖。
- 有长行时继续调用 dev 的动作统计及短行下限函数。上一步已经写入分数，同值工作区先写后读，容量条件保证命中。若 dev 给出读取条数 r、同值条数 t，则 L2 读 4r+4B+8t、写 8192B+8t，HBM 仅读 4B。超过 16384 的额外遍历和工作区按原逻辑保留。选择阶段共享内存服务量在该路由为零。
- 单请求 KV=2…65536 的整段 Attention 精确逐长度表是分支已有的另一项优化，和上述常数无关。

## 3. Sparse Attention 不能无条件当常数

- launch_config/glm_sparse.py 与 predictors/sparse_attn.py:373–545。仅对固定容量 2048、q=1、无 reused_selection_kv_lens 的 flattened/native FP8 路径，分区、CTA、波数、计算量和写回布局由启动配置及容量确定。长度影响经 v=Σmin(Lᵢ,2048) 进入。主阶段读取增加 656v 字节，remap 读取增加 4v，native 另写 4v。完全饱和时部分双行启动有 full_first_panel 就绪延时，必须独立求值。
- 在 B≤v<2048B 内，计算和启动下限固定。predictors/common.py:2819、3011、memory_path_solver.py:1950–2044、2131–2314、2444 附近的本配置分支中，L2 与 DRAM 的需求同步增长，事务大小和各级事务数比固定。发射并行度、未完成请求槽数和服务率不随 v 改变。首笔响应固定，后续服务时间随事务数单调不减。固定方向带宽下的读写服务取和或最大值仍单调。formula.py:7790–8012、8279、8515–8575 及 _packed_glm_stage_prediction 对这些项加固定开销及取最大值，保持单调性。
- 因而同一规格各阶段在 v=B 和 2048B−1 的原始时间完全相等时，区间内部只能相等。代码逐个 Kernel 比较未加权总时间和分组时间，任一不同就停用此化简。饱和点 v=2048B 单算。这里的依据是固定路径单调性和端点相等同时成立，端点抽样本身不足以证明等价。
- 有跨 Kernel 内存状态、超过 L2 上界或不能确认常值等情况回到 dev。回退缓存只允许该规格下完整有序 KV 向量相同。模型或启动契约不符时可能在初始化阶段拒绝运行。详见 [实现](attention.py)、[P/M 规则](SHAPES.md) 和 [结果与复跑](VALIDATION64.md)。

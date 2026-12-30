"""Explicit independent parallel strategy over complete source kernel programs.

TP gathers output-column shards before the next operator. EP owns routed
experts independently. PP traverses all layers; CP keeps replicated KV.
This is a declared analytical program, not native vLLM deployment evidence.
"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import ceil
from time import perf_counter

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import project_specification_call
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import predict
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, KernelType, KernelSpec, PhysicalTransferConfig, linear_expert_partition
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import DeploymentConfig, ScaleOutNetwork, WorkerPoolConfig
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import build_deployment_plan
from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import gqa_model_source, mla_model_source
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_kernel_plan import KernelCall
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import bind_communication_call, lower_operator_graph
from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import (
    dsv4_postload_parameter_bytes, dsv4_model_buffer_bytes, kimi_k3_marlin_postload_parameter_bytes,
    v41_device_engram_table_bytes, dsv4_parallel_postload_parameter_bytes, dsv4_request_cache_peak,
)
from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import RequestSpec
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import DEEPSEEK_V4_FLASH_CONFIG_SHA256
from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import RuntimeInputs, ExpertRoutingInput, K3SourceInputs
from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import source_devices, build_step_operator_graph
from .parallel_config import ParallelConfig
from .pp import pipeline_layer_ranges_for_model
from .rank_groups import rank_coordinates, stage_peer_offsets
from .ep import independent_reductions, local_expert_counts


class AnalyticalParallelError(ValueError):
    """Physical geometry limitation, distinct from missing implementation."""


def expert_reductions(spec):
    """Only the down projection contributes a hidden partial sum across TP and EP."""
    if spec.variant == "w1":
        return ()
    payload = spec.shape["tokens"] * spec.shape["hidden"] * DTYPE_BYTES[spec.dtype]
    return tuple((axis, "all_reduce", payload) for axis in independent_reductions())


def _shard(value, degree, label):
    if value % degree:
        raise AnalyticalParallelError(f"{label}={value} is not divisible by degree={degree}")
    return value // degree


def _shard_bmm_columns(spec, tp, call_id):
    """Project BF16 [B,K,N] weights and [B,M,N] outputs onto N/TP columns.

    The gathered A view is replicated. A head's B storage may contain both
    key and value matrices. Shard each matrix in its own output dimension,
    retaining the shared parent, the transpose and the key/value order.
    """
    a, weight, output = spec.attributes["bmm_operand_views"]
    b, m, n, k = (spec.shape[axis] for axis in ("b", "m", "n", "k"))
    width = DTYPE_BYTES[spec.dtype]
    matrix_bytes = k * n * width
    batch, row, column, offset, capacity = weight
    # The companion matrix can have a different width. Shared key and
    # value storage has a common latent stride and no gap between views.
    leading = (row, column, offset) == (n * width, width, 0)
    trailing = (row, column) == (width, k * width) and offset + matrix_bytes == batch
    equal_matrices = (batch % matrix_bytes == offset % matrix_bytes == 0
                      and (row, column) in ((n * width, width), (width, k * width)))
    if (capacity != b * batch or offset < 0 or offset + matrix_bytes > batch
            or batch % (tp * width) or offset % (tp * width)
            or not (equal_matrices or (leading and batch % row == 0) or (trailing and offset % column == 0))):
        raise NotImplementedError(f"{call_id}: BMM column sharding needs whole dense weight matrices per batch")
    if (output[:2] not in ((m * n * width, n * width), (n * width, b * n * width))
            or output[2:] != (width, 0, b * m * n * width)):
        raise NotImplementedError(f"{call_id}: BMM column sharding needs a dense batch- or token-major output")
    local_weight = (batch // tp, row // tp if row == n * width else row, column, offset // tp, capacity // tp)
    local_output = (output[0] // tp, output[1] // tp, width, 0, output[4] // tp)
    return {"bmm_operand_views": (a, local_weight, local_output),
            "b_batch_stride_elements": local_weight[0] // width,
            "c_batch_stride_elements": local_output[0] // width}


def _layer(name):
    for component in name.replace(":", ".").split("."):
        if component.startswith("layer-"):
            return int(component[6:])
    components = name.replace(":", ".").split(".")
    for index, component in enumerate(components):
        if component == "layers":
            return int(components[index + 1])
    return None


class AnalyticalParallelPredictor:
    """Full single-request analytical execution; cache specs, never durations."""

    def __init__(self, model, hardware, *, gpus_per_node=8, memory_reserve_bytes=0, seed=0, rank_nic_ids=None,
                 request=None, scale_up=None, scale_out=None, io_topology=()):
        if not isinstance(hardware, HWSpec) or not hardware.is_specification_projection:
            raise TypeError("independent strategy requires explicitly projected Roofline HWSpec")
        for name, value, minimum in (("gpus_per_node", gpus_per_node, 1),
                                    ("memory_reserve_bytes", memory_reserve_bytes, 0), ("seed", seed, 0)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if model.is_dspark_draft:
            raise NotImplementedError("DSpark needs paired target/draft execution; a draft alone is not a complete model")
        if request is not None:
            if not isinstance(request, RequestSpec):
                raise TypeError("declared independent analysis requires a RequestSpec")
            if request.prefix_hit_tokens or request.private_prefix is not None or not request.output_tokens:
                raise ValueError("independent analysis requires a cold prompt and at least one output")
            request.validate_token_identity(model.vocab_size, require_complete=True)
        self.request = request
        self.model, self.hardware = model, hardware
        self.device_engram = model.v41_semantics is not None and hardware.is_aggregate_gpu_projection
        self.gpus_per_node, self.reserve, self.seed = gpus_per_node, memory_reserve_bytes, seed
        if rank_nic_ids is not None:
            if not isinstance(rank_nic_ids, (list, tuple)) or not rank_nic_ids:
                raise ValueError("rank_nic_ids must be a nonempty sequence in physical rank order")
            rank_nic_ids = tuple(rank_nic_ids)
            # Check the whole placement, including ranks in distinct groups.
            hardware.specification_rank_link(intra_node=False, participant_nic_ids=rank_nic_ids)
        self.rank_nic_ids = rank_nic_ids
        self.scale_up = hardware.resolve_scale_up(scale_up) if scale_up is not None else None
        if scale_out is not None and type(scale_out) is not ScaleOutNetwork:
            raise TypeError("expected a ScaleOutNetwork")
        self.scale_out = scale_out
        self.io_topology = tuple(io_topology)
        self.placed_ports = self.scale_up is not None or scale_out is not None or bool(self.io_topology)
        if self.placed_ports and rank_nic_ids is not None:
            raise NotImplementedError("independent RoCE groups cannot also bind a second network")
        self._projection_specs = {}
        self.deployment = build_deployment_plan(
            DeploymentConfig("colocated", (WorkerPoolConfig("main", "colocated", hardware.hardware_id),)),
            num_layers=model.num_hidden_layers, num_experts=model.num_experts)

    @property
    def model_identity(self):
        return self.model.model_id if self.model.model_id is not None else f"{self.model.model_type}:{self.model.config_sha256}"

    def _runtime(self, q, prompt, prefix, *, scheduled_ids=None, sequences=1):
        model = self.model
        if scheduled_ids is not None:
            if (model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256 or self.request is not None
                    or len(scheduled_ids) != q * sequences):
                raise ValueError("scheduled token IDs must cover the complete Flash step")
            current_ids = scheduled_ids
        elif self.request is None:
            current_ids = (1,) * q
        else:
            history = self.request.prompt_token_ids + self.request.output_token_ids
            if prompt != self.request.input_tokens or prefix + q > len(history):
                raise ValueError("source shard exceeds the declared request transcript")
            current_ids = history[prefix:prefix + q]
        layout = "paged_varlen" if model.attention_layout == "standard_gqa" else "mla"
        if layout == "mla":
            source, sampler, version = mla_model_source(model)
        else:
            source, sampler, version = gqa_model_source(self.hardware.hardware_id, "0.30.0", model.compute_dtype)
        common = dict(model_execution_version=version, embedding_token_ids=current_ids,
                      symbolic_forward_source=source, target_sampling_source=sampler)
        if layout == "mla" and model.attention_layout != "dsv4_sparse_mla":
            common.update(symbolic_source_max_model_len=model.max_position_embeddings,
                          symbolic_source_max_batched_tokens=max(q, 8192))
        if model.attention_layout == "dsv4_sparse_mla":
            common.update(v4_eager_metadata_source="vllm_0_30_eager_dict_all_valid",
                          v4_routing_source="vllm_0_30_modular_cuda_top6_pure_text",
                          v4_source_max_model_len=model.max_position_embeddings,
                          v4_source_max_batched_tokens=max(q * sequences, 8192), v4_source_use_deep_gemm=False,
                          v4_source_prompt_lengths=(prompt,) * sequences, v4_indexer_selection_source="declared_causal_topk")
            if model.model_type == "deepseek_v41":
                common["v41_token_ids_by_request"] = {"request": (1,) * (prefix + q) if self.request is None else history}
        elif model.attention_layout == "dsa_mla":
            common.update(glm_indexer_selection_source="declared_causal_topk",
                          glm_prefill_attention_source="force_sparse_mqa" if prefix > 0 and q > 1 else None,
                          symbolic_source_prompt_lengths=(prompt,), symbolic_workspace_initial_capacity_bytes=(0,))
        elif model.attention_layout == "mla":
            if model.weight_dtype == "mixed_int4_bf16":
                common["symbolic_source_prompt_lengths"] = (prompt,)
        elif model.attention_layout == "hybrid_kda_mla":
            state = K3SourceInputs(request_ids=("request",), slot_mapping=tuple(range(prefix, prefix + q)),
                state_indices_by_layer=tuple((1,) if kind == "kda" else ()
                    for kind in model.kimi_k3_semantics.layer_attention_types),
                cache_capacity_tokens=prefix + q, state_pool_slots=2,
                prefill_output_source="supports_out" if q > 1 else None)
            common["model_source_inputs"] = state
        elif model.attention_layout == "standard_gqa":
            common["norm_source_batch_invariant"] = (
                False if self.hardware.supports_source_contract("vllm_source_vector_launch_binding") else None)
        else:
            raise NotImplementedError(f"source for {model.model_type}/{model.attention_layout} is not connected")
        routing = (ExpertRoutingInput.seeded_assumption("uniform_declared", self.seed)
                   if model.num_experts else ExpertRoutingInput.not_applicable())
        return RuntimeInputs(routing, layout, "uniform", **common)

    @lru_cache(maxsize=256)
    def _calls(self, phase, q, prefix, prompt):
        step = ScheduleStep(phase, "main", (ScheduledRequest("request", phase,
            q if phase == "prefill" else 0, q if phase == "decode" else 0, prefix),),
            attention_kv_layout="paged_varlen" if self.model.attention_layout == "standard_gqa" else "mla")
        return self.source_calls(step, self._runtime(q, prompt, prefix))

    def source_calls(self, step, runtime):
        """Lower the actual per-sequence prefixes with the same logical program used by strategy sweeps."""
        graph = build_step_operator_graph(step, self.model, self.deployment.source,
            runtime_inputs=runtime.source, devices=source_devices({self.hardware.hardware_id: self.hardware}))
        plan = lower_operator_graph(graph, self.deployment, {self.hardware.hardware_id: self.hardware})
        calls = tuple(plan.logical_calls()) if plan.block_repeats else plan.calls
        layers = {_layer(call.call_id) for call in calls}
        if not set(range(self.model.num_hidden_layers)).issubset(layers):
            raise ValueError("source kernel program does not cover every decoder layer")
        return calls

    @lru_cache(maxsize=1)
    def _network_plan(self, parallel):
        """Use the Serving rank placement and physical port contracts for installed links."""
        from astermind.engine.compute.uni3sim.src.serving.deployment.resources import build_worker_pool
        pool = build_worker_pool("main", "colocated", self.hardware.hardware_id, parallel,
            model=self.model, backend="communication_roofline", ranks_per_node=self.gpus_per_node, scale_out=self.scale_out)
        plan = build_deployment_plan(DeploymentConfig("colocated", (pool,)),
            num_layers=self.model.num_hidden_layers, num_experts=self.model.num_experts)
        plan = plan.with_communication("communication_roofline", self.io_topology, scale_up=self.scale_up)
        plan.validate_installed_network({self.hardware.hardware_id: self.hardware})
        if parallel.context_parallel_size > 1:
            # Shards can have unequal payloads. Do not price simultaneous
            # context lanes independently when they use a common uplink.
            owners = {}
            for rank in range(parallel.worker_count):
                ports = []
                if self.scale_out is not None:
                    ports.append(("nic", self.scale_out.rank_nic_ids[rank]))
                if self.io_topology:
                    ports.extend((kind, name) for kind, name, _ in plan.io_by_rank[rank].ports()
                                 if name is not None and kind != "memory")
                for key in ports:
                    lane = rank_coordinates(parallel, rank).context
                    if key in owners and owners[key] != lane:
                        raise NotImplementedError("concurrent context shards sharing ports need a joint service model")
                    owners[key] = lane
        return plan

    @lru_cache(maxsize=4096)
    def _stage_groups(self, parallel, stage, axis, context_lane=None):
        """Return physical peers representing each distinct link class at a stage.

        Node-relative links repeat after a whole-node shift. Explicit port
        mappings require the actual groups, including concurrent context lanes.
        """
        groups = {}
        occupied_nics = set()
        # Physical NIC identities need the complete set of simultaneously
        # active groups. Only node-relative service may collapse translations.
        if self.placed_ports:
            return tuple(stage_peer_offsets(parallel, stage, axis, parallel.worker_count, context_lane))
        mapped = self.rank_nic_ids is not None
        for participants in stage_peer_offsets(parallel, stage, axis,
                parallel.worker_count if mapped else self.gpus_per_node, None if mapped else context_lane):
            if mapped:
                nics = self._participant_nics(participants)
                if occupied_nics.intersection(nics):
                    raise NotImplementedError("concurrent RoCE groups sharing a NIC lack a joint service model")
                occupied_nics.update(nics)
                if context_lane is None or rank_coordinates(parallel, participants[0]).context == context_lane:
                    groups[nics] = participants
                continue
            link = self._link(participants)
            if link not in groups:
                groups[link] = participants
            if len(groups) == 2:
                break
        return tuple(groups.values())

    def _participant_nics(self, participants):
        if self.rank_nic_ids is None:
            return ()
        if any(type(rank) is not int or not 0 <= rank < len(self.rank_nic_ids) for rank in participants):
            raise ValueError("rank_nic_ids does not cover all physical participants")
        return tuple(self.rank_nic_ids[rank] for rank in participants)

    def _link(self, participants):
        intra_node = min(participants) // self.gpus_per_node == max(participants) // self.gpus_per_node
        return self.hardware.specification_rank_link(intra_node=intra_node,
            participant_nic_ids=self._participant_nics(participants))

    @lru_cache(maxsize=4096)
    def _transfer_spec(self, operation, payload, participants, parallel=None):
        if self.placed_ports:
            plan = self._network_plan(parallel)
            pool, = (p for p in plan.worker_pools.values() if participants[0] in p.ranks)
            if operation == "send_recv":
                stage = rank_coordinates(parallel, participants[0]).pipeline
                route = pool.pipeline_p2p_for(stage, stage + 1, source_rank=participants[0])
                network = pool.network_binding(participants)
            else:
                route = pool.collective_for(operation, participants=participants)
                network = {}  # bind_communication_call projects the collective ports.
            link, resource = route.link, route.resource_id
        else:
            link = self._link(participants)
            resource = f"analytical:{link}"
            network = dict(participant_nic_ids=self._participant_nics(participants))
        transfer = PhysicalTransferConfig(
            algorithm={"all_gather": "ring", "all_reduce": "ring", "send_recv": "send_recv"}[operation],
            bytes=ceil(payload), direction="collective" if operation != "send_recv" else "point_to_point",
            link=link, topology="point_to_point" if operation == "send_recv" else "ring",
            participants=participants, operation=operation,
            bytes_semantics="payload" if operation == "send_recv" else "per_rank_input",
            ring_order=() if operation == "send_recv" else participants,
            source_rank=participants[0] if operation == "send_recv" else None,
            destination_rank=participants[1] if operation == "send_recv" else None,
            reduction="sum" if operation == "all_reduce" else None,
            resource_id=resource, backend="communication_roofline", **network)
        spec = KernelSpec(kind=KernelType.COMMUNICATION, hardware_id=self.hardware.hardware_id, transfer=transfer)
        if not self.placed_ports:
            return spec
        call = KernelCall("exchange", spec, pool.name, participants[0], resource, ("exchange",))
        return bind_communication_call(call, plan, {self.hardware.hardware_id: self.hardware}).kernel_spec

    def _communication(self, parallel, stage, axis, operation, payload, *, context_lane=None):
        groups = self._stage_groups(parallel, stage, axis, context_lane)
        if not groups or not payload:
            return 0.0
        if not self.placed_ports:
            return max(predict(self._transfer_spec(operation, payload, peers), self.hardware, "operator_roofline").t_total_s
                       for peers in groups)
        # Concurrent groups share only identical directional port IDs. Each
        # isolated prediction already includes its own stream and link delay.
        services = Counter()
        longest = 0.0
        for peers in groups:
            spec = self._transfer_spec(operation, payload, peers, parallel)
            price = predict(spec, self.hardware, "operator_roofline")
            longest = max(longest, price.t_total_s)
            services.update({k: v for k, v in price.t_per_resource.items() if k.startswith("io:")})
        return max(longest, max(services.values(), default=0.0))

    def _derive_project_specs(self, call, tp, ep):
        spec = project_specification_call(call.kernel_spec, self.hardware)
        shape, attrs = dict(spec.shape), dict(spec.attributes)
        transfers = []
        if spec.kind is KernelType.GEMM and spec.variant != "kimi_k3_nope_bmm":
            shape["n"] = _shard(shape["n"], tp, f"{call.call_id}.output_columns")
            program = attrs["mathematical_program"] if "mathematical_program" in attrs else None
            block_fp8 = program in ("block_fp8_fp32_scales_v1", "block_fp8_quantized_input_fp32_scales_v1",
                                    "batched_fp8_quantized_input_fp32_scales_v1")
            if tp > 1 and block_fp8 and shape["n"] % 128:
                raise NotImplementedError(f"{call.call_id}: TP output boundary splits a 128-column FP8 scale block")
            if tp > 1 and "bmm_operand_views" in attrs:
                attrs.update(_shard_bmm_columns(spec, tp, call.call_id))
            elif tp > 1 and spec.variant == "batched_gemm":
                attrs["b_batch_stride_elements"] = shape["k"] * shape["n"]
                attrs["c_batch_stride_elements"] = (shape["n"] if attrs["batch_layout"] == "einsum_bhr_hdr_bhd"
                    else shape["m"] * shape["n"])
            output_dtype = spec.dtype
            if "output_dtype" in attrs and attrs["output_dtype"] is not None:
                output_dtype = attrs["output_dtype"]
            transfers.append(("tensor", "all_gather",
                shape["b"] * shape["m"] * shape["n"] * DTYPE_BYTES[output_dtype]))
        elif (spec.kind is KernelType.VECTOR and spec.variant == "gather"
                and "mathematical_program" in attrs and attrs["mathematical_program"] == "v41_device_engram_lookup_v1"):
            # Each rank loads only its hash heads. Gather BF16 records before
            # the replicated gate, keeping the hash calculation replicated.
            rows = _shard(shape["rows"], tp, "Engram lookup rows")
            elements = rows * shape["hidden"]
            shape.update(rows=rows, element_count=elements, elements=elements)
            attrs["index_count"] = rows
            transfers.append(("tensor", "all_gather", elements * DTYPE_BYTES[spec.dtype]))
        elif spec.kind is KernelType.FUSED_MOE:
            if ep > 1 and "mathematical_program" in attrs:
                if attrs["mathematical_program"] == "block_fp8_swiglu_v1":
                    attrs["mathematical_program"] = "block_fp8_replicated_ep_swiglu_v1"
                elif attrs["mathematical_program"] == "unquantized_bf16_swiglu_v1":
                    attrs["mathematical_program"] = "unquantized_bf16_grouped_swiglu_v1"
            shape["intermediate"] = _shard(shape["intermediate"], tp, f"{call.call_id}.intermediate")
            logical = (_shard(attrs["source_logical_intermediate"], tp, f"{call.call_id}.logical_intermediate")
                       if "source_logical_intermediate" in attrs else shape["intermediate"])
            if spec.variant == "kimi_k3_marlin_experts":
                group = 32
            elif "routed_weight_dtype" in attrs and attrs["routed_weight_dtype"] == "fp8":
                group = 128
            else:
                group = attrs["weight_group_size"] if "weight_group_size" in attrs else 0
            if tp > 1 and group and logical % group:
                raise NotImplementedError(f"{call.call_id}: expert TP boundary splits a {group}-column quantization group")
            if "source_logical_intermediate" in attrs:
                shape["intermediate"] = ceil(logical / 128) * 128
                attrs.update(source_logical_intermediate=logical,
                             source_marlin_padding_columns=shape["intermediate"] - logical)
            if (spec.variant == "kimi_k3_marlin_experts" or
                    ("mathematical_program" in attrs and attrs["mathematical_program"] in
                     ("block_fp8_replicated_ep_swiglu_v1", "dsv4_mxfp4_w4a16_swiglu_v1",
                      "kimi_ep_marlin_swiglu_v1"))):
                attrs["source_projection_scope"] = "replicated_tokens_rank_local_experts"
            # Kimi applies SiLU to every top-k row even on an owner with
            # no local matrix rows. Its map-aware reduction still writes Y.
            unmasked_activation = ("mathematical_program" in attrs
                and attrs["mathematical_program"] == "kimi_ep_marlin_swiglu_v1")
            specs = []
            for rank in range(min(ep, shape["experts"])):
                owned = linear_expert_partition(shape["experts"], ep, rank)
                counts = local_expert_counts(attrs["tokens_per_expert"], owned)
                if unmasked_activation or any(counts):
                    specs.append(replace(spec, shape=shape, attributes={**attrs,
                        "expert_parallel_size": ep, "expert_rank": rank, "owned_experts": owned,
                        "local_tokens_per_expert": counts}))
            if sum(sum(local.attributes["local_tokens_per_expert"]) for local in specs) != sum(attrs["tokens_per_expert"]):
                raise ValueError("EP partitions lost or duplicated routed assignments")
            return tuple(specs), expert_reductions(spec)
        elif spec.kind in (KernelType.FLASH_ATTN, KernelType.SPARSE_ATTN, KernelType.EAGER_ATTN):
            if "num_query_heads" in shape:
                live_heads = attrs["live_query_heads"] if "live_query_heads" in attrs else shape["num_query_heads"]
                local_heads = _shard(live_heads, tp, f"{call.call_id}.query_heads")
                if "live_query_heads" in attrs:
                    attrs["live_query_heads"] = local_heads
                    shape["num_query_heads"] = -(-local_heads // 64) * 64
                else:
                    shape["num_query_heads"] = local_heads
                if "num_kv_heads" in shape:
                    kv = shape["num_kv_heads"]
                    if kv < tp and tp % kv:
                        raise AnalyticalParallelError("KV heads cannot be replicated equally across tensor ranks")
                    shape["num_kv_heads"] = _shard(kv, tp, "kv_heads") if kv >= tp else 1
                if "padded_query_heads" in shape:
                    shape["padded_query_heads"] = shape["num_query_heads"]
                dim = shape["v_head_dim"] if "v_head_dim" in shape else shape["head_dim"]
                transfers.append(("tensor", "all_gather", shape["batch"] * shape["q_len"] * local_heads
                    * dim * DTYPE_BYTES[spec.dtype]))
        return (replace(spec, shape=shape, attributes=attrs),), tuple(transfers)

    def _project(self, call, tp, ep):
        key = (id(call), tp, ep)
        if key not in self._projection_specs:
            if len(self._projection_specs) >= 65536:
                self._projection_specs.clear()
            self._projection_specs[key] = (call, self._derive_project_specs(call, tp, ep))
        source, (specs, transfers) = self._projection_specs[key]
        if source is not call:
            raise ValueError("projection source identity changed")
        return specs, transfers

    def _phase(self, phase, q, prefix, prompt, parallel, stage_for_layer, context_lane):
        # The first and last slots contain the entry and exit operators. Each
        # interior slot corresponds to a decoder layer and its complete calls.
        compute = [0.0] * (self.model.num_hidden_layers + 2)
        communication = [0.0] * len(compute)
        calls = self._calls(phase, q, prefix, prompt)
        seen_layer = False
        for call in calls:
            index = _layer(call.call_id)
            if index is None:
                slot = len(compute) - 1 if seen_layer else 0
            else:
                slot = index + 1
                seen_layer = True
            stage = stage_for_layer[slot]
            specs, transfers = self._project(call, parallel.tensor_parallel_size, parallel.expert_parallel_size)
            if not specs:
                raise ValueError("source operator has no active physical shard")
            duration = max(predict(spec, self.hardware, "operator_roofline").t_total_s for spec in specs)
            if call.kernel_spec.kind in (KernelType.COMMUNICATION, KernelType.MEMCPY):
                communication[slot] += duration
            else:
                compute[slot] += duration
            communication[slot] += sum(self._communication(parallel, stage, *transfer, context_lane=context_lane)
                                       for transfer in transfers)
        return compute, communication, len(calls)

    @lru_cache(maxsize=1)
    def _weights(self):
        model = self.model
        if model.attention_layout == "hybrid_kda_mla":
            return tuple(kimi_k3_marlin_postload_parameter_bytes(model, ParallelConfig()).items()), 0, "source_postload"
        if model.model_type == "deepseek_v4":
            if self.hardware.is_aggregate_gpu_projection:
                # Match the Serving reference inventory. No SM90 provider is selected.
                entries = dsv4_parallel_postload_parameter_bytes(model, ParallelConfig(), 0)
                scope = "reference_fp8_mxfp4"
            else:
                entries = dsv4_postload_parameter_bytes(model, ParallelConfig(), hardware_id=self.hardware.hardware_id,
                    linear_backend="deep_gemm", routed_backend="marlin")
                scope = "source_postload"
            buffers = sum(dsv4_model_buffer_bytes(model, ParallelConfig(), max_batched_tokens=8192).values())
            return tuple(entries.items()), buffers, scope
        entries = []
        widths = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "int4": 0.5, "mxfp4": 0.5}
        prompt = self.request.input_tokens if self.request is not None else 128
        for call in self._calls("prefill", prompt, 0, prompt):
            spec = call.kernel_spec
            s, a = spec.shape, spec.attributes
            if spec.kind is KernelType.GEMM:
                count = s["b"] * s["n"] * s["k"]
                if "weight_dtype" in a:
                    dtype = a["weight_dtype"]
                elif "mathematical_program" in a and a["mathematical_program"] is not None and "fp8" in a["mathematical_program"]:
                    dtype = "fp8"
                else:
                    dtype = spec.dtype
                size = ceil(count * widths[dtype])
                if dtype == "fp8":
                    group, scale_bytes = (32, 1) if model.model_type == "deepseek_v41" else (128, 4)
                    size += s["b"] * ceil(s["n"] / group) * ceil(s["k"] / group) * scale_bytes
                elif dtype in ("int4", "mxfp4"):
                    size += ceil(count / model.weight_group_size) * (2 if dtype == "int4" else 1)
                entries.append((call.call_id, size))
            elif spec.kind is KernelType.FUSED_MOE:
                # A split SwiGLU owns gate/up at W1 and down at W2.
                # A fused call owns all three matrices and their scale grids.
                matrices = {"w1": 2, "w2": 1, "routed_experts": 3, "kimi_k3_marlin_experts": 3}[spec.variant]
                count = matrices * s["experts"] * s["hidden"] * s["intermediate"]
                dtype = a["routed_weight_dtype"]
                size = ceil(count * widths[dtype])
                if dtype in ("int4", "mxfp4"):
                    size += ceil(count / a["weight_group_size"]) * (2 if dtype == "int4" else 1)
                elif dtype == "fp8":
                    size += matrices * s["experts"] * ceil(s["hidden"] / 128) * ceil(s["intermediate"] / 128) * 4
                entries.append((call.call_id + ".experts", size))
        entries.append(("embedding", model.vocab_size * model.hidden_size * model.dtype_bytes))
        entries.extend((f"layer-{layer}.norm", 2 * model.hidden_size * model.dtype_bytes)
                       for layer in range(model.num_hidden_layers))
        entries.append(("final_norm", model.hidden_size * model.dtype_bytes))
        buffers = (2 * 8192 * 24 * model.v41_semantics.engram_head_dim * 2
                   if model.model_type == "deepseek_v41" else 0)
        return tuple(entries), buffers, "source_tensor_estimate"

    @lru_cache(maxsize=512)
    def _capacity(self, tp, pp, ep, tokens, input_tokens, *, batch_size=1, decode_only=False, remote_experts=False):
        if remote_experts and not decode_only:
            raise ValueError("only a dedicated decode instance can release routed weights")
        entries, buffers, scope = self._weights()
        max_rows = batch_size * (1 if decode_only else input_tokens)
        if self.device_engram:
            table_shards = v41_device_engram_table_bytes(self.model, tp)
        if self.model.model_type == "deepseek_v4":
            buffers = sum(dsv4_model_buffer_bytes(self.model, ParallelConfig(),
                max_batched_tokens=max(max_rows, 8192)).values())
        elif self.model.model_type == "deepseek_v41":
            buffers = 2 * max(input_tokens, 8192) * 24 * self.model.v41_semantics.engram_head_dim * 2
        elif self.model.attention_layout == "hybrid_kda_mla":
            # This strategy gathers projections and replicates complete state.
            # Use the same two slots as _runtime and retain the index cache
            # alongside the latent cache on each gated DSA layer.
            kinds = self.model.kimi_k3_semantics.layer_attention_types
            payload = self.model.kimi_k3_source_cache_payload(tensor_parallel_size=1,
                kda_state_slots=2, mla_tokens=tokens, mamba_cache_dtype="bfloat16",
                mamba_ssm_cache_dtype="float32", mla_cache_dtype="bfloat16", use_kda_recoverssm=False)
            kda_layers = kinds.count("kda")
            kda_bytes = (payload["kda_convolution_state"] + payload["kda_recurrent_state"]) // kda_layers
            mla_bytes = payload["mla_latent_cache"]
            if self.model.index_topk:
                mla_bytes += payload["dsa_index_cache"]
            mla_bytes //= len(kinds) - kda_layers
        stages = []
        for stage, (lo, hi) in enumerate(pipeline_layer_ranges_for_model(self.model, pp)):
            weight_bytes = 0
            for name, size in entries:
                layer = _layer(name)
                if layer is not None and not lo <= layer < hi:
                    continue
                embedding = "embedding" in name or "embed_tokens" in name
                if layer is None and stage != (0 if embedding else pp - 1):
                    continue
                replicated = embedding or "norm" in name or ".hc_" in name or name.endswith((".W_UK", ".W_UV"))
                if pp == 1 and self.model.tie_word_embeddings and name.endswith((":lm-head", "lm_head.weight")):
                    # The complete embedding is already resident on this stage.
                    continue
                local_size = size if replicated else -(-size // tp)
                if remote_experts and ".experts." in name:
                    continue
                if ".experts" in name:
                    # The busiest owner has ceil(E / EP) experts, including
                    # uneven partitions and empty ranks when EP exceeds E.
                    local_count = len(linear_expert_partition(self.model.num_experts, ep, 0))
                    local_size = -(-(size * local_count) // (self.model.num_experts * tp))
                if ".experts" in name and self.model.attention_layout == "dsv4_sparse_mla":
                    logical = _shard(self.model.moe_intermediate_size, tp, "expert weight columns")
                    local_size = ceil(local_size * (ceil(logical / 128) * 128) / logical)
                weight_bytes += local_size
            page_details = {}
            if self.model.attention_layout == "dsv4_sparse_mla":
                kv = sum(ceil(float(width) * (tokens if window is None else min(tokens, window)))
                    for layer in range(lo, hi) for _, width, window in self.model.dsv4_layer_cache_components(layer))
                if (self.hardware.is_aggregate_gpu_projection and tp == pp == 1
                        and self.model.config_sha256 == DEEPSEEK_V4_FLASH_CONFIG_SHA256):
                    # Single-stage EP replicas each own the entire cache. A
                    # partially filled page cannot back another lifecycle.
                    peak = dsv4_request_cache_peak(self.model, input_tokens, tokens, decode_only=decode_only)
                    page_details = dict(kv_amortized_bytes=kv * batch_size, kv_page_source=peak["kv_page_source"],
                                        kv_peak_context_tokens=peak["kv_peak_context_tokens"],
                                        cache_page_groups=peak["cache_page_groups"])
                    # Reserve each admitted slot for its own peak, even with staggered arrivals.
                    kv = peak["kv_bytes"] * batch_size
            elif self.model.attention_layout == "hybrid_kda_mla":
                kv = sum(kda_bytes if kind == "kda" else mla_bytes for kind in kinds[lo:hi])
            else:
                kv = ceil(tokens * self.model.kv_bytes_per_token_for_layer_range(1, lo, hi))
            scratch = max_rows * self.model.hidden_size * max(4, self.model.num_experts_per_tok) * 8
            stage_buffers = buffers
            if self.device_engram:
                layers = self.model.v41_semantics.engram_layer_ids
                # Every independent EP/CP replica has its own table shards.
                tables = max(sum(size for layer, size in zip(layers, shard, strict=True)
                                 if lo <= layer < hi) for shard in table_shards)
                if tables:
                    stage_buffers += 4 * (self.model.vocab_size + self.model.max_position_embeddings + 4)
            else:
                tables = 0
            stages.append({"stage": stage, "layer_start": lo, "layer_end": hi, "weights_bytes": weight_bytes,
                "kv_bytes": kv, **page_details, "model_buffers_bytes": stage_buffers, "activation_workspace_estimate_bytes": scratch,
                **({"engram_table_bytes": tables} if self.device_engram else {}),
                "reserve_bytes": self.reserve, "total_bytes": weight_bytes + kv + stage_buffers + tables + scratch + self.reserve})
        return {"scope": scope + "_replicated_kv_explicit_reserve", "native_allocator_admission": False,
            "available_bytes_per_gpu": self.hardware.resource_by_role("dram").size_bytes,
            "max_bytes_per_gpu": max(stage["total_bytes"] for stage in stages), "stages": stages,
            "unsharded_host_table_bytes": (sum(rows * (self.model.v41_semantics.engram_head_dim
                + self.model.v41_semantics.engram_head_dim // 32)
                for rows in self.model.v41_semantics.engram_num_embeddings)
                if self.model.model_type == "deepseek_v41" and not self.device_engram else 0),
            "host_capacity_admission": "unbound"}

    def predict(self, parallel, *, input_tokens=128, output_tokens=2):
        start = perf_counter()
        if not isinstance(parallel, ParallelConfig) or not parallel.independent_expert_axis:
            raise TypeError("explicit independent expert_parallel_degree is required")
        for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.rank_nic_ids is not None and len(self.rank_nic_ids) != parallel.worker_count:
            raise ValueError("rank_nic_ids must cover exactly the physical ranks of this topology")
        if self.request is not None and (input_tokens, output_tokens) != (
                self.request.input_tokens, self.request.output_tokens):
            raise ValueError("independent analysis lengths disagree with the declared request")
        if input_tokens + output_tokens - 1 > self.model.max_position_embeddings:
            raise AnalyticalParallelError("request exceeds model context capacity")
        tp, pp, ep, cp, dp = (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
            parallel.expert_parallel_size, parallel.context_parallel_size, parallel.data_parallel_size)
        # All communicating axes of a replica need a connected fabric.
        # Checking each individual collective misses e.g. TP4 x EP2 on NVL4.
        if self.placed_ports:
            plan = self._network_plan(parallel)
        else:
            width = parallel.worker_count // dp
            self.hardware.require_scale_up_group(min(width, self.gpus_per_node))
            if width > self.gpus_per_node and self.rank_nic_ids is None:
                self.hardware.specification_rank_link(intra_node=False)
        if self.model.model_type == "deepseek_v41" and self.model.expert_dtype == "fp4":
            width = _shard(self.model.moe_intermediate_size, tp, "expert intermediate columns")
            if width % 32:
                raise NotImplementedError("expert TP boundary splits a 32-column quantization group")
        if parallel.sequence_parallel_size != 1:
            raise NotImplementedError("independent analytical program does not implement sequence parallelism")
        if pp > self.model.num_hidden_layers:
            raise AnalyticalParallelError("pipeline stages exceed decoder layers")
        recurrent = self.model.attention_layout == "hybrid_kda_mla"
        if recurrent and input_tokens < 64:
            raise AnalyticalParallelError("KDA chunk prefill requires at least 64 tokens")
        capacity = self._capacity(tp, pp, ep, input_tokens + output_tokens - 1, input_tokens)
        result = {"model": self.model_identity, "model_type": self.model.model_type,
            "model_execution_version": self._runtime(1, input_tokens, input_tokens - 1).model_execution_version,
            "model_config_sha256": self.model.config_sha256, "layers": self.model.num_hidden_layers,
            "hardware": self.hardware.hardware_id, "parallel": dict(tp=tp, pp=pp, ep=ep, cp=cp, dp=dp),
            "world_size": parallel.worker_count, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "compute": "source_kernel_roofline_portable_tensor_gather_v1",
            "native_runtime_support": "unbound", "capacity": capacity, "phases": [],
            "assumptions": ["seeded declared routing; max actual EP shard; no average expert load",
                ("representative token IDs are all 1; no checkpoint-valued numerical inference"
                 if self.request is None else "explicit prompt and output token IDs from the declared request"),
                "TP output columns plus gather; experts split intermediate plus reduction",
                "CP prefill has contiguous query shards and equal-sized padded KV gathers; decode and KDA use complete replicas",
                "CP prefill makes each layer wait for its slowest active query shard; a single result row is selected",
                "PP serial single request; dense inputs/computation replicated across EP; local experts followed by TP and EP reductions",
                ("installed directional ports shared by simultaneous peer groups" if self.placed_ports else
                 "identical dedicated links per group; stage barriers wait for the slowest participating peer group"
                 if self.rank_nic_ids is None else
                 "explicit RoCE port loads per group, no sharing across concurrent groups"),
                "PP shares source-state logically; shared-cache/indexer metadata migration is omitted",
                "serial compute and communication; host, launch, communication startup and token feedback omitted",
                "throughput assumes independent, continuously occupied replicas at the reported single-request rate",
                ("installed local and remote networks with explicit placement" if self.placed_ports else
                 "node-local groups use the resolved peer fabric; cross-node groups require declared InfiniBand bandwidth"
                 if self.rank_nic_ids is None else "RoCE follows rank NIC placement and declared per-round signal latency"),
                "source storage estimate with explicit reserve; native allocator admission unbound",
                "fresh Kernel predictions per combination; no production-duration fitting or caching"]}
        reference_scale_up = self.hardware.reference_scale_up
        if (reference_scale_up is not None and reference_scale_up.max_devices is None
                and (self.scale_up is None or self.scale_up.max_devices is None)):
            result["assumptions"].append(
                "published endpoint rate is conditional; installed scale is unbound until "
                "deployment.scale_up.max_devices is supplied")
        if self.placed_ports:
            from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import deployment_plan_manifest
            result["deployment"] = deployment_plan_manifest(plan)
        if self.device_engram:
            result["assumptions"].append("Engram tables and history in HBM, TP-sharded heads and BF16 all-gather")
        elif self.model.model_type == "deepseek_v41":
            result["assumptions"].append("Engram source UVA reads use configured PCIe bandwidth; host tables unsharded, host admission unbound")
        if self.rank_nic_ids is not None:
            result["rank_nic_ids"] = self.rank_nic_ids
        if capacity["max_bytes_per_gpu"] > capacity["available_bytes_per_gpu"]:
            result.update(status="capacity_exceeded", reason="estimated per-GPU residency exceeds HBM",
                predicted_e2e_seconds=None, simulation_wall_seconds=perf_counter() - start)
            return result
        ranges = pipeline_layer_ranges_for_model(self.model, pp)
        stage_for_layer = (0, *(stage for stage, (lo, hi) in enumerate(ranges) for _ in range(lo, hi)), pp - 1)
        total_compute = total_comm = 0.0
        for iteration in range(output_tokens):
            phase = "prefill" if iteration == 0 else "decode"
            if phase == "prefill" and not recurrent:
                width, extra = divmod(input_tokens, cp)
                shards = [(rank * width + min(rank, extra), width + int(rank < extra))
                          for rank in range(min(cp, input_tokens))]
            else:
                shards = [(0, input_tokens)] if phase == "prefill" else [(input_tokens + iteration - 1, 1)]
            lanes = range(len(shards)) if phase == "prefill" and not recurrent else (None,)
            work = [self._phase(phase, q, prefix, input_tokens, parallel, stage_for_layer, lane)
                    for lane, (prefix, q) in zip(lanes, shards)]
            stage_compute, stage_comm = [0.0] * pp, [0.0] * pp
            for slot, stage in enumerate(stage_for_layer):
                # The model serializes layers and collective exchanges. Shard
                # times run concurrently; compute and communication must be
                # taken from the same limiting shard, not two separate maxima.
                comp, comm, _ = (work[-1] if slot == len(stage_for_layer) - 1 else
                    max(work, key=lambda row: row[0][slot] + row[1][slot]))
                stage_compute[stage] += comp[slot]
                stage_comm[stage] += comm[slot]
            rows = max(q for _, q in shards)
            if phase == "prefill" and cp > 1 and not recurrent:
                for stage, (lo, hi) in enumerate(ranges):
                    for layer in range(lo, hi):
                        # KV is replicated over TP by this gather-after-projection
                        # program. Each context lane exchanges its new query rows.
                        kv = self.model.kv_bytes_per_token_for_layer_range(1, layer, layer + 1)
                        stage_comm[stage] += self._communication(parallel, stage, "context", "all_gather", ceil(rows * kv))
            for stage, (_, end) in enumerate(ranges[:-1]):
                # Ordinary vLLM stages send hidden_states and residual. V4
                # sends its multi-stream hidden state as a single tensor.
                tensors = self.model.hc_mult if self.model.attention_layout == "dsv4_sparse_mla" else 2
                if recurrent:
                    tensors = 1 + ceil(end / self.model.kimi_k3_semantics.attention_residual_block_size)
                bytes_per_row = self.model.hidden_size * self.model.dtype_bytes * tensors
                stage_comm[stage] += max(self._communication(parallel, stage, "pipeline", "send_recv",
                    q * bytes_per_row, context_lane=lane) for lane, (_, q) in zip(lanes, shards))
            compute, communication = sum(stage_compute), sum(stage_comm)
            stages = [c + d for c, d in zip(stage_compute, stage_comm)]
            result["phases"].append({"phase": phase, "iteration": iteration, "local_query_tokens": rows,
                "prefix_tokens": shards[-1][0], "context_query_partitions": tuple(shards),
                "kernel_calls_representative": max(row[2] for row in work),
                "compute_seconds": compute, "communication_seconds": communication,
                "pipeline_stage_seconds": stages, "predicted_seconds": compute + communication})
            total_compute += compute
            total_comm += communication
        total, ttft = total_compute + total_comm, result["phases"][0]["predicted_seconds"]
        result.update(status="analytical_supported", predicted_e2e_seconds=total, predicted_ttft_seconds=ttft,
            predicted_tpot_seconds=(total - ttft) / (output_tokens - 1) if output_tokens > 1 else None,
            compute_seconds=total_compute, communication_seconds=total_comm,
            independent_replica_serial_requests_per_second=dp / total,
            simulation_wall_seconds=perf_counter() - start)
        return result

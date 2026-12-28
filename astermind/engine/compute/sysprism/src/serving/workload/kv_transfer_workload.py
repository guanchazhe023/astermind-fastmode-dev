"""Request-scoped PD cache transport, independent of model forward construction."""

from dataclasses import asdict

from astermind.engine.compute.sysprism.src.serving.deployment.deployment_config import worker_role_phase
from astermind.engine.compute.sysprism.src.kernel.kernel_spec import DTYPE_BYTES
from astermind.engine.compute.sysprism.src.serving.deployment.deployment_plan import SourceDeployment, pd_kv_transfer_rank_pairs
from astermind.engine.compute.sysprism.src.serving.kv_cache.kv_cache_config import FLASH_MLA_FP8_BLOCK_TOKENS
from .model_config import ModelConfig
from .step_operator_graph import StepOperatorGraph, OperatorType, OperatorNode


def gqa_kv_interval_bytes_per_token(layers, heads, head_dim, cache_dtype):
    """Payload of one contiguous logical K/V layer/head interval."""
    if any(type(value) is not int or value <= 0 for value in (layers, heads, head_dim)):
        raise ValueError("GQA KV interval dimensions must be positive integers")
    if cache_dtype not in ("bf16", "fp16", "fp32"):
        raise ValueError("GQA KV cache requires a declared floating-point dtype")
    return 2 * layers * heads * head_dim * DTYPE_BYTES[cache_dtype]


def validate_pd_kv_layout(source, destination, attention_layout):
    if source.kv_transfer_layout != destination.kv_transfer_layout:
        raise NotImplementedError("PD KV cache layout conversion is not implemented")
    layout = source.kv_transfer_layout
    if source.hardware_id != destination.hardware_id and layout is None:
        raise ValueError("cross-hardware PD requires explicit cache layouts at both endpoints")
    if attention_layout not in (
            "standard_gqa", "mla", "dsa_mla", "dsv4_sparse_mla"):
        raise ValueError("PD KV cache has an unsupported attention format")
    if attention_layout == "dsv4_sparse_mla":
        if layout not in ("BLHNC", "BLNHC"):
            raise ValueError(
                "DeepSeek-V4 PD requires an explicit native BLHNC/BLNHC "
                "endpoint layout plus its heterogeneous cache-group contract")
    elif layout is not None and (
            (attention_layout == "standard_gqa"
             and layout not in ("BLHNC", "BLNHC"))
            or (attention_layout != "standard_gqa" and layout != "LBHNC")):
        raise ValueError("declared cache layout is incompatible with the model's attention format")
    return layout


def _dsv4_pd_cache_group_projection(model, token_start, token_end):
    """Project missing records in the seven packed V4-Flash target cache groups.

    ``cache_layout`` remains the endpoint's declared native arena layout.
    The transfer packs live logical records without source-page padding while
    retaining the source dtype/page/window contract as metadata.
    """

    groups = model.dsv4_pd_packed_cache_groups(token_end, token_start=token_start)
    return tuple(asdict(group) for group in groups), sum(
        group.payload_bytes for group in groups)


def pd_kv_physical_end(token_start, token_end, *, attention_layout, cache_dtype,
                       page_tokens, draft_layers, source_page_tokens=None):
    """Validate the wire interval and round only the final physical page.

    The legacy whole-prompt transport counts live tokens. Uniform native
    caches exchange complete pages, including the last partially filled one.
    A heterogeneous packed inventory projects its own live state instead.
    """
    if (type(token_start) is not int or type(token_end) is not int
            or not 0 <= token_start < token_end):
        raise ValueError("PD KV transfer requires a valid target token interval")
    packed = attention_layout == "dsv4_sparse_mla"
    flash_mla = attention_layout == "dsa_mla" and cache_dtype == "fp8_ds_mla"
    if (type(draft_layers) is not int or draft_layers not in (0, 1)
            or draft_layers and (not flash_mla or page_tokens is None)):
        raise ValueError("draft KV transport requires whole GLM FP8 pages")
    if flash_mla and (page_tokens not in (None, FLASH_MLA_FP8_BLOCK_TOKENS)
                      or token_start % FLASH_MLA_FP8_BLOCK_TOKENS):
        raise ValueError(f"FlashMLA sparse FP8 requires complete pages of {FLASH_MLA_FP8_BLOCK_TOKENS} tokens")
    if source_page_tokens is not None:
        if (type(source_page_tokens) is not int or source_page_tokens < 1 or page_tokens is None
                or flash_mla and source_page_tokens != FLASH_MLA_FP8_BLOCK_TOKENS):
            raise ValueError("PD reblocking requires valid page sizes at both endpoints")
    if page_tokens is None:
        if token_start and not (packed or flash_mla):
            raise ValueError("incremental PD KV transport requires an explicit page size")
        return token_end
    if packed or type(page_tokens) is not int or page_tokens <= 0:
        raise ValueError("uniform PD KV transport requires a positive native page size")
    if token_start % page_tokens:
        raise ValueError("incremental PD KV transfer must begin after complete pages")
    if source_page_tokens is not None and source_page_tokens != page_tokens:
        # Scatter/gather directly into destination pages. A P page can
        # straddle both a D hit and a missing interval, or end before D's
        # physical padding. Neither the hit nor the padding goes on the wire.
        return token_end
    return -(-token_end // page_tokens) * page_tokens


def pd_page_slices(token_start, token_end, source_tokens, destination_tokens):
    """Yield (source page, offset, destination page, offset, tokens) for live KV."""
    if (any(type(value) is not int for value in (token_start, token_end, source_tokens, destination_tokens))
            or not 0 <= token_start < token_end or min(source_tokens, destination_tokens) < 1):
        raise ValueError("PD page slices require an ordered interval and positive page sizes")
    while token_start < token_end:
        source, left = divmod(token_start, source_tokens)
        destination, right = divmod(token_start, destination_tokens)
        count = min(token_end - token_start, source_tokens - left, destination_tokens - right)
        yield source, left, destination, right, count
        token_start += count


def build_pd_kv_transfer_workload(
    request_id: str,
    context_tokens: int,
    model: ModelConfig,
    deployment: SourceDeployment,
    source_pool_name: str,
    destination_pool_name: str,
    *, source_data_parallel_rank: int | None = None, destination_data_parallel_rank: int | None = None,
    cache_dtype: str | None = None, token_start: int = 0, page_tokens: int | None = None,
    include_draft: bool = False, source_page_tokens: int | None = None,
) -> StepOperatorGraph:
    """Build one request-scoped P-to-D KV transfer after routing."""

    if type(deployment) is not SourceDeployment:
        raise TypeError("PD transfer requires deployment.source")
    if cache_dtype not in (None, "bf16", "fp16", "fp8_ds_mla"):
        raise ValueError("unsupported PD cache dtype")
    if (cache_dtype == "fp8_ds_mla"
            and model.attention_layout not in ("dsa_mla", "dsv4_sparse_mla")):
        raise NotImplementedError(
            "packed FP8 transport currently requires GLM DSA or the exact "
            "DeepSeek-V4 target cache")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("KV transfer request_id must be non-empty")
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int):
        raise TypeError("KV transfer context_tokens must be an integer")
    if context_tokens <= 0:
        raise ValueError("KV transfer context_tokens must be positive")
    if type(include_draft) is not bool:
        raise TypeError("PD KV draft inclusion must be boolean")
    if cache_dtype not in (None, model.compute_dtype, "fp8_ds_mla"):
        raise ValueError("PD cache dtype disagrees with the model's native KV storage")
    physical_end = pd_kv_physical_end(token_start, context_tokens,
        attention_layout=model.attention_layout, cache_dtype=cache_dtype,
        page_tokens=page_tokens, draft_layers=int(include_draft), source_page_tokens=source_page_tokens)
    if deployment.mode not in ("pd_disagg", "pd_af_disagg"):
        raise ValueError("KV transfer workload requires a PD deployment")
    if source_pool_name not in deployment.worker_pools:
        raise ValueError(f"unknown KV source pool {source_pool_name!r}")
    if destination_pool_name not in deployment.worker_pools:
        raise ValueError(
            f"unknown KV destination pool {destination_pool_name!r}")
    source = deployment.worker_pools[source_pool_name]
    destination = deployment.worker_pools[destination_pool_name]
    layout = validate_pd_kv_layout(source, destination, model.attention_layout)
    dsv4_projection = None
    dsv4_payload = None
    if model.attention_layout == "dsv4_sparse_mla":
        if cache_dtype != "fp8_ds_mla":
            raise ValueError(
                "DeepSeek-V4 PD cache transfer requires cache_dtype="
                "'fp8_ds_mla'")
        dsv4_projection, dsv4_payload = _dsv4_pd_cache_group_projection(
            model, token_start, context_tokens)
    if worker_role_phase(source.role) != "prefill":
        raise ValueError("KV transfer source must have a prefill role")
    if worker_role_phase(destination.role) != "decode":
        raise ValueError("KV transfer destination must have a decode role")
    if model.attention_layout in ("mla", "dsa_mla", "dsv4_sparse_mla"):
        # These are complete single-head compressed caches on every TP/PCP
        # rank. Query heads and routed experts never divide their payload.
        for endpoint in (source, destination):
            if model.num_attention_heads % endpoint.parallel_plan.config.tensor_parallel_size:
                raise ValueError("MLA query heads must be divisible by endpoint TP")
    routes = [
        route for route in deployment.routes
        if route.payload == "kv"
        and route.source_pool == source_pool_name
        and route.destination_pool == destination_pool_name
    ]
    if len(routes) != 1:
        raise ValueError(
            "request-scoped KV transfer requires exactly one route from "
            f"{source_pool_name!r} to {destination_pool_name!r}")
    route = routes[0]
    rank_pairs = pd_kv_transfer_rank_pairs(
        source, destination, model.num_key_value_heads, source_data_parallel_rank=source_data_parallel_rank,
        destination_data_parallel_rank=destination_data_parallel_rank, attention_layout=model.attention_layout, kv_transport_scope=route.kv_transport_scope)
    if source.hardware_id != destination.hardware_id and route.link != "infiniband":
        raise ValueError(
            "cross-hardware KV requires a declared InfiniBand route; "
            "device-local fabrics cannot imply physical connectivity")
    source_tensor_parallel_size = (
        source.parallel_plan.config.tensor_parallel_size)
    destination_tensor_parallel_size = (
        destination.parallel_plan.config.tensor_parallel_size)
    base_node_id = (
        f"{request_id}:pd-kv-transfer:"
        f"{source_pool_name}-to-{destination_pool_name}"
    )
    nodes = []
    for edge_index, rank_pair in enumerate(rank_pairs):
        source_rank = rank_pair.source_rank
        destination_rank = rank_pair.destination_rank
        route = deployment.route_for_pair(routes[0], source_rank, destination_rank)
        overlapping_kv_heads = (
            rank_pair.kv_head_end - rank_pair.kv_head_start)
        if model.attention_layout == "standard_gqa":
            bytes_per_token = gqa_kv_interval_bytes_per_token(
                rank_pair.layer_end - rank_pair.layer_start, overlapping_kv_heads,
                model.head_dim, model.compute_dtype)
        elif model.attention_layout == "dsa_mla":
            from astermind.engine.compute.sysprism.src.serving.kv_cache.vllm_allocation import glm_mla_cache_bytes_per_token
            bytes_per_token = glm_mla_cache_bytes_per_token(model,
                cache_dtype=model.compute_dtype if cache_dtype is None else cache_dtype,
                include_draft=include_draft, layer_start=rank_pair.layer_start, layer_end=rank_pair.layer_end)
        elif model.attention_layout == "mla":
            bytes_per_token = model.kv_bytes_per_token_for_layer_range(
                source_tensor_parallel_size, rank_pair.layer_start, rank_pair.layer_end)
        else:
            if (rank_pair.layer_start != 0
                    or rank_pair.layer_end != model.num_hidden_layers
                    or dsv4_projection is None or dsv4_payload is None):
                raise ValueError(
                    "V4 PD transfer requires one complete target cache "
                    "inventory per TP rank")
            bytes_per_token = None
        transfer_bytes = (
            dsv4_payload
            if model.attention_layout == "dsv4_sparse_mla"
            else (physical_end - token_start) * bytes_per_token)
        node_id = (
            base_node_id
            if len(rank_pairs) == 1
            else f"{base_node_id}:kv-edge-{edge_index}"
        )
        # Only the overlap containing the last target layer also carries
        # the appended predictor. Earlier stage pairs transfer target KV.
        draft_layers = int(include_draft and rank_pair.layer_end == model.num_hidden_layers)
        nodes.append(OperatorNode(
            node_id=node_id,
            kind=OperatorType.PD_KV_TRANSFER,
            pool_name=source_pool_name,
            shape={},
            rank=source_rank,
            attributes={
                "bytes": transfer_bytes,
                "token_start": token_start,
                "token_end": context_tokens,
                **({"page_tokens": page_tokens, "draft_layers": draft_layers}
                   if page_tokens is not None else {}),
                **({"source_page_tokens": source_page_tokens}
                   if source_page_tokens is not None and source_page_tokens != page_tokens else {}),
                "bytes_per_token": bytes_per_token,
                "attention_layout": model.attention_layout,
                "head_dim": model.head_dim if model.attention_layout == "standard_gqa" else None,
                "cache_dtype": model.compute_dtype if cache_dtype is None else cache_dtype,
                "cache_layout": layout,
                "bytes_semantics": "payload",
                "direction": "point_to_point",
                "link": route.link,
                "participants": (source_rank, destination_rank),
                "operation": "send_recv",
                "source_rank": source_rank,
                "destination_rank": destination_rank,
                "reduction": None,
                "resource_id": route.physical_resource_id(rank_pair.destination_logical_rank),
                "destination_pool": destination_pool_name,
                "rank_mapping": (
                    "kv_head_overlap"
                    if model.attention_layout == "standard_gqa"
                    else "replicated_dsv4_cache"
                    if model.attention_layout == "dsv4_sparse_mla"
                    else "replicated_mla_cache"),
                "source_logical_rank": rank_pair.source_logical_rank,
                "destination_logical_rank": (
                    rank_pair.destination_logical_rank),
                "source_tensor_parallel_size": source_tensor_parallel_size,
                "destination_tensor_parallel_size": (
                    destination_tensor_parallel_size),
                "kv_head_start": rank_pair.kv_head_start,
                "kv_head_end": rank_pair.kv_head_end,
                "layer_start": rank_pair.layer_start,
                "layer_end": rank_pair.layer_end,
                "num_key_value_heads": model.num_key_value_heads if model.attention_layout == "standard_gqa" else 1,
                **({
                    "cache_groups": dsv4_projection,
                    "cache_wire_semantics": "packed_logical_states_v1",
                    "cache_pack_service": "minor_pack_index_service_omitted",
                } if model.attention_layout == "dsv4_sparse_mla" else {}),
                **({"model_num_key_value_heads": model.num_key_value_heads,
                    "compressed_dim": model.kv_lora_rank + model.qk_rope_head_dim,
                    "index_head_dim": model.index_head_dim,
                    "full_indexer_layers": tuple(layer for layer in range(rank_pair.layer_start, rank_pair.layer_end)
                        if model.indexer_types[layer] == "full") if model.attention_layout == "dsa_mla" else (),
                    "source_context_parallel_size": source.parallel_plan.config.context_parallel_size,
                    "destination_context_parallel_size": destination.parallel_plan.config.context_parallel_size}
                    if model.attention_layout in ("mla", "dsa_mla") else {}),
            },
        ))
    return StepOperatorGraph(tuple(nodes))


_V4_NEXTN_HIDDEN_PAYLOAD_KIND = "dsv4_nextn_hidden_and_shifted_ids_v1"


def build_pd_v4_nextn_hidden_transfer_workload(
    window,
    deployment: SourceDeployment,
    *, receive_binding,
) -> StepOperatorGraph:
    """Build the real P-produced V4 NextN rolling-window packet.

    Each TP lane carries its one/two chronological BF16 ``4H`` source views
    plus the replicated INT32 shifted IDs.  Actual source-writer identities are
    retained as immutable provenance; the parent orchestration binds the
    already-completed P release across graphs.  Packing/index service is
    deliberately omitted; no concatenated tensor or target-cache object is
    fabricated, and P producer compute is not priced again.
    """

    if not isinstance(deployment, SourceDeployment):
        raise TypeError("V4 NextN hidden transfer requires a SourceDeployment")
    if not hasattr(window, "__dict__"):
        raise TypeError("V4 NextN hidden transfer requires a typed window")
    fields = vars(window)
    required_window_fields = {
        "model", "request_id", "source_pool", "destination_pool",
        "source_step_id", "source_ranks", "destination_ranks",
        "token_start", "token_end", "shifted_input_ids", "hidden_ports",
        "seed_ports", "cached_tail_tokens",
    }
    if set(fields) != required_window_fields:
        raise ValueError(
            "V4 NextN hidden window fields must match the transport contract: "
            f"missing={sorted(required_window_fields - set(fields))!r}, "
            f"extra={sorted(set(fields) - required_window_fields)!r}")
    model = fields["model"]
    from .model_config import (validate_named_target_identity,
        DSV4_PD_HIDDEN_RING_ROWS, dsv4_retained_window_start)
    validate_named_target_identity(model)
    if (model.model_type != "deepseek_v4"
            or model.attention_layout != "dsv4_sparse_mla"
            or model.hidden_size != 4096
            or model.hc_mult != 4
            or model.compute_dtype != "bf16"
            or model.window_size != 128
            or model.vocab_size != 129280):
        raise ValueError(
            "V4 NextN hidden transfer requires the exact official Flash "
            "TP8 4H/BF16 rolling-window model")
    request_id = fields["request_id"]
    source_step_id = fields["source_step_id"]
    if (not isinstance(request_id, str) or not request_id
            or not isinstance(source_step_id, str) or not source_step_id):
        raise ValueError("V4 NextN hidden transfer identities must be non-empty")
    token_start, token_end = fields["token_start"], fields["token_end"]
    if (type(token_start) is not int or type(token_end) is not int
            or token_start < 0 or not token_start < token_end
            or token_end - token_start > DSV4_PD_HIDDEN_RING_ROWS):
        raise ValueError("V4 NextN hidden transfer exceeds its bounded chronological ring")
    rows = token_end - token_start
    from .traced_forward import _PDHiddenReceiveBinding
    if (type(receive_binding) is not _PDHiddenReceiveBinding or receive_binding.window is not window
            or receive_binding.phase != "in_flight" or receive_binding.pool_name != fields["destination_pool"]
            or receive_binding.request_id != request_id or receive_binding.model_sha256 != model.config_sha256
            or sum(count for _, count in receive_binding.row_spans) != rows):
        raise ValueError("V4 hidden wire requires its actual independently reserved destination receive backing")
    from .model_config import dsv4_nextn_bootstrap_start
    if token_start != dsv4_nextn_bootstrap_start(token_end, model.window_size, 64, fields["cached_tail_tokens"]):
        raise ValueError("V4 NextN hidden span disagrees with native retained pages")
    shifted_input_ids = fields["shifted_input_ids"]
    if (type(shifted_input_ids) is not tuple
            or len(shifted_input_ids) != rows
            or any(type(token) is not int or not 0 <= token < model.vocab_size
                   for token in shifted_input_ids)):
        raise ValueError(
            "V4 NextN hidden transfer requires one valid shifted INT32 ID per row")
    source_pool_name = fields["source_pool"]
    destination_pool_name = fields["destination_pool"]
    if source_pool_name not in deployment.worker_pools:
        raise ValueError(f"unknown V4 hidden source pool {source_pool_name!r}")
    if destination_pool_name not in deployment.worker_pools:
        raise ValueError(
            f"unknown V4 hidden destination pool {destination_pool_name!r}")
    source = deployment.worker_pools[source_pool_name]
    destination = deployment.worker_pools[destination_pool_name]
    if (deployment.mode not in ("pd_disagg", "pd_af_disagg")
            or worker_role_phase(source.role) != "prefill"
            or worker_role_phase(destination.role) != "decode"):
        raise ValueError("V4 NextN hidden transfer requires a P-to-D deployment")
    if (source.parallel_plan.config.tensor_parallel_size != 8
            or destination.parallel_plan.config.tensor_parallel_size != 8
            or fields["source_ranks"] != source.ranks
            or fields["destination_ranks"] != destination.ranks):
        raise ValueError(
            "V4 NextN hidden transfer requires the actual paired TP8 ranks")
    routes = tuple(
        route for route in deployment.routes
        if route.payload == "kv"
        and route.source_pool == source_pool_name
        and route.destination_pool == destination_pool_name
    )
    if len(routes) != 1:
        raise ValueError("V4 NextN hidden transfer requires exactly one P-to-D KV route")
    route = routes[0]
    rank_pairs = pd_kv_transfer_rank_pairs(
        source, destination, 1, attention_layout="dsv4_sparse_mla",
        kv_transport_scope=route.kv_transport_scope)
    if len(rank_pairs) != 8:
        raise ValueError("V4 NextN hidden transfer requires eight physical TP lanes")
    hidden_ports = fields["hidden_ports"]
    if type(hidden_ports) is not tuple or len(hidden_ports) != len(rank_pairs):
        raise ValueError("V4 NextN hidden transfer requires one source segment set per TP rank")

    from .traced_forward import ForwardTensor
    transfers = []
    width = model.hc_mult * model.hidden_size
    row_bytes = width * DTYPE_BYTES["bf16"]
    transfer_bytes = rows * (row_bytes + DTYPE_BYTES["int32"])
    for rank_index, (rank_pair, segments) in enumerate(
            zip(rank_pairs, hidden_ports, strict=True)):
        if type(segments) is not tuple or len(segments) not in (1, 2):
            raise ValueError("V4 NextN hidden packet requires one or two source segments")
        descriptors = []
        writers = []
        for segment in segments:
            if (type(segment) is not ForwardTensor
                    or segment.trace.rank != rank_pair.source_rank
                    or segment.dtype != "bf16"
                    or len(segment.shape) != 2
                    or segment.shape[1] != width
                    or not segment.is_contiguous):
                raise ValueError(
                    "V4 NextN hidden segments must be contiguous BF16 4H views "
                    "owned by their source TP rank")
            trace = segment.trace
            allocation_id = segment.view.allocation_id
            if (allocation_id not in trace._writers
                    or trace._writers[allocation_id] is None):
                raise ValueError("V4 NextN hidden source view has no actual writer")
            writer = trace._writers[allocation_id]
            if writer not in trace._nodes:
                raise ValueError("V4 NextN hidden source writer is absent from its trace")
            writers.append(writer)
            descriptors.append((
                segment.view.view_id,
                allocation_id,
                segment.view.offset_bytes,
                segment.shape,
                segment.view.strides_bytes,
                writer,
            ))
        if sum(descriptor[3][0] for descriptor in descriptors) != rows:
            raise ValueError("V4 NextN hidden source segments do not cover the window")
        expected_first_rows = min(rows, DSV4_PD_HIDDEN_RING_ROWS - token_start % DSV4_PD_HIDDEN_RING_ROWS)
        if (descriptors[0][3][0] != expected_first_rows
                or descriptors[0][2] != (token_start % DSV4_PD_HIDDEN_RING_ROWS) * row_bytes):
            raise ValueError("V4 NextN hidden first segment disagrees with ring chronology")
        if len(descriptors) == 2:
            if (expected_first_rows == rows
                    or descriptors[1][3][0] != rows - expected_first_rows
                    or descriptors[1][2] != 0
                    or descriptors[1][1] != descriptors[0][1]
                    or descriptors[1][5] != descriptors[0][5]):
                raise ValueError("V4 NextN hidden wrap segment disagrees with ring chronology")
        elif expected_first_rows != rows:
            raise ValueError("V4 NextN hidden wrapped window requires two real source views")
        writer_dependencies = tuple(dict.fromkeys(writers))
        source_rank = rank_pair.source_rank
        destination_rank = rank_pair.destination_rank
        route = deployment.route_for_pair(routes[0], source_rank, destination_rank)
        _,receive_hidden_view,receive_ids_view = receive_binding.backing_views[rank_index]
        node_id = (
            f"{request_id}:pd-v4-nextn-hidden:"
            f"{source_pool_name}-to-{destination_pool_name}:rank-{rank_index}"
        )
        attributes = {
            "payload_kind": _V4_NEXTN_HIDDEN_PAYLOAD_KIND,
            "bytes": transfer_bytes,
            "bytes_semantics": "payload",
            "direction": "point_to_point",
            "link": route.link,
            "participants": (source_rank, destination_rank),
            "operation": "send_recv",
            "source_rank": source_rank,
            "destination_rank": destination_rank,
            "reduction": None,
            "resource_id": route.physical_resource_id(
                rank_pair.destination_logical_rank),
            "destination_pool": destination_pool_name,
            "rank_mapping": "replicated_dsv4_nextn_hidden",
            "source_logical_rank": rank_pair.source_logical_rank,
            "destination_logical_rank": rank_pair.destination_logical_rank,
            "source_tensor_parallel_size": 8,
            "destination_tensor_parallel_size": 8,
            "request_id": request_id,
            "source_step_id": source_step_id,
            "model_config_sha256": model.config_sha256,
            "token_start": token_start,
            "token_end": token_end,
            "cached_tail_tokens": fields["cached_tail_tokens"],
            "rows": rows,
            "receive_lease_id": receive_binding.lease_id,
            "receive_capacity_rows": receive_binding.capacity_rows,
            "receive_row_spans": receive_binding.row_spans,
            "receive_hidden_backing": receive_hidden_view,
            "receive_ids_backing": receive_ids_view,
            "hidden_width": width,
            "hidden_dtype": "bf16",
            "shifted_input_ids": shifted_input_ids,
            "shifted_input_ids_dtype": "int32",
            "hidden_source_segments": tuple(descriptors),
            "symbolic_tensor_inputs": tuple(
                descriptor[0] for descriptor in descriptors),
            "source_writer_dependencies": writer_dependencies,
            "source_release_semantics": (
                "external_p_completion_after_source_writers_v1"),
            "wire_semantics": "bf16_4h_rows_plus_int32_shifted_ids_v1",
            "pack_service": "minor_pack_index_service_omitted",
        }
        transfers.append(OperatorNode(
            node_id=node_id,
            kind=OperatorType.PD_KV_TRANSFER,
            pool_name=source_pool_name,
            shape={},
            rank=source_rank,
            attributes=attributes,
        ))
    return StepOperatorGraph(tuple(transfers))

"""Pipeline-parallel plan rules matching pinned vLLM placement."""

from dataclasses import replace


def pipeline_lane(elements, tp, lane):
    """Return flat offset, count and receiver all-gather for a full PP tensor.

    vLLM's tensor-dictionary protocol tests numel before reshape(TP, -1).
    An indivisible tensor travels whole on every lane. Empty ports carry no
    data. For an unbound source axis divmod must be exact for every extent.
    """
    if type(tp) is not int or tp < 1 or type(lane) is not int or not 0 <= lane < tp:
        raise ValueError("pipeline slice requires a valid tensor-parallel lane")
    if tp == 1 or elements == 0:
        return 0, elements, False
    length, remainder = divmod(elements, tp)
    if remainder:
        return 0, elements, False
    return (lane * length if lane else 0), length, True


def v41_shared_pipeline_role(name):
    """Decode versioned shared values of the V4.1 logical forward."""
    if not isinstance(name, str):
        return None
    parts = name.split(".", 2)
    if (len(parts) != 3 or parts[0] != "layers" or not parts[1].isascii()
            or not parts[1].isdecimal() or str(int(parts[1])) != parts[1]
            or parts[2] not in ("compressed.1", "index_cache.1", "indices", "candidate_blocks")):
        return None
    return int(parts[1]), parts[2]


def v41_cache_updates(slots, old_lens, new_lens, ratio):
    """Contiguous runs of newly completed records in the logical KV arena.

    Each request closes floor(new / ratio) - floor(old / ratio) groups.
    Compress its base separately so odd requests cannot close a peer's group.
    Never turn a gap between requests into a cache read or a transmitted row.
    """
    from astermind.engine.compute.sysprism.src.kernel.memory_access import merge_intervals

    if type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("V4.1 shared cache requires a declared C1 or C2 ratio")
    cursor = 0
    intervals = []
    for old, new in zip(old_lens, new_lens, strict=True):
        count = new - old
        if count <= 0 or old < 0 or cursor + count > len(slots):
            raise ValueError("V4.1 shared cache needs each request's current write slots")
        base = slots[cursor] - old
        if base < 0 or slots[cursor:cursor + count] != tuple(range(base + old, base + new)):
            raise NotImplementedError("V4.1 shared cache requires contiguous logical request slots")
        cursor += count
        first, end = base // ratio + old // ratio, base // ratio + new // ratio
        if end > first:
            intervals.append((first, end))
    merged = merge_intervals(intervals)
    if cursor != len(slots) or sum(b - a for a, b in merged) != sum(b - a for a, b in intervals):
        raise ValueError("V4.1 shared cache requires disjoint complete source records")
    return merged


def pipeline_layer_ranges(
        num_layers, pipeline_parallel_size, layer_partition=None):
    """Return vLLM's default contiguous decoder-layer partitions."""

    for name, value in (
            ("num_layers", num_layers),
            ("pipeline_parallel_size", pipeline_parallel_size)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if pipeline_parallel_size > num_layers:
        raise ValueError(
            "pipeline_parallel_size cannot exceed num_layers")
    if layer_partition is None:
        layers_per_partition = num_layers // pipeline_parallel_size
        partitions = [layers_per_partition] * pipeline_parallel_size
        remaining_layers = num_layers % pipeline_parallel_size
        for offset in range(2, remaining_layers + 2):
            partitions[-offset] += 1
    else:
        if (not isinstance(layer_partition, (tuple, list))
                or len(layer_partition) != pipeline_parallel_size
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or value < 1 for value in layer_partition)
                or sum(layer_partition) != num_layers):
            raise ValueError(
                "pipeline layer partition must contain one positive layer "
                "count per stage and conserve num_layers")
        partitions = list(layer_partition)
    ranges = []
    layer_start = 0
    for layer_count in partitions:
        layer_end = layer_start + layer_count
        ranges.append((layer_start, layer_end))
        layer_start = layer_end
    if layer_start != num_layers:
        raise RuntimeError("pipeline layer placement does not conserve layers")
    return tuple(ranges)


def pipeline_layer_ranges_for_model(model, pipeline_parallel_size):
    """Return the source-backed PP partition for a model/runtime pair."""

    if model.indexer_types and pipeline_parallel_size > 1:
        default = pipeline_layer_ranges(model.num_hidden_layers, pipeline_parallel_size)
        if all(model.indexer_types[first] == "full" for first, _ in default):
            return default
        # The two-tensor PP protocol cannot transport an earlier stage's
        # top-k. Declare a balanced partition at actual full-indexer layers;
        # the native bridge must receive this explicit partition as well.
        full = tuple(index for index, kind in enumerate(model.indexer_types) if kind == "full")
        if not full or full[0] != 0 or len(full) < pipeline_parallel_size:
            raise NotImplementedError("ordinary PP needs one local full indexer per nonempty stage")
        cuts = [0]
        for stage in range(1, pipeline_parallel_size):
            remaining = pipeline_parallel_size - stage - 1
            candidates = full[1:len(full) - remaining]
            cut = min((index for index in candidates if index > cuts[-1]),
                key=lambda index: (abs(index * pipeline_parallel_size - model.num_hidden_layers * stage), index))
            cuts.append(cut)
        cuts.append(model.num_hidden_layers)
        layer_partition = tuple(end - first for first, end in zip(cuts, cuts[1:]))
    else:
        layer_partition = None
    return pipeline_layer_ranges(
        model.num_hidden_layers,
        pipeline_parallel_size,
        layer_partition,
    )


def pipeline_layer_ranges_for_plan(plan, *, num_layers):
    """Recover the deployment's actual nonempty contiguous stage ownership.

    Defaults belong to plan construction. A source replica must preserve
    that chosen partition when projecting a distributed plan to local ranks.
    """
    from .parallel_plan import ParallelPlan
    if not isinstance(plan, ParallelPlan):
        raise TypeError("pipeline source ownership requires ParallelPlan")
    if type(num_layers) is not int or num_layers < 1 or plan.num_layers != num_layers:
        raise ValueError("pipeline plan layer count must match the complete source model")
    mapping = plan.layer_to_pipeline_stage
    size = plan.config.pipeline_parallel_size
    if (not isinstance(mapping, tuple) or len(mapping) != plan.num_layers
            or any(type(stage) is not int or not 0 <= stage < size for stage in mapping)
            or set(mapping) != set(range(size)) or mapping != tuple(sorted(mapping))):
        raise ValueError("pipeline plan must assign all layers to nonempty contiguous stages")
    return pipeline_layer_ranges(plan.num_layers, size, tuple(mapping.count(stage) for stage in range(size)))


def apply(plan, config, layer_partition=None):
    ranges = pipeline_layer_ranges(
        plan.num_layers, config.pipeline_parallel_size, layer_partition)
    if config.pipeline_parallel_size == 1:
        return plan
    stages = tuple(
        stage
        for stage, (layer_start, layer_end) in enumerate(ranges)
        for unused_layer in range(layer_start, layer_end)
    )
    return replace(
        plan,
        layer_to_pipeline_stage=stages,
        enabled_strategies=plan.enabled_strategies + ("pipeline_parallel",),
        communication_rules=plan.communication_rules + ("pipeline_activation_send",),
    )

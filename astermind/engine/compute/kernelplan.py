"""Build phase topologies and optional table programs outside live scheduler state."""
from dataclasses import replace
from itertools import chain
from time import perf_counter
import logging

from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest
from .runtime import VLLMSchedulerConfig, create_midlayer_runtime, prepare_scheduled_step


def _warm_shapes(config, graphs, q, budget):
    """Yield representative *inputs*. Their execution times are never stored."""
    hints = config.graph_prompt_hints if graphs is not None else ()
    if hints and config.enable_chunked_prefill:
        width = min(budget, config.long_prefill_token_threshold or budget)
        if not any(0 < x <= width for x in hints):
            return  # _chunk_grid supplies the actual inputs
        hints = tuple(x for x in hints if 1 <= x <= width)
    else:
        hints = tuple(x for x in hints if 1 <= x <= budget)
    first = hints[0] if hints else q
    second = hints[1] if len(hints) > 1 else first

    def decode(name, k):
        return ScheduledRequest(name, "decode", 0, 1, computed_tokens=k, raw_model_output_tokens=1)

    def prompt(size):
        return ScheduledRequest("p", "prefill", size, 0, raw_model_output_tokens=1)

    yield "prefill", (prompt(first),)
    yield "decode", (decode("a", first),)
    # The simulator duplicates a sole length hint when multiple requests
    # have that length. A single input cannot produce a Mixed Batch.
    if config.max_requests > 1 and len(hints) != 1 and second < budget:
        yield "mixed", (decode("a", first), prompt(second))
    if not hints:
        return
    sizes = (1, 2) if len(hints) > 1 and config.max_requests > 1 else (1,)
    for size in sizes:
        rows = (decode("a", first),) if size == 1 else (
            decode("a", min(first + 1, config.max_model_len - 1)), decode("b", second))
        if size > 1:
            yield "decode", rows
        # A completion of a compressed state may append writes. Cover the
        # shortest recurring interval without enumerating every KV length.
        if graphs.ratios:
            ratio = graphs.ratios[0][0]
            k = first + (-first - 1) % ratio
            if k < config.max_model_len:
                yield "decode", (decode("a", k), *rows[1:])


def _chunk_grid(config, budget):
    """Prime the first, one continuation and the final full-width chunk.

    Only known input lengths are examined. Additional sizes created by
    continuous batching must be described in the explicit graph grid.
    """
    if not config.enable_chunked_prefill:
        return
    width = min(budget, config.long_prefill_token_threshold or budget)
    if width <= 0:
        return
    for prompt in dict.fromkeys(config.graph_prompt_hints):
        if width < prompt <= config.max_model_len:
            last = ((prompt - 1) // width) * width
            for offset in sorted({0, width, last}):
                yield [(min(width, prompt - offset), offset, 0, prompt)]
            if prompt < config.max_model_len:
                yield [(0, prompt, 0)]


def _inputs(config, graphs, q, budget, grid):
    from .kernel_samples import sample_requests
    for phase, rows in _warm_shapes(config, graphs, q, budget):
        yield phase, rows, tuple(r.input_tokens + r.computed_tokens for r in rows), False
    if graphs is None:
        return
    for values in chain(_chunk_grid(config, budget), grid):
        rows, lengths = sample_requests(values)
        phase = "mixed" if len({r.phase for r in rows}) > 1 else rows[0].phase
        yield phase, rows, lengths, True


def length_step(step_id, rows, layout):
    """The same scheduler-free input for graph generation and coverage checks."""
    schedule = ScheduleStep(step_id, "main", rows, attention_kv_layout=layout)
    return BackendStep(schedule, generated_tokens={r.request_id: r.raw_model_output_tokens for r in rows},
                       embedding_token_ids=(VLLMSchedulerConfig.dummy_token_id,) * schedule.token_count,
                       embedding_token_source="vllm_length_only_simulation")


def prebuild(config, execution, graphs=None, *, grid=()):
    _prebuild(config, execution, graphs, grid=grid)
    if graphs is not None and getattr(config, "kernel_table_policy", None) == "family":
        start = perf_counter()
        if graphs.families is None:
            from .table_families import FamilyIndex
            graphs.families = FamilyIndex(graphs.startup_programs())
        stats = execution.kernelplan_templates.stats
        stats["family_ranges"] = graphs.families.ranges
        for kind, records in graphs.families.exact.items():
            stats[kind + "_shapes"] = len(records)
        stats["prebuild_us"] += round((perf_counter() - start) * 1e6)


def _prebuild(config, execution, graphs=None, *, grid=()):
    """Prepare each compatible physical graph once, including tables without archives."""
    shared = getattr(getattr(execution, "kernel_lut", None), "preloaded", None)
    if (shared is None or graphs is None or grid or graphs.startup or graphs.recent
            or config.isolated_isl_table_file):
        return _build(config, execution, graphs, grid=grid)

    # Table contents and deployment have already been checked at load time.
    # A change of physical rank grouping, execution policy or input hints
    # still needs a separate program. Satellite names are Cell-local.
    from .table_archive import _contract
    grouping = tuple(_contract(config, graphs.owners, graphs.layout)["owners"])
    key = (config, grouping, graphs.layout, graphs.private)
    try:
        prior = shared.get(key)
    except TypeError:  # A custom configuration can contain mutable metadata.
        return _build(config, execution, graphs)

    bank = execution.kernelplan_templates
    if prior is None:
        _build(config, execution, graphs)
        programs = tuple(graphs.startup_programs())
        if programs and all(g.local_plan is None for _, g in programs):
            topologies = tuple((name, slot.topology) for name, slot in bank.slots.items()
                               if slot.topology is not None)
            if (graphs.private and any(g.path_program is not None
                                      for variants in graphs.unit_decode.values() for g in variants)):
                from .table_paths import compute_columns
                t0 = perf_counter()
                graphs.local_prices = compute_columns(graphs.unit_graph, config.max_model_len)
                bank.stats["prebuild_us"] += round((perf_counter() - t0) * 1e6)
            if getattr(config, "kernel_table_policy", None) == "family":
                from .table_families import FamilyIndex
                t0 = perf_counter()
                graphs.families = FamilyIndex(programs)
                bank.stats["prebuild_us"] += round((perf_counter() - t0) * 1e6)
            shared[key] = (programs, topologies, bank.stats.get("graphs_restored", 0),
                           graphs.local_prices, getattr(graphs, "families", None))
        return

    start = perf_counter()
    programs, topologies, restored, prices, graphs.families = prior
    for name, topology in topologies:
        bank.slots[name].topology = topology
    for shape, graph in programs:
        graphs.add_startup(shape, graph)
    graphs.local_prices = prices
    execution.kernel_lut.archive = None
    bank.stats.update(prebuilt=len(topologies), graphs_prebuilt=len(programs),
                      graphs_restored=restored, shared_graph_loads=len(programs))
    bank.stats["prebuild_us"] = round((perf_counter() - start) * 1e6)


def _build(config, execution, graphs, *, grid=()):
    bank = execution.kernelplan_templates
    # A scratch Detail execution isolates workspace histories and expert inputs.
    # Strict tables can also retain physical operand slots and resource edges.
    start = perf_counter()
    scratch = None
    if graphs is not None and getattr(execution.kernel_lut, "archive", None):
        from .table_archive import restore
        warmed = restore(config, graphs, execution.kernel_lut.archive)
        execution.kernel_lut.archive = None
        if warmed and not grid:
            bank.stats["archive_warmups_reused"] += 1
            bank.stats["prebuild_us"] = round((perf_counter() - start) * 1e6)
            return
    budget = min(config.max_batched_tokens or config.max_model_len, config.max_model_len)
    q = min(128, budget - 1)
    if q < 2:
        return
    shapes = _inputs(config, graphs, q, budget, grid)
    for i, (name, rows, lengths, check_history) in enumerate(shapes):
        step = length_step(f"main:prebuild-{i}" if graphs is not None else "main:0", rows,
                           graphs.layout if graphs is not None else None)
        if graphs is not None and graphs.has_startup(step, lengths, check_history=check_history):
            continue
        if scratch is None:
            clean = replace(config, kernel_table_file=None, isolated_isl_table_file=None,
                            isolated_isl_contract=None)
            _, scratch, _ = create_midlayer_runtime(clean, with_scheduler=False)
        if graphs is not None:
            # Each startup shape must report its own high-water mark even
            # when the previous synthetic shape needed a larger workspace.
            scratch._source_workspace_capacity_by_pool.clear()
        try:
            plan = prepare_scheduled_step(scratch, step, lengths, table_source=graphs is not None)
        except (ValueError, NotImplementedError) as exc:
            logging.getLogger(__name__).warning("KernelPlan %s deferred to first batch: %s", name, exc)
            bank.stats[name + "_deferred"] += 1
            continue
        if graphs is not None:
            graphs.remember(step, lengths, plan, scratch=scratch, check_history=check_history)
        topology = scratch.kernelplan_templates.slots[name].topology
        if topology is not None and bank.slots[name].topology is None:
            bank.slots[name].topology = topology
            bank.stats[name + "_builds"] += 1
            bank.stats["prebuilt"] += 1
    bank.stats["prebuild_us"] = round((perf_counter() - start) * 1e6)

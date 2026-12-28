"""Optional portable graph section of a strict kernel table.

Only static metadata is serialized. A Cell always has its own live route
state, expert draw, history, operating clock and kernel price objects.
"""
from dataclasses import astuple, replace
import gzip
import json

from src.kernel.kernel_spec import KernelKind, PhysicalTransferConfig
from src.serving.kernel_lowering.plan_templates import Topology
from .kernel_table import _tuples, write_table
from .table_routing import RoutingProgram

# Bump whenever the emitted physical ABI or schedule guards change.
_SCHEMA = "astermind.table-graphs.v1"


def _contract(config, owners, layout):
    # The enclosing table already checks model, hardware, TP/PP/DP, EP,
    # memory policy and scheduling limits. A renaming of satellites is safe.
    ranks, aliases = [], {}
    for i in range(len(owners)):
        owner = owners["main", i]
        ranks.append(aliases.setdefault(owner, len(aliases)))
    return dict(schema=_SCHEMA, layout=layout, owners=ranks, requests=config.max_requests,
                blocks=config.num_kv_blocks, chunked=config.enable_chunked_prefill,
                prefix=config.enable_prefix_caching, threshold=config.long_prefill_token_threshold,
                seed=config.expert_routing_seed, score=config.fast_glm_dsa_score)


def _encode(key, graph, surfaces):
    operands = [(surfaces[id(c)], x, y, a, n) for c, x, y, a, n in graph.operands]
    # Repeated layers carry identical rank, transfer and operand metadata.
    kinds, calls = {}, []
    for suffix, pool, rank, kind, hw, transfer, slot in graph.kernels:
        spec = (pool, rank, kind.value, hw, transfer, slot)
        calls.append((suffix, kinds.setdefault(spec, len(kinds))))
    specs = [(pool, rank, kind, hw, astuple(t) if t is not None else None, slot)
             for pool, rank, kind, hw, t, slot in kinds]
    return dict(shape=key, operands=operands, specs=specs, calls=calls,
                edges=graph.edges, routing=astuple(graph.routing) if graph.routing else None,
                workspace=graph.workspace, limits=graph.input_limits)


def load_document(payload):
    """Canonicalize only immutable, static layout rows while decoding JSON.

    The cross-product of prompt shapes and physical ranks is large. Avoid
    holding a private copy of thousands of identical suffixes and edges per
    shape. Do not merge numerical lookalikes such as true, 1 and 1.0.
    """
    from .table_layouts import expand_layouts
    names, layouts = {}, {}

    def intern(doc):
        if ("calls" in doc and "edges" in doc
                and (len(doc) == 2 or ("specs" in doc and "operands" in doc))):
            refs = tuple(map(tuple, doc["calls"]))
            edges = tuple((i, tuple(ps), pos, n) for i, ps, pos, n in doc["edges"])
            if all(type(name) is str and type(i) is int for name, i in refs):
                doc["calls"] = names.setdefault(refs, refs)
            if all(type(i) is int and type(pos) is int and type(n) is int
                   and all(type(p) is int for p in ps) for i, ps, pos, n in edges):
                doc["edges"] = layouts.setdefault(edges, edges)
        return doc

    return expand_layouts(json.loads(gzip.decompress(payload), object_hook=intern))


def _validated_layout(doc, spec_count, structures):
    """Check one immutable layout once, including its spec index bounds.

    All per-shape specs and operands are decoded and validated separately.
    A shorter spec list, mutable input or new edge list requires a new check.
    """
    refs, edges = doc["calls"], doc["edges"]
    shared = structures is not None and isinstance(refs, tuple) and isinstance(edges, tuple)
    if shared:
        layouts = structures.setdefault("layouts", {})
        key = id(refs), id(edges), spec_count
        if key in layouts:
            return layouts[key]
    if any(type(i) is not int or not 0 <= i < spec_count or not isinstance(suffix, str)
           for suffix, i in refs):
        raise ValueError("invalid archived kernel reference")
    if len({name for name, _ in refs}) != len(refs):
        raise ValueError("duplicate archived kernel suffix")
    if not isinstance(edges, tuple):
        edges = tuple((i, tuple(parents), position, count) for i, parents, position, count in edges)
    if len(refs) != len(edges) or not refs:
        raise ValueError("incomplete archived kernel graph")
    seen = set()
    for i, parents, _, _ in edges:
        if (type(i) is not int or i in seen or not 0 <= i < len(refs)
                or any(type(p) is not int for p in parents)
                or len(set(parents)) != len(parents) or not seen.issuperset(parents)):
            raise ValueError("invalid archived graph dependency")
        seen.add(i)
    if shared:
        layouts[key] = refs, edges
    return refs, edges


def _decode(doc, curves, private, structures=None):
    from .table_graph import TableGraph
    from .table_schedule import IndexedDAG, PrivateDAG

    operands = tuple((curves[_tuples(group)], x, y, _tuples(a), n)
                     for group, x, y, a, n in doc["operands"])
    specs = [(pool, rank, KernelKind(kind), hw,
              PhysicalTransferConfig(*_tuples(t)) if t is not None else None, slot)
             for pool, rank, kind, hw, t, slot in doc["specs"]]
    refs, edges = _validated_layout(doc, len(specs), structures)
    if structures is not None:
        # Exact local call equality includes the operand slot, rank, pool
        # and hardware. Transfer descriptors (including bytes) stay per shape.
        local = structures.setdefault("local", {})
        def call(name, spec):
            record = (name, *spec)
            return local.setdefault(record, record) if spec[4] is None else record
        calls = tuple(call(suffix, specs[i]) for suffix, i in refs)
    else:
        calls = tuple((suffix, *specs[i]) for suffix, i in refs)
    if any((slot is not None and (type(slot) is not int or not 0 <= slot < len(operands)))
           or (slot is None and t is None) for _, _, _, _, t, slot in specs):
        raise ValueError("invalid archived kernel operand")
    routing = RoutingProgram(*_tuples(doc["routing"])) if doc["routing"] is not None else None
    if private:
        dag = PrivateDAG.compile(calls, edges, len(operands), structures=structures)
        indexed = None
    else:
        dag = None
        if structures is None:
            indexed = IndexedDAG.compile(calls, edges)
        else:
            key = edges, tuple((k[0], k[-1]) for k in calls)
            indexed = structures.get(key)
            if indexed is None:
                indexed = structures[key] = IndexedDAG.compile(calls, edges)
    return TableGraph(operands, calls, edges, routing, None, tuple(doc["workspace"]),
                      dag, _tuples(doc["limits"]), indexed)


def restore(config, graphs, archive):
    if archive.get("contract") != _contract(config, graphs.owners, graphs.layout):
        graphs.stats["archive_mismatches"] += 1
        return
    bank = graphs.execution.kernelplan_templates
    complete = bool(archive["programs"])
    for name, (parents, levels, order) in archive["topologies"].items():
        bank.slots[name].topology = Topology(tuple(map(tuple, parents)), tuple(levels), tuple(order))
        graphs.stats["prebuilt"] += 1
        graphs.stats[name + "_restored"] += 1
    structures = {}
    for doc in archive["programs"]:
        key = _tuples(doc["shape"])
        graph = _decode(doc, graphs.execution.kernel_lut.curves, graphs.private, structures)
        if graph.fixed is None:
            complete = False
            graphs.stats["graphs_unpriced"] += 1
            continue
        graphs.add_startup(key, graph)
        graphs.stats["graphs_restored"] += 1
        graphs.stats["graphs_prebuilt"] += 1
    # A previous archive may lack this optional warm-up record. In that
    # case retain live preparation of any missing default inputs.
    return complete and archive.get("warm_prompts") == list(config.graph_prompt_hints)


def _open_table(config, owners, source, prompts, grid, layout):
    from .build_kernel_table import validate_rows
    from .runtime import create_midlayer_runtime
    from .table_graph import TableGraphs

    if (config.deployment != "colocated" or config.scheduler_adapter != "vllm_0_30"
            or config.host_launch_profile_file or config.sequence_parallel_size != 1
            or config.compute_mode != "midlayer" or config.isolated_isl_table_file):
        raise ValueError("graph archives need colocated device-only vLLM 0.30")
    ranks = config.tensor_parallel_size * config.data_parallel_size * config.pipeline_parallel_size
    if len(owners) != ranks or len(set(owners)) < 2:
        raise ValueError("graph archives need a multi-satellite rank placement")
    if any(type(q) is not int or q <= 0 or q > config.max_model_len for q in prompts):
        raise ValueError("graph prompts must be positive context lengths")
    for rows in grid:
        validate_rows(rows, config)
    policy = "family" if config.kernel_table_policy == "family" else "strict"
    cfg = replace(config, kernelplan_templates=True, kernel_table_file=str(source),
                  kernel_table_policy=policy, graph_prompt_hints=tuple(prompts))
    _, execution, _ = create_midlayer_runtime(cfg, with_scheduler=False)
    ranks = {("main", i): owner for i, owner in enumerate(owners)}
    layout = layout or ("paged_varlen" if execution.model.attention_layout == "standard_gqa" else "mla")
    return cfg, TableGraphs(execution, ranks, layout)


def verify(config, owners, source, grid, *, first_step=0, layout=None):
    """Exercise only stored programs on the supplied sequence of batch inputs.

    The disposable runtime has no scheduler or live network. Bind all prices
    and the actual step-specific expert groups, without filling any holes.
    """
    from .kernel_samples import sample_requests
    from .kernelplan import length_step

    if not grid or type(first_step) is not int or first_step < 0:
        raise ValueError("verification requires graph_grid and a nonnegative graph_first_step")
    cfg, graphs = _open_table(config, owners, source, (), grid, layout)
    archive = graphs.execution.kernel_lut.archive
    if not archive:
        raise ValueError("table contains no graph archive")
    restore(cfg, graphs, archive)
    if graphs.stats["archive_mismatches"]:
        raise ValueError("graph archive deployment or placement does not match")
    if cfg.kernel_table_policy == "family":
        from .table_families import FamilyIndex
        graphs.families = FamilyIndex(graphs.startup_programs())
    prefix = "main:dp-step-" if cfg.data_parallel_size > 1 else "main:vllm:"
    reasons = ("graph_ineligible", "graph_bind_misses", "graph_shape_misses")
    misses = []
    for i, values in enumerate(grid):
        rows, lengths = sample_requests(values)
        step = length_step(f"{prefix}{first_step+i}", rows, graphs.layout)
        before = tuple(graphs.stats[key] for key in reasons)
        if graphs.lookup(step, lengths) is None:
            reason = next(key for key, count in zip(reasons, before) if graphs.stats[key] > count)
            misses.append(dict(index=i, step_id=step.schedule.step_id, reason=reason, rows=values))
    result = dict(programs=graphs.stats["graphs_restored"], schedules=len(grid),
                  hits=graphs.stats["startup_graph_hits"], misses=misses)
    if graphs.families is not None:
        result.update(parameter_hits=graphs.stats["family_parameter_hits"],
                      ranges=graphs.families.ranges,
                      family_hits={k: graphs.stats[k + "_family_hits"] for k in graphs.families.exact})
    return result


def attach(config, owners, source, target, prompts, *, grid=(), layout=None):
    """Compile a new artifact from input descriptors, without running replay."""
    from .kernelplan import prebuild

    cfg, graphs = _open_table(config, owners, source, prompts, grid, layout)
    execution = graphs.execution
    execution.kernel_lut.archive = None
    prebuild(cfg, execution, graphs, grid=grid)
    curves = {id(c): key for key, c in execution.kernel_lut.curves.items()}
    programs = [_encode(k, g, curves) for k, g in graphs.startup_programs() if g.local_plan is None]
    if not programs:
        raise ValueError("no eligible cross-satellite graph for this table and input grid")
    slots = execution.kernelplan_templates.slots
    # Preserve any logical template built for a default probe even if it
    # has no priced physical graph. A later fallback may need that topology.
    topologies = {name: astuple(slot.topology) for name, slot in slots.items()
                  if slot.topology is not None}
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        table = json.load(stream)
    table["graph_archive"] = dict(contract=_contract(cfg, graphs.owners, graphs.layout),
                                  topologies=topologies, programs=programs)
    if len(programs) == graphs.stats["graphs_prebuilt"]:
        # Repeating identical, unpriceable probes in every Cell is expensive.
        # A Cell with other prompt hints still checks its own startup shapes.
        table["graph_archive"]["warm_prompts"] = list(cfg.graph_prompt_hints)
    write_table(target, table)
    from collections import Counter
    from .table_families import family
    return dict(programs=len(programs), phases=sorted({p["shape"][0] for p in programs}),
                families=dict(Counter(family(p["shape"]) for p in programs)),
                slots=sum(len(p["calls"]) for p in programs), counts=dict(graphs.stats))

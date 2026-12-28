"""Additional Detail observations for the boundary of expert routing grids.

Offline only. Different seeds can give the same physical operator a pair
(active experts, local rows) beyond the convex hull of past observations.
Generate legal histograms on both sides of the normal distribution, reselect
the launch and run the actual physical predictor. Never train on batch times.
"""
from dataclasses import replace
from pathlib import Path

from src.kernel.kernel_spec import KernelKind
from src.kernel.launch_config.select_launch_config import select_launch_config
from src.serving.kernel_lowering.kernel_plan import KernelPlan
from src.serving.kernel_lowering.kernel_predict import predict_kernel_plan

from .kernel_samples import create_collector, deployment_key, describe, sample_plan
from .kernel_table import OfflineKernelTable, compile_table, coordinate, write_table


def _spread(count, width):
    if not width:
        if count:
            raise ValueError("work assigned without an expert")
        return ()
    q, r = divmod(count, width)
    return (q+1,) * r + (q,) * (width-r)


def histograms(tokens, topk, experts, owned):
    """Extremes for a local rank, respecting top-k without replacement.

    Each expert has capacity 'tokens'. Any global vector summing to
    tokens*topk with this bound admits a realization: assign its columns
    to consecutive tokens in a round robin. Include the local empty rank.
    """
    owned = tuple(owned)
    if (not 1 <= topk <= experts or tokens < 1 or not owned
            or len(set(owned)) != len(owned) or min(owned) < 0 or max(owned) >= experts):
        raise ValueError("invalid expert ownership or top-k")
    remote = sorted(set(range(experts)).difference(owned))
    total = tokens * topk
    few = max(0, topk-len(remote))
    many = min(len(owned), total)
    stride = max(1, len(owned)//16)
    for active in sorted({few, many, min(topk, many), *range(few, many+1, stride)}):
        low = max(active, total - tokens*len(remote))
        high = min(active*tokens, total)
        if low > high:
            continue
        for rows in sorted({low, high, min(high, max(low, total*len(owned)//experts))}):
            counts = [0]*experts
            for k, n in zip(owned[:active], _spread(rows, active), strict=True):
                counts[k] = n
            local = tuple(counts)
            for k, n in zip(remote, _spread(total-rows, len(remote)), strict=True):
                counts[k] = n
            yield tuple(counts), local


def _sample(call, execution, counts, local):
    # A different histogram can change tile padding. Retaining a previous
    # launch here would give valid shapes but incorrect memory and latency.
    s = call.kernel_spec
    attrs = dict(s.attributes, tokens_per_expert=counts, local_tokens_per_expert=local)
    launch = s.launch
    if launch is not None:
        launch = select_launch_config(s.hardware_id, s.kind, s.shape, s.dtype, s.variant,
                                      attrs, hardware=execution.hardware_by_id[s.hardware_id])
    spec = replace(s, attributes=attrs, launch=launch)
    trial = replace(call, kernel_spec=spec, dependencies=())
    price = predict_kernel_plan(KernelPlan([trial]), execution.hardware_by_id,
                                execution.prediction_method)[trial.call_id]
    timing = (price.t_total_s, price.t_launch_s, price.bottleneck_group,
              tuple(price.t_per_group.items()), tuple(price.t_per_resource.items()))
    return (*describe(spec), timing, 1)


def _samples(execution, groups, maximum):
    # Power-of-two grid plus the point where all experts can first be used.
    sizes = {1, maximum} | {1 << i for i in range(maximum.bit_length())}
    for _, dims, _ in groups:
        shape = dict(dims)
        if "experts" in shape and "topk" in shape:
            n = shape["experts"] // shape["topk"]
            sizes.update(q for q in (n, n+1, 2*n, 3*n, 4*n) if 0 < q <= maximum)
    for number, q in enumerate(sorted(sizes)):
        plan = sample_plan(execution, [[q, 0, 0]], number)
        seen = set()
        for call in plan.calls:
            spec = call.kernel_spec
            if (spec.kind not in (KernelKind.FUSED_MOE, KernelKind.UNFUSED_MOE)
                    or call.memory_bindings is not None or call.source_launches):
                continue
            attrs, dims = spec.attributes, spec.shape
            if not {"experts", "topk", "tokens"} <= dims.keys():
                continue
            owned = attrs.get("owned_experts")
            if (not owned or len(attrs.get("tokens_per_expert", ())) != dims["experts"]
                    or len(attrs.get("local_tokens_per_expert", ())) != dims["experts"]):
                continue
            group, _ = coordinate(*describe(spec))
            if group not in groups or group in seen:
                continue
            seen.add(group)
            measurements = []
            for counts, local in histograms(dims["tokens"], dims["topk"], dims["experts"], owned):
                item = _sample(call, execution, counts, local)
                if coordinate(*item[:2])[0] == group:
                    measurements.append(item)
            if measurements:
                yield dict(observations=measurements)


def attach_routing_support(config, source, target):
    """Write a new, strictly bounded lookup surface for misses only."""
    from .table_archive import load_document

    if Path(target).resolve() == Path(source).resolve():
        raise ValueError("write the expanded table to a separate file")
    doc = load_document(Path(source).read_bytes())
    key = deployment_key(config)
    table = OfflineKernelTable(doc, key, None)
    groups = {g for g in table.curves if g[-1] == ("active", "local_rows")}
    if not groups:
        raise ValueError("no routed operator in the kernel table")
    maximum = min(config.max_model_len, config.max_batched_tokens or config.max_model_len)
    extension = compile_table(key, _samples(create_collector(config), groups, maximum))
    doc["routing_support"] = extension["curves"]
    doc["routing_support_summary"] = extension["summary"]
    OfflineKernelTable(doc, key, None)
    write_table(target, doc)
    return extension["summary"]


def missing_history(graphs, maximum, missing_keys=None):
    """Closed intervals missing a price for a native rank-zero Decode step."""
    def covers(graph, history):
        for _, curve, x, y, axis, _ in graph.variable:
            if axis[0] == "history":
                value, _ = curve.lookup(x, y + (history if axis[1] == 0 else 0),
                                        total_only=True)
                if value is None:
                    return False
        return True

    holes = []
    start = None
    for history in range(1, maximum):
        group = graphs.unit_candidates(history)
        if not group:
            if missing_keys is None:
                raise ValueError(f"build the missing Decode graph for history {history} first")
            missing_keys.setdefault(graphs.unit_key(history), history)
        if any(covers(g, history) for g in group):
            if start is not None:
                holes.append((start, history-1))
                start = None
        elif start is None:
            start = history
    if start is not None:
        holes.append((start, maximum-1))
    return holes


def complete_graphs(config, owners, source, target, grid, *, first_step=0, layout=None):
    """Close gaps in an explicit schedule grid without replaying a workload.

    Leave every existing observation intact. Price and compile each missing
    input from one native plan. Re-open the serialized result to prove coverage
    for this grid, including any additional algorithm or history boundaries.
    """
    from .table_archive import _open_table, restore, load_document, _encode, verify
    from .kernel_samples import capture_plan, sample_requests
    from .kernelplan import length_step
    from .runtime import prepare_scheduled_step
    from .kernel_table import _Surface, _tuples

    if Path(source).resolve() == Path(target).resolve():
        raise ValueError("write the expanded table to a separate file")
    checked = verify(config, owners, source, grid, first_step=first_step, layout=layout)
    if not checked["misses"]:
        from shutil import copyfile
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
        return dict(checked, initial_misses=0, programs_added=0, points_added=0)

    cfg, graphs = _open_table(config, owners, source, (), (), layout)
    lut = graphs.execution.kernel_lut
    restore(cfg, graphs, lut.archive)
    doc = load_document(Path(source).read_bytes())
    grids = {_tuples(key): rows for key, rows in doc["curves"]}
    surfaces = {id(c): k for k, c in lut.curves.items()}
    existing = {id(g) for _, g in graphs.startup_programs()}
    collector = create_collector(config)
    added = 0
    for item in checked["misses"]:
        values = item["rows"]
        rows, lengths = sample_requests(values)
        step = length_step(item["step_id"], rows, graphs.layout)
        collector._source_workspace_capacity_by_pool.clear()
        plan = prepare_scheduled_step(collector, step, lengths, table_source=True)
        sample = capture_plan(collector, plan, values, owners)
        observation = compile_table(doc["deployment"], [sample])
        for group, points in observation["curves"]:
            curve = lut.curves.get(group)
            extra = [p for p in points if curve is None
                     or curve.lookup(*p[:2], total_only=True)[0] is None]
            if not extra:
                continue
            added += len(extra)
            data = grids.setdefault(group, [])
            data.extend(extra)
            data.sort(key=lambda row: row[:2])
            new = _Surface(data)
            if curve is None:
                lut.curves[group] = new
                surfaces[id(new)] = group
            else:
                # Loaded programs retain the original surface by identity.
                curve.grid, curve.xs, curve.ys = new.grid, new.xs, new.ys
                curve._clock_columns.clear()
        doc["transfer_shapes"].extend(observation["transfer_shapes"])
        for name in ("schedules", "local_calls", "external_calls"):
            doc["summary"][name] = doc["summary"].get(name, 0) + observation["summary"].get(name, 0)
        if not graphs.has_startup(step, lengths, check_history=True):
            graphs.remember(step, lengths, plan, scratch=collector, check_history=True)
    additions = [_encode(k, g, surfaces) for k, g in graphs.startup_programs()
                 if id(g) not in existing and g.local_plan is None]
    doc["graph_archive"]["programs"].extend(additions)
    doc["curves"] = list(grids.items())
    doc["summary"]["points"] = sum(map(len, grids.values()))
    doc["graph_grid_extension"] = [dict(rows=m["rows"], step_id=m["step_id"])
                                    for m in checked["misses"]]
    write_table(target, doc)
    result = verify(config, owners, target, grid, first_step=first_step, layout=layout)
    return dict(result, initial_misses=len(checked["misses"]),
                programs_added=len(additions), points_added=added)


def complete_history(config, owners, source, target, *, layout=None):
    """Fill measured endpoints, never bridge two physical algorithms.

    Use a disposable copy for verification. Original anchors and every
    multi-request curve are left in place. Missing programs, unpriced
    constants and incompatible launches require a new graph grid.
    """
    from .table_archive import _open_table, restore, load_document, _encode
    from .kernel_samples import capture, sample_requests
    from .kernelplan import length_step
    from .runtime import prepare_scheduled_step
    from .kernel_table import _Surface, _tuples

    if Path(source).resolve() == Path(target).resolve():
        raise ValueError("write the expanded table to a separate file")
    cfg, graphs = _open_table(config, owners, source, (), (), layout)
    lut = graphs.execution.kernel_lut
    if lut.archive is None:
        raise ValueError("history coverage requires an existing graph archive")
    restore(cfg, graphs, lut.archive)
    if graphs.stats["archive_mismatches"] or graphs.stats["graphs_unpriced"]:
        raise ValueError("invalid graph archive or missing constant prices")
    doc = load_document(Path(source).read_bytes())
    grids = {_tuples(key): anchors for key, anchors in doc["curves"]}
    new_shapes = {}
    missing = missing_history(graphs, config.max_model_len, new_shapes)
    existing = {id(g) for _, g in graphs.startup_programs()}
    original = missing
    measured = []
    collector = create_collector(config) if missing else None
    while missing:
        # A page-write selector can recur every few tokens. Sample the two
        # extremes of each structural class, not every isolated gap. Recheck
        # *all* integers afterwards in case a physical selector subdivides it.
        spans = {}
        for first, last in missing:
            for h in range(first, last+1):
                key = graphs.unit_key(h)
                spans.setdefault(key, [h, h])[1] = h
        endpoints = sorted({h for span in spans.values() for h in span})
        samples = [capture(collector, [[0, h, 0]], len(measured)+i, owners)
                   for i, h in enumerate(endpoints)]
        prices = compile_table(doc["deployment"], samples)
        measured.extend(endpoints)
        for group, rows in prices["curves"]:
            if group[-1] != ("query_tokens", "cached_tokens") or group not in grids:
                continue
            curve = lut.curves[group]
            extra = [row for row in rows if row[0] == 1
                     and curve.lookup(*row[:2], total_only=True)[0] is None]
            if not extra:
                continue
            anchors = grids[group]
            anchors.extend(extra)
            anchors.sort(key=lambda row: row[:2])
            # All archived operands in this disposable verifier refer to
            # this surface. Refresh only the column of real observations.
            fresh = _Surface(anchors)
            curve.grid, curve.xs, curve.ys = fresh.grid, fresh.xs, fresh.ys
            curve._clock_columns.clear()
        for h in endpoints:
            requests, lengths = sample_requests([[0, h, 0]])
            step = length_step(f"main:prebuild-{h}", requests, graphs.layout)
            if graphs.has_startup(step, lengths, check_history=True):
                continue
            collector._source_workspace_capacity_by_pool.clear()
            plan = prepare_scheduled_step(collector, step, lengths, table_source=True)
            graphs.remember(step, lengths, plan, scratch=collector, check_history=True)
        new_shapes = {}
        remaining = missing_history(graphs, config.max_model_len, new_shapes)
        if remaining == missing or len(measured) > config.max_model_len:
            raise ValueError(f"physical Decode graph grid is incomplete at {remaining[:5]}")
        missing = remaining
    doc["summary"]["points"] = sum(map(len, grids.values()))
    reverse = {id(c): k for k, c in lut.curves.items()}
    additions = [_encode(k, g, reverse) for k, g in graphs.startup_programs()
                 if id(g) not in existing and g.local_plan is None]
    doc["graph_archive"]["programs"].extend(additions)
    report = dict(initial_gaps=len(original), missing_count=sum(b-a+1 for a, b in original),
                  histories=config.max_model_len-1, measured=measured,
                  programs_added=len(additions))
    doc["history_support"] = report
    write_table(target, doc)
    return report

"""Build a read-only Detail kernel table from a deployment and scheduled input grid."""
import argparse
import json
from pathlib import Path


def validate_rows(rows, config):
    """Validate (new prompt count, cached count, DP rank) for one sample."""
    if not rows:
        raise ValueError("an anchor requires at least one scheduled request")
    by_rank = [0] * config.data_parallel_size
    tokens = [0] * config.data_parallel_size
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) not in (3, 4):
            raise ValueError("expected new tokens, cached tokens, DP rank and optional prompt length")
        q, k, rank = row[:3]
        if any(type(v) is not int or v < 0 for v in row):
            raise ValueError("anchor counts and ranks must be nonnegative integers")
        if rank >= len(by_rank) or (q == k == 0):
            raise ValueError("invalid DP rank or empty decode history")
        if k + (q or 1) > config.max_model_len:
            raise ValueError("anchor exceeds the configured context")
        if len(row) == 4:
            prompt = row[3]
            if not 0 < prompt <= config.max_model_len or (q and prompt < k + q) or (not q and prompt > k):
                raise ValueError("prompt length disagrees with the scheduled context")
            if q and prompt > k + q and config.enable_chunked_prefill is False:
                raise ValueError("intermediate chunks require chunked prefill")
        by_rank[rank] += 1
        tokens[rank] += q or 1
    if max(by_rank) > config.max_requests:
        raise ValueError("anchor exceeds max_requests")
    if config.max_batched_tokens and max(tokens) > config.max_batched_tokens:
        raise ValueError("anchor exceeds the per-rank token budget")


def build(recipe, target, *, allow_partial=False):
    from astermind.common.bootstrap import activate
    root = activate()
    from .runtime import MidlayerCellConfig
    from .kernel_samples import capture, create_collector, deployment_key
    from .kernel_table import compile_table, write_table

    config = MidlayerCellConfig(root, **recipe["config"])
    if (config.compute_mode != "midlayer" or config.deployment != "colocated"
            or config.sequence_parallel_size != 1 or config.kernel_table_file
            or config.kernel_lut or config.isolated_isl_table_file):
        raise ValueError("supply a colocated native midlayer configuration without a table")
    owners = recipe["owners"]
    if len(owners) != config.tensor_parallel_size * config.data_parallel_size * config.pipeline_parallel_size:
        raise ValueError("owners must contain one satellite for every physical rank")
    if not all(type(v) in (str, int) and v != "" for v in owners):
        raise ValueError("use satellite identifiers or indices in rank order")
    first = recipe.get("first_step", 0)
    if type(first) is not int or first < 0:
        raise ValueError("first_step must be a nonnegative integer")
    for rows in recipe["grid"]:
        validate_rows(rows, config)
    execution = create_collector(config)
    covered, rejected = [], []

    def generate():
        for i, rows in enumerate(recipe["grid"], first):
            try:
                sample = capture(execution, rows, i, owners)
            except (NotImplementedError, ValueError) as exc:
                if not allow_partial:
                    raise
                rejected.append(dict(rows=rows, reason=f"{type(exc).__name__}: {exc}"))
                continue
            covered.append(rows)
            yield sample

    table = compile_table(deployment_key(config), generate())
    table.update(grid=covered, rejected=rejected, provenance=dict(
        collector="Uni3Sim midlayer via AsterMind Detail", owners=owners,
        expert_routing_seed=config.expert_routing_seed, first_step=first))
    write_table(target, table)
    return dict(**table["summary"], rejected=len(rejected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--allow-partial", action="store_true",
                        help="record inputs rejected by Detail instead of failing the entire grid")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-graphs", action="store_true",
                      help="check graph_grid against target in read-only mode, exit 1 on any miss")
    mode.add_argument("--graphs-from", type=Path, metavar="TABLE.json.gz",
                        help="attach static graphs to an existing compatible table using "
                             "graph_prompts and optional graph_grid from the recipe")
    mode.add_argument("--routing-support-from", type=Path, metavar="TABLE.json.gz",
                      help="measure boundary histograms with Detail and keep existing prices")
    mode.add_argument("--complete-history-from", type=Path, metavar="TABLE.json.gz",
                      help="check every single-request Decode history and sample missing curve endpoints")
    mode.add_argument("--complete-graphs-from", type=Path, metavar="TABLE.json.gz",
                      help="add missing graph_grid inputs and unpriced kernels with Detail")
    mode.add_argument("--compact-from", type=Path, metavar="TABLE.json.gz",
                      help="store repeated graph layouts once without changing physical prices")
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8-sig"))
    if any((args.graphs_from, args.verify_graphs, args.routing_support_from,
            args.complete_history_from, args.complete_graphs_from, args.compact_from)):
        from astermind.common.bootstrap import activate
        root = activate()
        from .runtime import MidlayerCellConfig
        from .table_archive import attach, verify
        cfg = MidlayerCellConfig(root, **recipe["config"])
        if args.compact_from:
            if args.target.resolve() == args.compact_from.resolve():
                parser.error("write the compact table to a separate file")
            from .kernel_samples import deployment_key
            from .table_archive import load_document
            from .kernel_table import OfflineKernelTable, write_table
            doc = load_document(args.compact_from.read_bytes())
            table = OfflineKernelTable(doc, deployment_key(cfg), None)
            if not table.archive:
                parser.error("the physical table has no graph archive")
            write_table(args.target, doc)
            print(json.dumps(dict(programs=len(table.archive["programs"]),
                                  bytes_before=args.compact_from.stat().st_size,
                                  bytes_after=args.target.stat().st_size)))
            return
        if args.complete_graphs_from:
            from .table_coverage import complete_graphs
            result = complete_graphs(cfg, recipe["owners"], args.complete_graphs_from,
                                     args.target, recipe.get("graph_grid"),
                                     first_step=recipe.get("graph_first_step", 0),
                                     layout=recipe.get("graph_layout"))
            print(json.dumps(result))
            if result["misses"]:
                raise SystemExit(1)
            return
        if args.complete_history_from:
            from .table_coverage import complete_history
            print(json.dumps(complete_history(cfg, recipe["owners"], args.complete_history_from,
                                              args.target, layout=recipe.get("graph_layout"))))
            return
        if args.routing_support_from:
            from .table_coverage import attach_routing_support
            print(json.dumps(attach_routing_support(cfg, args.routing_support_from, args.target)))
            return
        if args.verify_graphs:
            result = verify(cfg, recipe["owners"], args.target, recipe.get("graph_grid"),
                            layout=recipe.get("graph_layout"), first_step=recipe.get("graph_first_step", 0))
            print(json.dumps(result))
            if result["misses"]:
                raise SystemExit(1)
            return
        if args.target.resolve() == args.graphs_from.resolve():
            parser.error("write the new graph table to a separate file")
        result = attach(cfg, recipe["owners"], args.graphs_from, args.target,
                        recipe.get("graph_prompts", ()), grid=recipe.get("graph_grid", ()),
                        layout=recipe.get("graph_layout"))
    else:
        result = build(recipe, args.target, allow_partial=args.allow_partial)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

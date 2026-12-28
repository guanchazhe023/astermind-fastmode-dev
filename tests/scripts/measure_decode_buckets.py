"""Compare aligned single-step Decode times within a Cell using native vLLM."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


def bounds(order, routed):
    # Lower and upper endpoints both included. Each bucket is cold on entry.
    for lo_n, hi_n, lo_k, hi_k in [(1, 4, 1, 512), (5, 8, 1537, 2048), (1, 4, 3585, 4096)]:
        if routed:
            for n in (lo_n, hi_n):
                endpoints = [(n, lo_k), (n, lo_k+255), (n, lo_k+256), (n, hi_k)]
                yield from (endpoints if order == 0 else reversed(endpoints))
            continue
        corners = [(lo_n, lo_k), (hi_n, hi_k), (lo_n, hi_k), (hi_n, lo_k)]
        yield from (corners[order:] + corners[:order])


def measure(model, mode, table, hardware, cross, seed_corner, output, legacy_window):
    raw = scene('DS03' if cross else 'DS01', compute_mode=mode)
    raw['cells'] = raw['cells'][:1]
    cell = raw['cells'][0]
    config_file = Path(__file__).resolve().parents[2] / "astermind/engine/compute/upstream/configs/model" / (model + ".json")
    definition = json.loads(config_file.read_text())
    if definition.get("num_experts") or definition.get("n_routed_experts"):
        cell.update(expert_routing_seed=42)
    cell.update(model=f'configs/model/{model}.json', hardware_id=hardware,
                hardware=f'configs/hardware/{hardware}.yaml', scheduler_adapter='vllm_0_30',
                max_model_len=8192, max_batched_tokens=16384, max_requests=8, num_kv_blocks=2048)
    raw.update(requests=[], timeline_granularity='request', horizon_ns=250_000_000_000,
               output_delivery='by_batch')
    if mode == 'fast_mode':
        raw['fast_decode_reuse_window'] = 128 if legacy_window else 0
        raw['fast_decode_table'] = table
    shapes = [(n, k) for n in (1, 2, 4, 7, 8) for k in (1, 128, 256, 512, 1024, 2048)]
    shapes += [(1, 64), (4, 256), (8, 2048), (1, 4096), (1, 4352)]
    if seed_corner is not None:
        shapes = list(bounds(seed_corner, bool(cell.get("expert_routing_seed"))))
    for i, (n, k) in enumerate(shapes):
        for j in range(n):
            raw['requests'].append(dict(id=f'r{i}-{j}', cell=cell['id'], user_device='user',
                                        arrival_ns=i*6_000_000_000, input_tokens=k,
                                        output_tokens=3 if seed_corner is None else 2, input_bytes=0))
    config = SimulationConfig.model_validate(raw)
    with Simulation(config, cell_init_workers=1) as sim:
        result = sim.run()
    assert result['status'] == 'completed', str(result['requests'])[:600]
    timestamps = {}
    for token in result['produced_outputs']:
        timestamps.setdefault(token['request_id'], []).append(token['produced_time_s'].ticks)
    rows = []
    for i, (n, k) in enumerate(shapes):
        times = timestamps[f"r{i}-0"]
        assert all(timestamps[f'r{i}-{j}'] == times for j in range(n)), (n, k)
        assert len(times) == (3 if seed_corner is None else 2)
        rows.extend((n, k+j, b-a) for j, (a, b) in enumerate(zip(times, times[1:])))
    report = json.dumps(dict(legacy_window=legacy_window, seed_corner=seed_corner, model=model, hardware=hardware, cross=cross, mode=mode, table=table,
                          samples=rows, stats=result['measurement']['request_execution'],
                          seconds=result['measurement']['event_loop_wall_s']))
    if output:
        output.write_text(report + '\n')
    else:
        print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('mode', choices=['fast_mode', 'detail_mode'])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--table', action='store_true')
    group.add_argument('--legacy-window', action='store_true')
    parser.add_argument('--hardware', default='nvidia_h200')
    parser.add_argument('--cross', action='store_true')
    parser.add_argument('--seed-corner', type=int, choices=range(4))
    parser.add_argument('--output', type=Path)
    measure(**vars(parser.parse_args()))

"""Compare execution structure and source kernel predictions for fixed examples."""

from hashlib import sha256
import json
from pathlib import Path

from device import a, split_network
from identity import check
from interval import install
from layout import Layout, Native
from project import Projection
from shape_projection import ShapeProjection
from traffic import tp_waves
from check_transfer import audit


def digest(records):
    return sha256(json.dumps(sorted(records), sort_keys=True).encode()).hexdigest()


def report(z):
    graph = z.workload
    calls = z.physical_kernel_plan.calls
    alignment = sum(bool(c.kernel_spec.attributes.get("deepgemm_scale_alignment")) for c in calls)
    qkv_calls = [c.kernel_spec for c in calls if c.rank == 0 and ":layer-0:attention:qkv-a" in c.call_id]
    qkv = next((spec for spec in qkv_calls if spec.variant == "gemm"), None)
    return dict(
        nodes=len(graph.nodes),
        edges=len(graph.edges),
        kernels=len(calls),
        dag=digest(
            [(n.node_id, n.kind.name, n.variant, sorted(graph.predecessors(n.node_id))) for n in graph.nodes]
        ),
        plan=digest(
            [
                (x.call_id, x.kernel_spec.kind.name, x.kernel_spec.variant, sorted(x.dependencies))
                for x in calls
            ]
        ),
        align=alignment,
        qkv_variants=[spec.variant for spec in qkv_calls],
        gemm=dict(qkv.shape) if qkv else None,
        tile=dict(qkv.launch.tiling.tile_shape) if qkv else None,
        ps=round(z.execution_timeline.duration_s * 1e12),
    )


def main():
    check(Path.cwd())
    split_network()
    install()
    import sys
    pp = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    layout = Layout(8, pp, block_count={2: 109941, 4: 286195}[pp])
    engine = Projection(layout)
    oracle = Native(layout)
    fast = ShapeProjection(engine)
    tests = [[["prefill", x, 0, 0, 1]] for x in (8192, 5342, 5282, 2048, 113, 63, 65, 66)]
    tests.extend([[["decode", 1, h, 0, 1], ["prefill", 5341, 0, 0, 1]] for h in (256, 12000)])
    tests += [
        [["prefill", 229, 0, 0, 1], ["prefill", 238, 8192, 0, 1]],
        [["decode", 1, 39, 0, 1], ["prefill", 77, 0, 0, 1], ["prefill", 65, 512, 0, 1]],
    ]
    tests.extend([
        [["prefill", 32, 0, 0, 1], ["prefill", 32, 64, 0, 1]],
        [["prefill", 3, 0, 0, 1]] * 3,
        [["decode", 1, 128, 0, 1]] * 3 + [["prefill", 31, 0, 0, 1], ["prefill", 31, 32, 0, 1]],
        [["decode", 1, 128, 0, 1]] * 15 + [["prefill", 32, 0, 0, 1], ["prefill", 31, 32, 0, 1]],
        [["decode", 1, 128, 0, 1]] * 13 + [["prefill", 4, 0, 0, 1], ["prefill", 6, 0, 0, 1]],
        [["prefill", 2, i * 16, 0, 1] for i in range(64)],
        [["decode", 1, 8192, 0, 1]] * 63 + [["prefill", 8129, 0, 0, 1]],
        [["decode", 1, 200, 0, 1]] * 29 + [["prefill", 2, 0, 0, 1]],
        [["prefill", 2, 0, 0, 1]] * 15,
        [["prefill", 1, 16, 0, 1]],
        [["decode", 1, 90, 0, 1], ["prefill", 1, 40, 0, 1]],
    ])
    for i, rows in enumerate(tests):
        seq = 180001
        answer = fast(rows, seq)
        if (answer["kind"] == "shape_fallback") != (i >= len(tests)-2):
            raise AssertionError(("unexpected P/M path", i, answer["kind"]))
        z, t = engine.device.run(rows, seq)
        record = report(z)
        del z
        z, meta = oracle.run(rows, seq)
        audit(z, tp_waves(layout, rows))
        ref = round(z.execution_timeline.duration_s * 1e12)
        del z
        if answer["device_ps"] != ref:
            raise AssertionError((i, rows, answer["device_ps"], ref))
        print(
            json.dumps(
                dict(rows=rows, mini=record, full_ps=ref, trial=answer, delta_ps=answer["device_ps"] - ref)
            ),
            flush=True,
        )


if __name__ == "__main__":
    with a.metadata_collection_scope():
        main()

"""Fast lookup guards for the five request compositions."""
from dataclasses import dataclass, replace
from unittest import TestCase

from tests.unit.runtime.test_table_graph import scheduled  # activate native imports
from astermind.engine.compute.table_families import family, FamilyIndex
from astermind.engine.compute.kernel_samples import sample_requests
from astermind.engine.compute.kernelplan import length_step
from astermind.engine.compute.table_graph import _shape


def shape(*values):
    rows, lengths = sample_requests(values)
    return _shape(length_step("s", rows, "mla"), lengths, (), None)


@dataclass(frozen=True)
class Transfer:
    bytes: int
    link: str = "nvlink"


@dataclass(frozen=True)
class Graph:
    operands: tuple
    kernels: tuple
    edges: tuple = ((0, (), 0, 1),)
    workspace: tuple = ()
    input_limits: object = None
    local_plan: object = None
    private_dag: object = None
    routing: object = None
    fixed: tuple = ()


def program(q):
    return Graph((("curve", q * 4, 0, None, 1),),
                 (("op", "main", 0, "transfer", "device", Transfer(q * 8), 0),))


class FamilyTests(TestCase):
    def test_only_prefill_history_changes_the_family(self):
        d, p, k = (0, 100, 0), (32, 0, 0), (32, 64, 0)
        self.assertEqual([family(shape(*v)) for v in ((p,), (k,), (d,), (d, p), (d, k))],
                         ["prefill_fresh", "prefill_kv", "decode", "mixed_fresh", "mixed_kv"])

    def test_intermediate_shape_binds_sizes_without_mutating_the_template(self):
        a, b = program(10), program(20)
        idx = FamilyIndex([(shape((10, 0, 0)), a), (shape((20, 0, 0)), b)])
        _, (g,), bound = idx.candidates(shape((13, 0, 0)))
        self.assertTrue(bound)
        self.assertIs(g.edges, a.edges)
        self.assertEqual(g.operands[0][1], 52)
        self.assertEqual(g.kernels[0][-2].bytes, 104)
        self.assertEqual(a.kernels[0][-2].bytes, 80)
        for rows in [((21, 0, 0),), ((13, 2, 0),), ((13, 0, 1),), ((13, 0, 0, 26),),
                     ((0, 10, 0), (13, 0, 0)), ((10, 0, 0), (3, 0, 0))]:
            self.assertFalse(idx.candidates(shape(*rows))[1])

    def test_chunk_tail_and_compression_boundary(self):
        k = shape((16, 64, 0, 100))
        idx = FamilyIndex([(k, program(16))])
        self.assertTrue(idx.candidates(shape((16, 64, 0, 240)))[1])
        self.assertFalse(idx.candidates(shape((16, 64, 0, 80)))[1])
        self.assertFalse(idx.candidates((*k[:3], ((1, False, 1),)))[1])

    def test_cannot_cross_different_dags_resources_or_physical_coordinates(self):
        b = program(20)
        for other in (replace(b, edges=((0, (), 1, 1),)), replace(b, workspace=(1,)),
                      replace(b, operands=(("curve", 81, 0, None, 1),)),
                      replace(b, kernels=((*b.kernels[0][:5], Transfer(160, "isl"), 0),))):
            idx = FamilyIndex([(shape((10, 0, 0)), program(10)), (shape((20, 0, 0)), other)])
            self.assertFalse(idx.candidates(shape((14, 0, 0)))[1])

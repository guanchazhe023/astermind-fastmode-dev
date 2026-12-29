"""Independent lengths, changed seeds and 2048/8192-token branch boundaries."""

import argparse
from pathlib import Path
import json
import random


def samples(pp):
    rng = random.Random(1229 + pp)
    for size in range(1, 65):
        cap = min(262140, ((109941 if pp == 2 else 286195) - 100) // size * 16 - 1)
        edges = [1, 15, 16, 17, 255, 256, 511, 2047, 2048, 2049, 8192, 32769, 131071, 262139]
        h = [min(cap, rng.choice(edges)) for _ in range(size)]
        yield 15000 + size, [["decode", 1, length, 0, 1] for length in h]
        yield 16000 + size, [["decode", 1, rng.randint(1, cap), 0, 1] for _ in range(size)]
        yield (
            17000 + size,
            (
                [["decode", 1, 257 + i * 350, 0, 1] for i in range(size - 1)]
                + [["prefill", 8193 - size, 8192 if size % 2 else 90112, 0, 0]]
            ),
        )
    for j, rows in enumerate(json.loads((Path(__file__).parent / "workloads/hot.json").read_bytes())):
        for seq in (14200, 14300):
            yield seq + j, rows
    for offset in (-1, 1):
        yield 19000 + offset, [["decode", 1, 8 + offset, 0, 1], ["prefill", 66, 0, 0, 1]]
        yield 19100 + offset, [["prefill", 4096 + offset, 0, 0, 0]]
    yield 19999, [["prefill", 8192, 0, 0, 1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pp", type=int, choices=(2, 4))
    print(json.dumps(list(samples(parser.parse_args().pp))))

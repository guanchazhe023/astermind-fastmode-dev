"""Compare the run-length implementation to the original dirty-object LRU."""

import json
import random
from pathlib import Path

from identity import check
from interval import install


def random_trials(n=5000):
    check(Path.cwd())
    impl = install()
    assert impl and impl.check
    from src.kernel.cache_traffic_sim import simulate_lru_object_loops as oracle

    rng = random.Random(1228)
    for trial in range(n):
        program = []
        stages = rng.randint(1, 5)
        sizes = [rng.randint(1, 127) for _ in range(3)]
        capacity = rng.randint(max(sizes), 6400)
        for _ in range(rng.randint(2, 10)):
            repeat = rng.randint(1, 7)
            streams = []
            for _ in range(rng.randint(1, 4)):
                group = rng.randrange(3)
                key = group * 1000 + rng.randrange(45)
                count = rng.randint(1, 46)
                size = sizes[group]
                stride = rng.choice((0, 0, 0, count, count + 5))
                write = rng.randint(0, 1)
                request = size if write else rng.randint(1, size)
                tail = size if write else rng.randint(1, size)
                streams.append((key, stride, count, size, size, request, tail, write))
            program.append((repeat, rng.randrange(stages), tuple(streams)))
        # Include a disjoint partial final object.
        program.append((3, 0, ((4000, 0, 7, 128, 128, 128, 128, 1), (4007, 0, 1, 72, 72, 72, 72, 1))))
        program.append((4, 0, ((4000, 0, 7, 128, 128, 32, 32, 0), (4007, 0, 1, 72, 72, 1, 1, 0))))
        oracle(tuple(program), capacity, stages)
    if impl.stats["checked"] != n:
        raise RuntimeError("bypassed native oracle")
    print(json.dumps(impl.stats))


if __name__ == "__main__":
    random_trials()

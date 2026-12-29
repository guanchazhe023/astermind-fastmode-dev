"""Separate replica widths, page/TopK edges, idle shards and layout changes."""

import argparse
import json


def cases(dp):
    for n, h in enumerate((15, 16, 2046, 2047, 2048, 2049, 8192, 65535, 131071)):
        rows = []
        for r in range(dp):
            width = 1 if n < 4 else 1 + (r % 3) if n < 7 else 2
            rows.extend([["decode", 1, h + j * 2 + r, r, 1] for j in range(width)])
        yield [1600 + n, rows]
    yield [1783, [["prefill", 149 + i * 12, 0, i, 1] for i in range(dp)]]
    yield [1784, [["decode", 1, 2128, 0, 1]] + [["prefill", 125 + i * 7, 30, i, 1] for i in range(dp)]]
    yield [1785, [["decode", 1, 32, i, 1] for i in range(dp - 1)]]
    yield [1786, [["decode", 1, 38, i, 1] for i in range(dp) for _ in range(2)]]


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("dp", type=int)
    print(json.dumps(list(cases(arg.parse_args().dp))))

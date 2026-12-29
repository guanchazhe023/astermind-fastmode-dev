"""Probe boundaries within a template key. These are not training inputs."""
import json


def inputs():
    for q in (2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048, 2049, 8191, 8192):
        yield [["prefill", q, 256, 0, 1]]
    for w in (2, 15, 16, 17, 31, 32, 33, 63, 64):
        for total in (max(32, 2*w), 8191):
            n = total - w + 1
            yield [["decode", 1, 32 + i * 16, 0, 1] for i in range(w-1)] + [["prefill", n, 512, 0, 0]]
        yield [["prefill", 2, i*16, 0, int(i%2 == 0)] for i in range(w)]
    for sizes in ([2, 3], [30, 2], [32, 32], [128, 129], [129, 129], [257, 2048, 2]):
        for d in (0, 1, 18):
            yield [["decode", 1, 512, 0, 1]] * d + [
                ["prefill", q, (i % 2)*8192, 0, 1] for i, q in enumerate(sizes)
            ]


if __name__ == "__main__":
    print(json.dumps(list(inputs())))

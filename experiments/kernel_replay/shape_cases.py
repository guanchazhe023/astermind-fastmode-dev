"""Exercise every feasible TP8 GLM-5.3 P/M template key, without training traces."""
import json


def cases():
    for width in range(1, 65):
        for pure in (True, False):
            if not pure and width == 1:
                continue
            for total in (31 if width == 30 else 30, 160, 161):
                if total < (2 * width if pure else width + 1):
                    continue
                decodes = 0 if pure else max(1, width // 2, 2 * width - total)
                requests = [["decode", 1, 2040 + i, 0, 1] for i in range(decodes)]
                count = width - decodes
                q, extra = divmod(total - decodes, count)
                requests.extend(["prefill", q + int(i < extra), 16 * (i % 3), 0, 1] for i in range(count))
                yield requests


if __name__ == "__main__":
    print(json.dumps(list(cases())))

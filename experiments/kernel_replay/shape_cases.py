"""One non-training input per reachable key of the TP8 GLM-5.3 P/M template."""
import json


def cases():
    for width in range(1, 17):
        for decodes in (0, max(1, width // 2)):
            if decodes >= width:
                continue
            for total in (30, 64, 65):
                if total < 32 and width > 14:
                    continue
                requests = [["decode", 1, 2040 + i, 0, 1] for i in range(decodes)]
                count = width - decodes
                q, extra = divmod(total - decodes, count)
                requests.extend(["prefill", q + int(i < extra), 16 * (i % 3), 0, 1] for i in range(count))
                yield requests


if __name__ == "__main__":
    print(json.dumps(list(cases())))

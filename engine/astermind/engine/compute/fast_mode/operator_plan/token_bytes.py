"""Use the W41 symbolic-token template for native 64-token hash blocks."""

from functools import lru_cache

from astermind.engine.compute.fast_mode import token_bytes


@lru_cache(8192)
def template(start, width):
    pattern = []
    for i in range(start, start + 64):
        tail = str(i).encode()
        size = (width + len(tail)).to_bytes(8, "big").replace(b"%", b"%%")
        pattern.append(size + b"%b" + tail)
    return b"".join(pattern)


original = token_bytes._segment


def segment(digest, label, first, count):
    if count != 64:
        return original(digest, label, first, count)
    val = label.encode()
    digest.update(template(first, len(val)) % ((val,) * 64))


def enable():
    token_bytes._segment = segment

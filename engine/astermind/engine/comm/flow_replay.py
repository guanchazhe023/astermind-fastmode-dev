import ctypes as C
from pathlib import Path

T = C.c_int64
root = Path(__file__).resolve().parent
dll = C.CDLL(str(root / "link.so"))
ptr = C.POINTER(T)
dll.solve_isl.argtypes = [ptr, C.c_int, C.c_int, ptr]
dll.solve_isl.restype = T


class Cross:
    def __init__(self):
        self.wire_stats = (T * 3)()

    def wave(self, times, m=8):
        r = dll.solve_isl((T * len(times))(*times), len(times), m, self.wire_stats)
        if r < 0:
            raise RuntimeError(("ISL solver", r))
        return r

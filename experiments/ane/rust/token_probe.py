"""Check whether reordering rows changes any block-zero front outputs."""

import ctypes as ct
from pathlib import Path

import numpy as np


def main():
    root = Path("../ane-ds4")
    lib = ct.CDLL(str(root / "resident/libblock.dylib"))
    lib.block_open.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.block_open.restype = None
    lib.live_project.argtypes = [ct.c_int32, ct.c_void_p]
    lib.live_project.restype = ct.c_double
    lib.block_open(bytes(root / "block0-pair"), 2048)
    planes = np.zeros((32768, 2048), dtype="f")
    rng = np.random.default_rng(423)

    def project(n):
        return lib.live_project(n, planes.ctypes.data)

    def outputs():
        for offset, width in [
            (2048, 8192),
            (10240, 4096),
            (14336, 32),
            (14368, 32),
            (14400, 128),
        ]:
            yield planes[offset : offset + width].reshape(2048, width)

    try:
        for distinct in (1, 127, 128, 129, 1009):
            x = rng.standard_normal((distinct, 2048), dtype="f") * 0.05
            ids = rng.permutation(np.arange(2048) % distinct)
            planes[:2048] = x[ids]
            assert project(16) > 0
            expected = [p.copy() for p in outputs()]
            planes[:2048] = 0
            planes[:distinct] = x
            assert project((distinct + 127) // 128) > 0
            for p, q in zip(outputs(), expected, strict=True):
                assert np.isfinite(q).all() and np.any(q)
                assert p[ids].tobytes() == q.tobytes()
            print(f"Verified 2048 rows from {distinct} distinct inputs")
    finally:
        project(0)


if __name__ == "__main__":
    main()

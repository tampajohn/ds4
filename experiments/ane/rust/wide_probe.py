"""Compare wide Core AI tail slices with a single unsplit call using synthetic inputs."""

import ctypes as ct
from pathlib import Path

import numpy as np


def main():
    d = Path("../ane-ds4")
    lib = ct.CDLL(str(d / "libblock.dylib"))
    lib.block_open.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.block_open.restype = None
    lib.live_project.argtypes = [ct.c_int32, ct.c_void_p]
    lib.live_project.restype = ct.c_double
    lib.pipe_start.argtypes = [ct.c_int32, ct.c_int32, ct.c_void_p]
    lib.pipe_start.restype = None
    lib.pipe_wait.argtypes = [ct.c_void_p]
    lib.pipe_wait.restype = ct.c_double
    lib.block_open(bytes(d / "block0-pair"), 2048)
    a = np.zeros((32768, 2048), dtype="f")
    rng = np.random.default_rng(17)
    a[:2048] = rng.standard_normal(a[:2048].shape, dtype="f") * 0.05
    a[14528:18624] = rng.standard_normal(a[14528:18624].shape, dtype="f") * 0.05

    def project(n):
        return lib.live_project(n, a.ctypes.data)

    assert project(16) > 0
    inj = a[14400:14528].copy()
    assert project(-16) > 0
    expected_inj = a[14400:14528].reshape(2048, 128).copy()
    ref = a[18624:30912].copy()
    assert np.isfinite(ref).all() and np.any(ref)
    for n in range(9, 17):
        a[14400:14528] = inj
        a[18624:30912] = 0
        for first, count in [(0, 8), (8, n - 8)]:
            stamps = np.zeros(16)
            lib.pipe_start(first, count, a.ctypes.data)
            assert lib.pipe_wait(stamps.ctypes.data) > 0
            assert np.all(np.diff(stamps[: 2 * count]) >= 0)
        rows = 128 * n
        actual = a[14400:14528].reshape(2048, 128)
        assert np.array_equal(actual[:rows], expected_inj[:rows])
        assert np.array_equal(actual[rows:], inj.reshape(2048, 128)[rows:])
        # Residual, mixed activation and shared expert output use separate planes.
        for offset, width in [(0, 8192), (8192, 2048), (10240, 2048)]:
            plane = slice(offset, offset + width)
            result = a[18624:][plane].reshape(2048, width)
            expected = ref[plane].reshape(2048, width)
            assert np.array_equal(result[:rows], expected[:rows])
            assert not np.any(result[rows:])
        print("wide tail verified", n)
    project(0)


if __name__ == "__main__":
    main()

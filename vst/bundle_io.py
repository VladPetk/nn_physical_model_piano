"""The bundle format the C++ engine reads (``vst/core/Bundle.cpp``): named arrays in one little-endian file.

    "PNNB" | u32 version | u32 count | count x (u16 name length, name, u8 dtype, u8 ndim, u32 dims[ndim], data)

dtype 0 = float32, 1 = float64, 2 = int32. Complex arrays are stored as float64 with a trailing axis of 2 (re, im).
"""

import struct

import numpy as np

DTYPES = {np.dtype(np.float32): 0, np.dtype(np.float64): 1, np.dtype(np.int32): 2}
VERSION = 1


def _as_array(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    a = np.asarray(v)
    if np.iscomplexobj(a):
        a = np.stack([a.real, a.imag], -1).astype(np.float64)
    elif a.dtype.kind in "iub":
        a = a.astype(np.int32)
    elif a.dtype != np.float64:
        a = a.astype(np.float32)
    return np.ascontiguousarray(a)


def write_bundle(path, arrays):
    with open(path, "wb") as f:
        f.write(b"PNNB")
        f.write(struct.pack("<II", VERSION, len(arrays)))
        for name, v in arrays.items():
            a = _as_array(v)
            nb = name.encode()
            f.write(struct.pack("<H", len(nb)) + nb)
            f.write(struct.pack("<BB", DTYPES[a.dtype], a.ndim))
            f.write(struct.pack(f"<{a.ndim}I", *a.shape))
            f.write(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())


def read_bundle(path):
    inv = {v: k for k, v in DTYPES.items()}
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"PNNB"
        _, n = struct.unpack("<II", f.read(8))
        for _ in range(n):
            (ln,) = struct.unpack("<H", f.read(2))
            name = f.read(ln).decode()
            dt, nd = struct.unpack("<BB", f.read(2))
            shape = struct.unpack(f"<{nd}I", f.read(4 * nd))
            dtype = inv[dt]
            count = int(np.prod(shape)) if nd else 1
            out[name] = np.frombuffer(f.read(count * dtype.itemsize), dtype).reshape(shape)
    return out

#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""Whole files and single members: jdai's .pmat (BJData with a JSON-Mmap table) against Apache Arrow
IPC (Feather v2), Parquet, HDF5 (h5py) and MATLAB .mat (v5, scipy.io; a v7.3 .mat file is HDF5), run
as black boxes (bench/README.md).

    python bench_mmap.py [folder] [repeats]

Workspace: 8 arrays of 2048 x 2048 doubles (256 MiB; a smooth signal plus noise) and a short string.
Each format: save, load all, read the string, read one array, update the string, update one array
(same shape). Every format reads one member the best way it has: jdai through the table
(load(keys=...)), h5py one dataset, Arrow and Parquet one column (the string in the schema
metadata), scipy loadmat(variable_names=...). Updates: jdai.update (in place when the new value fits),
h5py writes into the dataset; Arrow, Parquet and .mat write the file again.

Table: 1 million rows, 7 columns (int64, two float64, int32, bool, a 20-value category, 50000 names),
as bench_python.py; save, load all, read one numeric column, read the text column. jdai keeps the
columns as members of an object (the text a list of strings).

Each time is the best of `repeats` warm runs (default 3), files in folder (default: a temporary one;
use a RAM disk such as /dev/shm for numbers that are not the disk's). Prints CSV:
case,format,operation,seconds,bytes."""

import os
import sys
import tempfile
import time

import numpy as np

import jdai

try:
    import h5py
except ImportError:
    h5py = None
try:
    import pyarrow as pa
    import pyarrow.feather as feather
    import pyarrow.parquet as pq
except ImportError:
    pa = None
try:
    import scipy.io as sio
except ImportError:
    sio = None

folder = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
NOTE = "the small member"


def best(f):
    t = 1e30
    for _ in range(repeats):
        s = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - s)
    return t


def workspace():
    rng = np.random.default_rng(1)
    k = np.arange(2048 * 2048, dtype=np.float64)
    ws = {}
    for i in range(8):
        ws["a%d" % i] = (
            np.sin(k * (1e-4 * (i + 1))) * 100 + rng.standard_normal(k.size) * 0.01
        ).reshape(2048, 2048)
    ws["note"] = NOTE
    return ws


def table(n):
    i = np.arange(1, n + 1)
    cats = np.array(["c%02d" % c for c in range(20)])
    return {
        "id": i.astype(np.int64),
        "x": np.mod(np.sin(i * 12.9898) * 43758.5453, 1),
        "y": np.floor(i / 100 + 0.5) * 0.5,
        "t": (i * 7 % 1000).astype(np.int32),
        "flag": i % 3 == 0,
        "cat": cats[(i * 13) % 20].tolist(),
        "name": ["item_%d" % (k % 50000) for k in range(1, n + 1)],
    }


# ----------------------------------------------------------------------
# the formats: save(path, data), load_all(path), member(path, name), update(path, name, value)
# ----------------------------------------------------------------------


class Jdai:
    ext = "pmat"

    def __init__(self, compression=None):
        self.zip = compression

    def save(self, p, d):
        jdai.save(d, p, compression=self.zip, compress_min=0)

    def load_all(self, p):
        return jdai.load(p)

    def member(self, p, name):
        return jdai.load(p, keys=name)

    def update(self, p, name, v):
        jdai.update(p, name, v, compression=self.zip, compress_min=0)


class H5:
    ext = "h5"

    def __init__(self, gzip=False):
        self.gzip = gzip

    def save(self, p, d):
        with h5py.File(p, "w") as h:
            for k, v in d.items():
                if isinstance(v, str):
                    h.attrs[k] = v
                elif isinstance(v, list):
                    h.create_dataset(
                        k,
                        data=np.array(v, dtype=h5py.string_dtype()),
                        compression="gzip" if self.gzip else None,
                    )
                else:
                    h.create_dataset(k, data=v, compression="gzip" if self.gzip else None)

    def load_all(self, p):
        with h5py.File(p, "r") as h:
            out = {k: h[k][()] for k in h.keys()}
            out.update(dict(h.attrs))
        return out

    def member(self, p, name):
        with h5py.File(p, "r") as h:
            return h.attrs[name] if name in h.attrs else h[name][()]

    def update(self, p, name, v):
        with h5py.File(p, "r+") as h:
            if isinstance(v, str):
                h.attrs[name] = v
            else:
                h[name][...] = v


class Arrow:
    ext = "arrow"

    def __init__(self, codec="uncompressed", parquet=False):
        self.codec, self.parquet = codec, parquet
        self.ext = "parquet" if parquet else "arrow"

    @staticmethod
    def to_table(d):
        meta, cols = {}, {}
        for k, v in d.items():
            if isinstance(v, str):
                meta[k] = v  # a short string: schema metadata
            elif isinstance(v, list):
                cols[k] = pa.array(v).dictionary_encode() if k == "cat" else pa.array(v)
            else:
                meta["shape:" + k] = ",".join(map(str, v.shape))
                cols[k] = v.ravel()
        return pa.table(cols).replace_schema_metadata(meta)

    @staticmethod
    def column(t, name):
        meta = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
        c = t.column(name)
        if pa.types.is_string(c.type) or pa.types.is_dictionary(c.type):
            return c.to_pylist()
        a = c.to_numpy()
        shape = meta.get("shape:" + name)
        return a.reshape([int(s) for s in shape.split(",")]) if shape else a

    def write(self, p, t):
        if self.parquet:
            pq.write_table(t, p, compression=self.codec)
        else:
            feather.write_feather(t, p, compression=self.codec)

    def read(self, p, columns=None):
        # Arrow's best: the file memory-mapped, columns used where they lie
        return (
            pq.read_table(p, columns=columns)
            if self.parquet
            else feather.read_table(p, columns=columns, memory_map=True)
        )

    def save(self, p, d):
        self.write(p, self.to_table(d))

    def load_all(self, p):
        t = self.read(p)
        out = {n: self.column(t, n) for n in t.column_names}
        out.update(
            {
                k.decode(): v.decode()
                for k, v in (t.schema.metadata or {}).items()
                if not k.startswith(b"shape:")
            }
        )
        return out

    def member(self, p, name):
        if name == "note":
            schema = (
                pq.read_schema(p) if self.parquet else pa.ipc.open_file(pa.memory_map(p)).schema
            )
            return schema.metadata[name.encode()].decode()
        return self.column(self.read(p, columns=[name]), name)

    def update(self, p, name, v):
        t = (
            pq.read_table(p) if self.parquet else feather.read_table(p)
        )  # no in-place update: the file again
        if isinstance(v, str):
            meta = dict(t.schema.metadata or {})
            meta[name.encode()] = v.encode()
            t = t.replace_schema_metadata(meta)
        else:
            t = t.set_column(t.column_names.index(name), name, pa.array(v.ravel()))
        self.write(p, t)


class Mat:
    ext = "mat"

    def __init__(self, compress=False):
        self.compress = compress

    def save(self, p, d):
        sio.savemat(p, d, do_compression=self.compress)

    def load_all(self, p):
        return sio.loadmat(p)

    def member(self, p, name):
        v = sio.loadmat(p, variable_names=[name])[name]
        return str(v[0]) if v.dtype.kind == "U" else v

    def update(self, p, name, v):
        d = {k: x for k, x in sio.loadmat(p).items() if not k.startswith("__")}  # the file again
        d[name] = v
        sio.savemat(p, d, do_compression=self.compress)


def formats(table_case):
    f = [
        ("pmat", Jdai()),
        ("pmat_zlib", Jdai("zlib")),
        ("pmat_zstd", Jdai("zstd")),
        ("pmat_lz4", Jdai("lz4")),
    ]  # zlib: block-parallel (zlibmt)
    if h5py and not table_case:
        f += [("hdf5", H5()), ("hdf5_gzip", H5(True))]
    if pa:
        f += [
            ("arrow_ipc", Arrow()),
            ("arrow_ipc_lz4", Arrow("lz4")),
            ("arrow_ipc_zstd", Arrow("zstd")),
            ("parquet_snappy", Arrow("snappy", True)),
            ("parquet_zstd", Arrow("zstd", True)),
        ]
    if sio and not table_case:
        f += [("mat_v5", Mat()), ("mat_v5_zip", Mat(True))]
    return f


def report(case, fmt, op, t, path):
    print("%s,%s,%s,%.6f,%d" % (case, fmt, op, t, os.path.getsize(path)), flush=True)


def run_workspace():
    ws = workspace()
    big_new = ws["a3"] * 2
    for name, f in formats(False):
        p = os.path.join(folder, "bench_ws_%s.%s" % (name, f.ext))
        try:
            report("workspace", name, "save", best(lambda: f.save(p, ws)), p)
            report("workspace", name, "load_all", best(lambda: f.load_all(p)), p)
            assert f.member(p, "note").strip() == NOTE
            report("workspace", name, "read_small", best(lambda: f.member(p, "note")), p)
            got = f.member(p, "a3")
            assert np.allclose(np.asarray(got).reshape(ws["a3"].shape), ws["a3"])
            report("workspace", name, "read_one_array", best(lambda: f.member(p, "a3")), p)
            report(
                "workspace", name, "update_small", best(lambda: f.update(p, "note", "changed!")), p
            )
            report(
                "workspace", name, "update_one_array", best(lambda: f.update(p, "a3", big_new)), p
            )
            assert np.allclose(np.asarray(f.member(p, "a3")).reshape(big_new.shape), big_new)
        except Exception as e:
            print("# workspace,%s: %s" % (name, str(e).splitlines()[0][:100]), flush=True)
        if os.path.exists(p):
            os.remove(p)


def run_table():
    tb = table(10**6)
    for name, f in formats(True):
        p = os.path.join(folder, "bench_tb_%s.%s" % (name, f.ext))
        try:
            report("table", name, "save", best(lambda: f.save(p, tb)), p)
            report("table", name, "load_all", best(lambda: f.load_all(p)), p)
            assert np.allclose(f.member(p, "x"), tb["x"])
            report("table", name, "read_column_x", best(lambda: f.member(p, "x")), p)
            assert f.member(p, "name")[:3] == tb["name"][:3]
            report("table", name, "read_column_name", best(lambda: f.member(p, "name")), p)
        except Exception as e:
            print("# table,%s: %s" % (name, str(e).splitlines()[0][:100]), flush=True)
        if os.path.exists(p):
            os.remove(p)


print(
    "# jdai %s (%d threads)%s%s%s, numpy %s; best of %d, files in %s"
    % (
        jdai.__version__,
        jdai.threads(),
        ", h5py %s" % h5py.__version__ if h5py else "",
        ", pyarrow %s" % pa.__version__ if pa else "",
        ", scipy %s" % __import__("scipy").__version__ if sio else "",
        np.__version__,
        repeats,
        folder,
    )
)
print("case,format,operation,seconds,bytes")
if pa:  # pyarrow imports some modules on first use: not in the timings
    try:
        feather.write_feather(pa.table({"w": np.arange(3)}), os.path.join(folder, "warmup.arrow"))
    except Exception:
        pass
run_workspace()
run_table()

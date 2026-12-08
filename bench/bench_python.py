#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""save/load timings of the jdai Python module and of other formats, run as black boxes
(bench/README.md): numpy .npz (np.savez, np.savez_compressed), HDF5 (h5py, raw and gzip), Apache
Arrow IPC files (Feather v2: raw, lz4, zstd) and Parquet (snappy, zstd) through pyarrow, pyjdata
(jdata.save/load, BJData), and for tree documents the json module, orjson, msgpack and bjdata.
Formats whose package is missing are skipped.

Arrow and Parquet hold tables: an array case is stored as one flattened column per array (its shape
in the schema metadata) and read back into numpy arrays of that shape. The `table` case (1 million
rows: int64, two float64, int32 and bool columns, a 20-value category and a string column) is the
kind of data Parquet is made for; there every format's load gives numpy columns and Python lists of
strings (as jdai returns them), and the `*_arrow` rows time Arrow's own read alone, without that
conversion.

    python bench_python.py [folder] [repeats] [--docs-only] [document.json ...]

Each save and load is the best of `repeats` warm runs (default 3); files go to folder (default: a
temporary one; a RAM disk such as /dev/shm gives numbers that are not the disk's). Prints CSV:
case,format,save_s,load_s,bytes. The array cases are those of bench_jdai.cpp."""

import importlib
import json
import os
import sys
import tempfile
import time

import numpy as np

import jdai


def optional(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


h5py, jdata, orjson, msgpack, bjdata = (
    optional(m) for m in ("h5py", "jdata", "orjson", "msgpack", "bjdata")
)
pa, pq, feather = (optional(m) for m in ("pyarrow", "pyarrow.parquet", "pyarrow.feather"))

folder = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
documents = [a for a in sys.argv[3:] if a != "--docs-only"]
docs_only = "--docs-only" in sys.argv[3:]  # the documents alone, without the array and table cases


def best(f):
    t = 1e30
    for _ in range(repeats):
        s = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - s)
    return t


def cases():
    rng = np.random.default_rng(1)
    n = 2048
    k = np.arange(n * n, dtype=np.float64)
    nested = {
        "a": [1, "text", np.arange(1, 101, dtype=np.int16)],
        "s": {"x": rng.random((100, 100)), "y": "abc"},
    }
    return {
        "rand_big": {"v": rng.standard_normal((n, n))},
        "smooth_big": {"v": (np.sin(k * 1e-4) * 100 + np.cos(k * 3.7e-3)).reshape(n, n)},
        "zero_big": {"v": np.zeros((n, n))},
        "int_big": {"v": rng.integers(0, 10**6, (n, n), dtype=np.int32)},
        "small": {"v%04d" % i: rng.random(100) for i in range(1, 1001)},
        "nested": nested,
        "table": table(10**6),
    }


def table(n):
    """1 million rows, the columns of mimagen's T10 table (bench/README.md)"""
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


def is_table(d):
    return "name" in d and isinstance(d["name"], list)


def flat(d, prefix=""):
    """The arrays of a nested dict, for the formats that hold only arrays (npz, HDF5)"""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + "/"))
        elif isinstance(v, np.ndarray):
            out[prefix + k] = v
    return out


def to_arrow(d):
    """A dict of equally long columns as a pyarrow Table (arrays flattened, shapes in the metadata)"""
    if is_table(d):
        cols = {
            k: (pa.array(v).dictionary_encode() if k == "cat" else pa.array(v))
            for k, v in d.items()
        }
        return pa.table(cols)
    fl = flat(d)
    lens = {v.size for v in fl.values()}
    if len(lens) != 1:
        raise ValueError("arrays of different sizes are not one table")
    meta = {k: json.dumps(v.shape) for k, v in fl.items()}
    return pa.table({k: v.ravel() for k, v in fl.items()}).replace_schema_metadata(meta)


def from_arrow(t):
    """numpy arrays (and Python lists for text), as jdai returns them"""
    meta = {k.decode(): json.loads(v) for k, v in (t.schema.metadata or {}).items()}
    out = {}
    for name in t.column_names:
        col = t.column(name)
        if (
            pa.types.is_string(col.type)
            or pa.types.is_dictionary(col.type)
            or pa.types.is_large_string(col.type)
        ):
            out[name] = col.to_pylist()
        else:
            a = col.to_numpy()
            out[name] = a.reshape(meta[name]) if name in meta else a
    return out


def arrow_formats(table_case):
    f = {}
    if not pa:
        return f
    for name, codec in (
        ("arrow_ipc", "uncompressed"),
        ("arrow_ipc_lz4", "lz4"),
        ("arrow_ipc_zstd", "zstd"),
    ):
        f[name] = (
            "arrow",
            lambda d, p, c=codec: feather.write_feather(to_arrow(d), p, compression=c),
            lambda p: from_arrow(feather.read_table(p)),
        )
    for name, codec in (("parquet", "snappy"), ("parquet_zstd", "zstd")):
        f[name] = (
            "parquet",
            lambda d, p, c=codec: pq.write_table(to_arrow(d), p, compression=c),
            lambda p: from_arrow(pq.read_table(p)),
        )
    if table_case:
        f["arrow_ipc_lz4_arrow"] = (
            "arrow",
            lambda d, p: feather.write_feather(to_arrow(d), p, compression="lz4"),
            lambda p: feather.read_table(p),
        )
        f["parquet_zstd_arrow"] = (
            "parquet",
            lambda d, p: pq.write_table(to_arrow(d), p, compression="zstd"),
            lambda p: pq.read_table(p),
        )
    return f


def table_formats():
    f = {}
    for name, zip_ in (("jdai_bjd", None), ("jdai_bjd_zstd", "zstd"), ("jdai_bjd_lz4", "lz4")):
        f[name] = (
            "bjd",
            lambda d, p, z=zip_: jdai.save(d, p, compression=z, compress_min=0),
            jdai.load,
        )
    f["jdai_json_zstd"] = (
        "json",
        lambda d, p: jdai.save(d, p, compression="zstd", compress_min=0),
        jdai.load,
    )
    f.update(arrow_formats(True))
    return f


def array_formats():
    f = {}
    for name, zip_ in (
        ("jdai_bjd", None),
        ("jdai_bjd_zlib", "zlib"),
        ("jdai_bjd_zstd", "zstd"),
        ("jdai_bjd_lz4", "lz4"),
    ):
        f[name] = (
            "bjd",
            lambda d, p, z=zip_: jdai.save(d, p, compression=z, compress_min=0),
            jdai.load,
        )
    f["jdai_json_zstd"] = (
        "json",
        lambda d, p: jdai.save(d, p, compression="zstd", compress_min=0),
        jdai.load,
    )
    f["npz"] = (
        "npz",
        lambda d, p: np.savez(p, **{k.replace("/", "."): v for k, v in flat(d).items()}),
        lambda p: dict(np.load(p)),
    )
    f["npz_zip"] = (
        "npz",
        lambda d, p: np.savez_compressed(p, **{k.replace("/", "."): v for k, v in flat(d).items()}),
        lambda p: dict(np.load(p)),
    )
    if h5py:

        def h5save(d, p, gzip=False):
            with h5py.File(p, "w") as h:
                for k, v in flat(d).items():
                    h.create_dataset(k, data=v, compression="gzip" if gzip else None)

        def h5load(p):
            out = {}
            with h5py.File(p, "r") as h:
                h.visititems(
                    lambda k, v: out.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None
                )
            return out

        f["h5"] = ("h5", h5save, h5load)
        f["h5_gzip"] = ("h5", lambda d, p: h5save(d, p, True), h5load)
    if jdata:
        f["pyjdata_bjd"] = ("jdb", lambda d, p: jdata.save(d, p), jdata.load)
        f["pyjdata_bjd_zlib"] = (
            "jdb",
            lambda d, p: jdata.save(d, p, {"compression": "zlib"}),
            jdata.load,
        )
    f.update(arrow_formats(False))
    return f


def tree_formats():
    f = {
        "jdai_json": ("json", lambda d, p: jdai.save(d, p), jdai.load),
        "jdai_bjd": ("bjd", lambda d, p: jdai.save(d, p), jdai.load),
        "jdai_msgpack": ("msgpack", lambda d, p: jdai.save(d, p), jdai.load),
        "json": (
            "json",
            lambda d, p: open(p, "w").write(json.dumps(d, separators=(",", ":"))),
            lambda p: json.loads(open(p, "rb").read()),
        ),
    }
    if orjson:
        f["orjson"] = (
            "json",
            lambda d, p: open(p, "wb").write(orjson.dumps(d)),
            lambda p: orjson.loads(open(p, "rb").read()),
        )
    if msgpack:
        f["msgpack"] = (
            "msgpack",
            lambda d, p: open(p, "wb").write(msgpack.packb(d)),
            lambda p: msgpack.unpackb(open(p, "rb").read()),
        )
    if bjdata:
        f["bjdata"] = (
            "bjd",
            lambda d, p: open(p, "wb").write(bjdata.dumpb(d)),
            lambda p: bjdata.loadb(open(p, "rb").read()),
        )
    if jdata:
        f["pyjdata_json"] = ("json", lambda d, p: jdata.save(d, p), jdata.load)
    return f


def run(name, value, formats):
    for fmt, (ext, save, load) in formats.items():
        path = os.path.join(folder, "bench_%s_%s.%s" % (name, fmt, ext))
        try:
            ts = best(lambda: save(value, path))
            tl = best(lambda: load(path))
        except Exception as e:  # a format that cannot hold this value
            print("# %s,%s: %s" % (name, fmt, str(e).splitlines()[0][:80]), flush=True)
            continue
        print("%s,%s,%.4f,%.4f,%d" % (name, fmt, ts, tl, os.path.getsize(path)), flush=True)
        os.remove(path)


print(
    "# jdai %s, %d threads, numpy %s%s%s, best of %d, files in %s"
    % (
        jdai.__version__,
        jdai.threads(),
        np.__version__,
        ", h5py %s" % h5py.__version__ if h5py else "",
        ", pyarrow %s" % pa.__version__ if pa else "",
        repeats,
        folder,
    )
)
print("case,format,save_s,load_s,bytes")
if pa:
    # pyarrow imports some modules on first use (and may warn about them then): not in the timings
    try:
        feather.write_feather(pa.table({"w": np.arange(3)}), os.path.join(folder, "warmup.arrow"))
    except Exception:
        pass
for name, value in ({} if docs_only else cases()).items():
    run(name, value, table_formats() if is_table(value) else array_formats())
for p in documents:
    with open(p, "rb") as f:
        doc = json.loads(f.read())
    run(os.path.basename(p).split(".")[0], doc, tree_formats())

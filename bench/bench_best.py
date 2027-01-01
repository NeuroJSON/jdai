#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""jdai at its best against the best Python formats and parsers, payload type by payload type
(bench/README.md).

    python bench_best.py [folder] [repeats] [document.json ...]

jdai uses what it has: .pmat files (BJData with a JSON-Mmap table) and .jmat (JSON with one), members
and paths read through the table (load(keys=...)), zero-copy views of the mapped file (view=True),
block-parallel zlib, zstd and lz4 on 8 threads with or without byte shuffling, in-place updates of
members and paths (jdai.update), and enumerations for string columns. Every other format is given its
own best: numpy's npz; HDF5 (h5py; compressed datasets in chunks of about 4 MiB) with gzip and,
through hdf5plugin, zstd, lz4 and Blosc2 (8 threads, shuffled); Blosc2 itself (a DictStore .b2z of
NDArrays with Blosc2's own chunks and blocks, 8 threads, shuffled; and, the _files engines, its fastest
setup: a folder with one memory-mapped .b2nd file per array, level 1); Apache Arrow IPC memory-mapped (one
record batch: zero-copy columns) and Parquet (floats byte_stream_split without a dictionary),
with text columns as lists of str as jdai returns them, and (the _np engines) as numpy object arrays,
as Arrow converts them fastest; MessagePack by
msgpack, ormsgpack and msgspec (arrays as raw bytes, as msgpack-numpy does); JSON by orjson, msgspec,
pysimdjson (lazy: one value read without building the rest) and the json module; and bjdata, the
BJData C extension.

Payloads: float_arrays (8 arrays of 2048 x 2048 doubles, a smooth signal plus noise, 256 MiB, and a
short string), regular_arrays (4 of 64 MiB with long repeats, the data Blosc2's own benchmarks use: a
linspace, a counter, rounded float32 fields mostly zero, and the bit pattern of c-blosc2's b2bench),
int_arrays (8 of 2048 x 2048 int32, smooth with noise), complex_arrays (4 of 1024 x 1024
complex128), many_small (10000 arrays of 100 doubles), table (1 million rows, 7 columns: int64, two
float64, int32, bool, a 20-value category, 50000 names) and each JSON document given (trees).

Operations: save, load_all, load_all+use (the arrays summed: a view's pages are read then),
read_one / read_one+use (one array, column or path), read_small (the string), update_one (one array,
column or path replaced, same shape), update_small, and the file size. A format that cannot do an
operation gets a row saying why (status "n/a: ..."): no data type for it, or no partial read (the
whole file is parsed), or no update in place (the whole file is written again: still timed).

Each time is the best of `repeats` warm runs (default 3; one run when it takes over 10 s), files in
folder (default: a temporary one; use a RAM disk such as /dev/shm). Prints CSV:
payload,family,engine,operation,seconds,bytes,status."""

import copy
import gc
import json
import os
import re
import shutil
import sys
import tempfile
import time

os.environ.setdefault("BLOSC_NTHREADS", "8")  # Blosc2 in HDF5 on as many threads as jdai

import numpy as np

import jdai


def optional(name):
    try:
        return __import__(name)
    except ImportError:
        return None


h5py, hdf5plugin, blosc2, orjson, msgpack, ormsgpack, msgspec, simdjson, bjdata = (
    optional(m)
    for m in (
        "h5py",
        "hdf5plugin",
        "blosc2",
        "orjson",
        "msgpack",
        "ormsgpack",
        "msgspec",
        "simdjson",
        "bjdata",
    )
)
try:
    import pyarrow as pa
    import pyarrow.feather as feather
    import pyarrow.parquet as pq
except ImportError:
    pa = None
if msgspec:
    import msgspec.json
    import msgspec.msgpack

folder = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
documents = sys.argv[3:]
NOTE = "the small member"
SMALL = bool(os.environ.get("JDAI_BENCH_SMALL"))  # tiny payloads: a quick check of the harness
PAYLOADS = os.environ.get("JDAI_BENCH_PAYLOADS", "").split()  # only these (default: all)
ENGINES = os.environ.get("JDAI_BENCH_ENGINES", "")  # only the engines whose name this pattern finds
N2, N1, NS, NT = (64, 32, 100, 2000) if SMALL else (2048, 1024, 10000, 10**6)


class NotAvailable(Exception):
    pass


def best(f):
    t = 1e30
    out = None
    for _ in range(repeats):
        out = None
        gc.collect()
        s = time.perf_counter()
        out = f()
        t = min(t, time.perf_counter() - s)
        if t > 10:
            break
    return t, out


# ----------------------------------------------------------------------
# payloads
# ----------------------------------------------------------------------


def float_arrays():
    rng = np.random.default_rng(1)
    k = np.arange(N2 * N2, dtype=np.float64)
    d = {
        "a%d"
        % i: (np.sin(k * (1e-4 * (i + 1))) * 100 + rng.standard_normal(k.size) * 0.01).reshape(
            N2, N2
        )
        for i in range(8)
    }
    d["note"] = NOTE
    return d


def regular_arrays():
    n = 2 * N2 * N2  # doubles in 64 MiB
    rng = np.random.default_rng(1)
    a = rng.standard_normal((150, 150))
    for ax in (0, 1):  # a smooth field, its lower part cut to zero and the rest rounded: like rain
        a = sum(np.roll(a, k, ax) for k in range(-8, 9)) / 17
    a = np.round(np.clip(a - a.std() * 0.5, 0, None) / a.std() * 64) / 64
    i = np.arange(2 * n, dtype=np.uint32)
    return {
        "linspace": np.linspace(0, 1, n).reshape(-1, N2),
        "count": np.arange(n, dtype=np.int64).reshape(-1, N2),
        "a3": np.resize(a, 2 * n).astype(np.float32).reshape(-1, N2),
        "bits": (((i << 26) ^ (i << 18) ^ (i << 11) ^ (i << 3) ^ i) & ((1 << 19) - 1))
        .astype(np.int32)
        .reshape(-1, N2),
        "note": NOTE,
    }


def int_arrays():
    rng = np.random.default_rng(2)
    k = np.arange(N2 * N2, dtype=np.float64)
    d = {
        "a%d"
        % i: (np.sin(k * (1e-4 * (i + 1))) * 1e4 + rng.standard_normal(k.size) * 10)
        .astype(np.int32)
        .reshape(N2, N2)
        for i in range(8)
    }
    d["note"] = NOTE
    return d


def complex_arrays():
    rng = np.random.default_rng(3)
    k = np.arange(N1 * N1, dtype=np.float64)
    d = {
        "a%d"
        % i: (
            np.sin(k * 1e-4 * (i + 1))
            + 1j * np.cos(k * 3e-4 * (i + 1))
            + rng.standard_normal(k.size) * 1e-3
        ).reshape(N1, N1)
        for i in range(4)
    }
    d["note"] = NOTE
    return d


def many_small():
    rng = np.random.default_rng(4)
    d = {"v%05d" % i: rng.random(100) for i in range(NS)}
    d["note"] = NOTE
    return d


def table(n=NT):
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
# paths in Python documents ("$.a.b[2]")
# ----------------------------------------------------------------------


def steps(path):
    return [int(i) if i else n for n, i in re.findall(r"\.([A-Za-z_]\w*)|\[(\d+)\]", path[1:])]


def get_at(doc, path):
    for s in steps(path):
        doc = doc[s]
    return doc


def set_at(doc, path, v):
    s = steps(path)
    get_at(doc, "$" + "".join(".%s" % x if isinstance(x, str) else "[%d]" % x for x in s[:-1]))[
        s[-1]
    ] = v


def pointer(path):
    return "/" + "/".join(str(x) for x in steps(path))


def edited(v):
    """v with its first string changed (same length): the kind of edit an update makes"""
    v = copy.deepcopy(v)

    def walk(x):
        if isinstance(x, dict):
            for k in x:
                if isinstance(x[k], str) and x[k]:
                    x[k] = x[k][:-1] + ("X" if x[k][-1] != "X" else "Y")
                    return True
                if walk(x[k]):
                    return True
        elif isinstance(x, list):
            for k in range(len(x)):
                if isinstance(x[k], str) and x[k]:
                    x[k] = x[k][:-1] + ("X" if x[k][-1] != "X" else "Y")
                    return True
                if walk(x[k]):
                    return True
        return False

    def number(x):  # no text: the first number changed
        if isinstance(x, (dict, list)):
            for k in x if isinstance(x, dict) else range(len(x)):
                if isinstance(x[k], bool):
                    continue
                if isinstance(x[k], (int, float)):
                    x[k] = x[k] + 1
                    return True
                if number(x[k]):
                    return True
        return False

    if isinstance(v, str):
        return v[:-1] + "X"
    if isinstance(v, (int, float)):
        return v + 1
    if not walk(v):
        number(v)
    return v


def first_path(doc, path="$", depth=0):
    """A value a few levels down that a reader would want alone: the middle item of the first long list"""
    name = re.compile(r"^[A-Za-z_]\w*$")
    if isinstance(doc, list):
        if len(doc) > 2 or depth >= 4 or not doc or not isinstance(doc[0], (list, dict)):
            return "%s[%d]" % (path, len(doc) // 2)
        return first_path(doc[0], path + "[0]", depth + 1)
    big = [
        (len(json.dumps(v)), k)
        for k, v in doc.items()
        if name.match(k) and isinstance(v, (list, dict)) and v
    ]
    if big:  # into the biggest member
        k = max(big)[1]
        return first_path(doc[k], "%s.%s" % (path, k), depth + 1)
    return "%s.%s" % (path, next(iter(doc)))


# ----------------------------------------------------------------------
# engines: save(p, d), load(p), read(p, key), update(p, key, v); kinds: the payloads they hold
# ----------------------------------------------------------------------


class Engine:
    family = ""
    ext = ""
    kinds = ()
    why = {}  # kind -> why it is not available

    def read(self, p, key):
        raise NotAvailable("no partial read: the whole file is parsed")

    def update(self, p, key, v):
        raise NotAvailable("no update: the whole file is written again")


class Jdai(Engine):
    family = "jdai"

    def __init__(
        self,
        name,
        ext="pmat",
        compression=None,
        shuffle=0,
        view=False,
        kinds=("arrays", "small", "table"),
    ):
        self.name, self.ext, self.zip, self.shuffle, self.view, self.kinds = (
            name,
            ext,
            compression,
            shuffle,
            view,
            kinds,
        )

    def save(self, p, d):
        jdai.save(d, p, compression=self.zip, compress_min=0, shuffle=self.shuffle)

    def load(self, p):
        return jdai.load(p, view=self.view)

    def read(self, p, key):
        return jdai.load(p, keys=key, view=self.view)

    def update(self, p, key, v):
        jdai.update(p, key, v, compression=self.zip, compress_min=0, shuffle=self.shuffle)


class JdaiDoc(Jdai):
    def __init__(self, name, ext):
        Jdai.__init__(self, name, ext, kinds=("tree",))

    def save(self, p, d):
        jdai.save(d, p)

    def load(self, p):
        return jdai.load(p)

    def update(self, p, key, v):
        if self.ext == "msgpack":
            raise NotAvailable("no JSON-Mmap table in MessagePack: the whole file is written again")
        jdai.update(p, key, v)


class Npz(Engine):
    family = "npz"
    kinds = ("arrays", "small", "table")
    why = {"tree": "no nested lists and objects"}

    def __init__(self, name, compressed):
        self.name, self.zip, self.ext = name, compressed, "npz"

    def save(self, p, d):
        d = {k: np.array(v) if isinstance(v, (str, list)) else v for k, v in d.items()}
        (np.savez_compressed if self.zip else np.savez)(p, **d)

    @staticmethod
    def value(a):
        return (
            str(a)
            if a.dtype.kind == "U" and a.ndim == 0
            else a.tolist()
            if a.dtype.kind == "U"
            else a
        )

    def load(self, p):
        with np.load(p) as z:
            return {k: self.value(z[k]) for k in z.files}

    def read(self, p, key):
        with np.load(p) as z:  # npz reads one member alone
            return self.value(z[key])


class H5(Engine):
    family = "hdf5"
    ext = "h5"
    kinds = ("arrays", "small", "table")
    why = {"tree": "no nested lists and objects (no mapping in h5py)"}

    def __init__(self, name, filt=None):
        self.name, self.filt = name, filt

    def opts(self):
        if self.filt is None:
            return {}
        if self.filt == "gzip":
            return {"compression": "gzip"}
        if self.filt == "lz4":
            return dict(hdf5plugin.LZ4())
        if self.filt == "zstd":
            return dict(hdf5plugin.Zstd())
        if self.filt == "blosc2_zstd":
            return dict(
                hdf5plugin.Blosc2(cname="zstd", clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE)
            )
        if self.filt == "blosc2_lz4":
            return dict(hdf5plugin.Blosc2(cname="lz4", clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE))
        raise ValueError(self.filt)

    @staticmethod
    def chunks(v):
        """about 4 MiB: whole rows (the first axis cut), or the whole array when smaller"""
        if v.ndim == 0 or v.nbytes <= (4 << 20):
            return v.shape if v.ndim else None
        row = v.nbytes // v.shape[0]
        return (max(1, (4 << 20) // row),) + v.shape[1:]

    def save(self, p, d):
        o = self.opts()
        with h5py.File(p, "w") as h:
            for k, v in d.items():
                if isinstance(v, str):
                    h.attrs[k] = v
                elif isinstance(v, list):  # variable-length text: the plugin filters cannot take it
                    h.create_dataset(
                        k,
                        data=np.array(v, dtype=h5py.string_dtype()),
                        **(o if self.filt == "gzip" else {}),
                    )
                elif o:
                    h.create_dataset(k, data=v, chunks=self.chunks(v), **o)
                else:
                    h.create_dataset(k, data=v)  # contiguous: not chunked

    @staticmethod
    def value(ds):
        return ds.asstr()[()].tolist() if h5py.check_string_dtype(ds.dtype) else ds[()]

    def load(self, p):
        with h5py.File(p, "r") as h:
            out = {k: self.value(h[k]) for k in h.keys()}
            out.update(dict(h.attrs))
        return out

    def read(self, p, key):
        with h5py.File(p, "r") as h:
            return h.attrs[key] if key in h.attrs else self.value(h[key])

    def update(self, p, key, v):
        with h5py.File(p, "r+") as h:
            if isinstance(v, str):
                h.attrs[key] = v
            else:
                h[key][...] = v  # in place, chunk by chunk


class Arrow(Engine):
    family = "arrow"
    kinds = ("arrays", "small", "table")
    why = {"complex": "no complex numbers", "tree": "no nested documents of mixed types"}

    def __init__(self, name, codec="uncompressed", parquet=False, text="list"):
        self.name, self.codec, self.parquet, self.text = name, codec, parquet, text
        if text != "list":  # the text columns as numpy object arrays: tables only
            self.kinds = ("table",)
        self.family = "parquet" if parquet else "arrow"
        self.ext = "parquet" if parquet else "arrow"

    @staticmethod
    def to_table(d):
        meta, cols = {}, {}
        for k, v in d.items():
            if isinstance(v, str):
                meta[k] = v
            elif isinstance(v, list):
                cols[k] = pa.array(v).dictionary_encode() if k == "cat" else pa.array(v)
            else:
                if np.iscomplexobj(v):
                    raise NotAvailable("no complex numbers")
                meta["shape:" + k] = ",".join(map(str, v.shape))
                cols[k] = v.ravel()
        return pa.table(cols).replace_schema_metadata(meta)

    @staticmethod
    def column(t, name):
        meta = t.schema.metadata or {}
        c = t.column(name)
        if pa.types.is_string(c.type) or pa.types.is_dictionary(c.type):
            return c.to_pylist()  # as jdai returns them: a list of str
        a = c.to_numpy()  # zero-copy for a single chunk without nulls
        shape = meta.get(("shape:" + name).encode())
        return a.reshape([int(s) for s in shape.decode().split(",")]) if shape else a

    def read_table(self, p, columns=None):
        if self.parquet:
            return pq.read_table(p, columns=columns)
        return feather.read_table(
            p, columns=columns, memory_map=True
        )  # Arrow's best: mapped, zero-copy

    def save(self, p, d):
        t = self.to_table(d)
        if self.parquet:
            # floats byte-split (Parquet's shuffle) and without a dictionary (noisy values never
            # repeat); integers and text with Parquet's default dictionary (smooth integers repeat)
            flt = [f.name for f in t.schema if pa.types.is_floating(f.type)]
            rest = [f.name for f in t.schema if f.name not in flt]
            pq.write_table(
                t,
                p,
                compression=self.codec,
                use_dictionary=rest or False,
                use_byte_stream_split=flt or False,
            )
        else:
            # one record batch: columns read back zero-copy (64K-row batches are stitched with a copy)
            feather.write_feather(t, p, compression=self.codec, chunksize=max(1, t.num_rows))

    def col(self, t, n):
        c = t.column(n)
        if self.text != "list" and (pa.types.is_string(c.type) or pa.types.is_dictionary(c.type)):
            return c.to_numpy()  # numpy object array (a dictionary column decoded)
        return self.column(t, n)

    def load(self, p):
        t = self.read_table(p)
        out = {n: self.col(t, n) for n in t.column_names}
        out.update(
            {
                k.decode(): v.decode()
                for k, v in (t.schema.metadata or {}).items()
                if not k.startswith(b"shape:")
            }
        )
        return out

    def read(self, p, key):
        if key == "note":
            schema = (
                pq.read_schema(p) if self.parquet else pa.ipc.open_file(pa.memory_map(p)).schema
            )
            return schema.metadata[key.encode()].decode()
        return self.col(self.read_table(p, columns=[key]), key)


class Blosc2(Engine):
    """Blosc2 itself: a DictStore (.b2z, one file) of NDArrays, 8 threads, byte shuffle"""

    family = "blosc2"
    ext = "b2z"
    kinds = ("arrays", "small")
    why = {"table": "no text columns", "tree": "no nested lists and objects"}

    def __init__(self, name, codec):
        self.name, self.codec = name, codec

    def cparams(self):
        return blosc2.CParams(
            codec=getattr(blosc2.Codec, self.codec.upper()),
            clevel=5,
            filters=[blosc2.Filter.SHUFFLE],
            nthreads=8,
        )

    @staticmethod
    def dparams():
        return blosc2.DParams(nthreads=8)

    @staticmethod
    def value(x):
        a = x[()] if x.ndim == 0 else x[:]
        return (
            a.tobytes().decode()
            if a.dtype == np.uint8
            and a.ndim == 1
            and getattr(x, "vlmeta", None) is not None
            and "text" in x.vlmeta
            else a
        )

    def save(self, p, d):
        if os.path.exists(p):
            os.remove(p)
        with blosc2.DictStore(p, mode="w", cparams=self.cparams()) as s:
            for k, v in d.items():
                if isinstance(v, str):  # text as its bytes, marked
                    a = blosc2.asarray(
                        np.frombuffer(v.encode(), dtype=np.uint8), cparams=self.cparams()
                    )
                    a.vlmeta["text"] = 1
                    s["/" + k] = a
                else:
                    s["/" + k] = v

    def load(self, p):
        with blosc2.DictStore(p, mode="r", dparams=self.dparams()) as s:
            return {k.lstrip("/"): self.value(s[k]) for k in s.keys()}

    def read(self, p, key):
        with blosc2.DictStore(p, mode="r", dparams=self.dparams()) as s:
            return self.value(s["/" + key])


class Blosc2Files(Blosc2):
    """Blosc2 at its fastest: a folder with one .b2nd file per array, memory-mapped when read, level 1"""

    ext = "b2nd.d"
    kinds = ("arrays",)
    why = dict(Blosc2.why, small="a file for each of the small arrays")

    def cparams(self):
        c = Blosc2.cparams(self)
        c.clevel = 1
        return c

    def put(self, p, k, v):
        text = isinstance(v, str)
        a = np.frombuffer(v.encode(), dtype=np.uint8) if text else v
        a = blosc2.asarray(
            a, urlpath=os.path.join(p, k + ".b2nd"), mode="w", cparams=self.cparams()
        )
        if text:
            a.vlmeta["text"] = 1

    def save(self, p, d):
        os.makedirs(p, exist_ok=True)
        for k, v in d.items():
            self.put(p, k, v)

    def load(self, p):
        return {f[:-5]: self.read(p, f[:-5]) for f in os.listdir(p)}

    def read(self, p, key):
        return self.value(
            blosc2.open(
                os.path.join(p, key + ".b2nd"), mode="r", mmap_mode="r", dparams=self.dparams()
            )
        )

    def update(self, p, key, v):  # the array's own file, written again
        self.put(p, key, v)


class Packed(Engine):
    """MessagePack, arrays as raw bytes with their type and shape (as msgpack-numpy does)"""

    family = "msgpack"
    ext = "msgpack"
    kinds = ("arrays", "small", "table", "tree")

    def __init__(self, name, lib):
        self.name, self.lib = name, lib

    @staticmethod
    def enc(d):
        if isinstance(d, dict) and any(isinstance(v, np.ndarray) for v in d.values()):
            return {
                k: {
                    "nd": str(v.dtype),
                    "shape": list(v.shape),
                    "data": np.ascontiguousarray(v).tobytes(),
                }
                if isinstance(v, np.ndarray)
                else v
                for k, v in d.items()
            }
        return d

    @staticmethod
    def dec(d):
        if isinstance(d, dict):
            return {
                k: np.frombuffer(v["data"], dtype=v["nd"]).reshape(v["shape"])
                if isinstance(v, dict) and "nd" in v and "data" in v
                else v
                for k, v in d.items()
            }
        return d

    def pack(self, d):
        if self.lib == "msgpack":
            return msgpack.packb(d)
        if self.lib == "ormsgpack":
            return ormsgpack.packb(d)
        return msgspec.msgpack.encode(d)

    def unpack(self, b):
        if self.lib == "msgpack":
            return msgpack.unpackb(b)
        if self.lib == "ormsgpack":
            return ormsgpack.unpackb(b)
        return msgspec.msgpack.decode(b)

    def save(self, p, d):
        with open(p, "wb") as f:
            f.write(self.pack(self.enc(d)))

    def load(self, p):
        with open(p, "rb") as f:
            return self.dec(self.unpack(f.read()))


class Json(Engine):
    family = "json"
    ext = "json"
    kinds = ("tree",)
    why = {
        k: "no binary arrays (text numbers only)" for k in ("arrays", "small", "table", "complex")
    }

    def __init__(self, name):
        self.name = name

    def save(self, p, d):
        if self.name == "simdjson":
            raise NotAvailable("no writer (pysimdjson only parses)")
        if self.name == "orjson":
            b = orjson.dumps(d)
        elif self.name == "msgspec":
            b = msgspec.json.encode(d)
        else:
            b = json.dumps(d, separators=(",", ":")).encode()
        with open(p, "wb") as f:
            f.write(b)

    def load(self, p):
        with open(p, "rb") as f:
            b = f.read()
        if self.name == "orjson":
            return orjson.loads(b)
        if self.name == "msgspec":
            return msgspec.json.decode(b)
        if self.name == "simdjson":
            return simdjson.loads(b)
        return json.loads(b)

    def read(self, p, key):
        if self.name != "simdjson":
            raise NotAvailable("no partial read: the whole file is parsed")
        with open(p, "rb") as f:
            b = f.read()
        v = simdjson.Parser().parse(b).at_pointer(pointer(key))  # lazy: only this value made
        return (
            v.as_dict()
            if isinstance(v, simdjson.Object)
            else v.as_list()
            if isinstance(v, simdjson.Array)
            else v
        )


class OrjsonNumpy(Engine):
    """orjson's numpy support: arrays written as JSON numbers, read back as lists, made arrays again"""

    family = "json"
    ext = "json"
    kinds = ("arrays", "small", "table")
    why = {"complex": "no complex numbers"}
    name = "orjson_numpy"

    def save(self, p, d):
        if any(isinstance(v, np.ndarray) and np.iscomplexobj(v) for v in d.values()):
            raise NotAvailable("no complex numbers")
        with open(p, "wb") as f:
            f.write(orjson.dumps(d, option=orjson.OPT_SERIALIZE_NUMPY))

    def load(self, p):
        with open(p, "rb") as f:
            d = orjson.loads(f.read())
        return {
            k: np.array(v) if isinstance(v, list) and v and not isinstance(v[0], str) else v
            for k, v in d.items()
        }


class Bjdata(Engine):
    family = "bjdata"
    ext = "bjd"
    kinds = ("arrays", "small", "table", "tree")

    name = "bjdata"

    def save(self, p, d):
        with open(p, "wb") as f:
            f.write(bjdata.dumpb(d))

    def load(self, p):
        with open(p, "rb") as f:
            return bjdata.loadb(f.read())


def engines():
    e = [
        Jdai("jdai_pmat"),
        Jdai("jdai_pmat_view", view=True),
        Jdai("jdai_pmat_lz4", compression="lz4"),
        Jdai("jdai_pmat_lz4_shuffle", compression="lz4", shuffle=-1),
        Jdai("jdai_pmat_zstd", compression="zstd"),
        Jdai("jdai_pmat_zstd_shuffle", compression="zstd", shuffle=-1),
        Jdai("jdai_pmat_zlib", compression="zlib"),
        Jdai("jdai_pmat_zlib_shuffle", compression="zlib", shuffle=-1),
        Jdai("jdai_jmat_zstd_shuffle", ext="jmat", compression="zstd", shuffle=-1),
        JdaiDoc("jdai_pmat", "pmat"),
        JdaiDoc("jdai_jmat", "jmat"),
        JdaiDoc("jdai_msgpack", "msgpack"),
        Npz("npz", False),
        Npz("npz_compressed", True),
    ]
    if h5py:
        e += [H5("hdf5"), H5("hdf5_gzip", "gzip")]
        if hdf5plugin:
            e += [
                H5("hdf5_lz4", "lz4"),
                H5("hdf5_zstd", "zstd"),
                H5("hdf5_blosc2_lz4", "blosc2_lz4"),
                H5("hdf5_blosc2_zstd", "blosc2_zstd"),
            ]
    if pa:
        e += [
            Arrow("arrow_ipc"),
            Arrow("arrow_ipc_lz4", "lz4"),
            Arrow("arrow_ipc_zstd", "zstd"),
            Arrow("parquet_snappy", "snappy", True),
            Arrow("parquet_zstd", "zstd", True),
            Arrow("arrow_ipc_zstd_np", "zstd", text="numpy"),
            Arrow("parquet_zstd_np", "zstd", True, text="numpy"),
        ]
    if blosc2:
        blosc2.set_nthreads(8)
        e += [
            Blosc2("blosc2_lz4", "lz4"),
            Blosc2("blosc2_zstd", "zstd"),
            Blosc2Files("blosc2_lz4_files", "lz4"),
            Blosc2Files("blosc2_zstd_files", "zstd"),
        ]
    for lib, m in (("msgpack", msgpack), ("ormsgpack", ormsgpack), ("msgspec", msgspec)):
        if m:
            e.append(Packed(lib + "_msgpack" if lib != "msgpack" else "msgpack", lib))
    if orjson:
        e.append(OrjsonNumpy())
    for name, m in (
        ("orjson", orjson),
        ("msgspec", msgspec),
        ("simdjson", simdjson),
        ("json", json),
    ):
        if m:
            j = Json(name)
            j.name = name
            e.append(j)
    if bjdata:
        e.append(Bjdata())
    return e


# ----------------------------------------------------------------------
# the runs
# ----------------------------------------------------------------------


def partial(eng):
    """Whether the format reads one value without parsing the whole file"""
    return (
        isinstance(eng, (Npz, H5, Arrow, Blosc2))
        or (isinstance(eng, Jdai) and eng.ext != "msgpack")
        or eng.name == "simdjson"
    )


def in_place(eng):
    return isinstance(eng, (H5, Blosc2Files)) or (isinstance(eng, Jdai) and eng.ext != "msgpack")


def file_size(p):
    """Bytes of a file, or of the files in a folder (one file per array)"""
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))
    return os.path.getsize(p)


def discard(p):
    if os.path.isdir(p):
        shutil.rmtree(p)
    elif os.path.exists(p):
        os.remove(p)


def report(payload, eng, op, t, path, status=""):
    if t is not None and not status:
        if op.startswith("read") and not partial(eng):
            status = "whole file parsed"
        elif op.startswith("update") and not in_place(eng):
            status = "whole file written again"
    size = file_size(path) if path and os.path.exists(path) else 0
    print(
        "%s,%s,%s,%s,%s,%d,%s"
        % (
            payload,
            eng.family,
            eng.name,
            op,
            "%.6f" % t if t is not None else "",
            size,
            status.replace(",", ";"),
        ),
        flush=True,
    )


def total(d):
    """Use the arrays: every element read (a view's pages come in now)"""
    s = 0.0
    for v in d.values() if isinstance(d, dict) else [d]:
        if isinstance(v, np.ndarray) and v.dtype.kind in "fciub":
            s += float(np.abs(v).sum()) if v.dtype.kind == "c" else float(v.sum())
    return s


def same(a, b):
    if isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a).reshape(b.shape), b)
    return a == b


def timed(payload, eng, op, f, path):
    try:
        t, out = best(f)
        report(payload, eng, op, t, path)
        return out
    except NotAvailable as e:
        report(payload, eng, op, None, path, "n/a: %s" % e)
    except Exception as e:
        report(
            payload,
            eng,
            op,
            None,
            path,
            "error: %s" % str(e).splitlines()[0][:100] if str(e) else "error: " + type(e).__name__,
        )
    return None


def run(payload, kind, data, one, newone):
    for eng in engines():
        if not re.search(ENGINES, eng.name):
            continue
        if (
            eng.family == "jdai"
            and kind not in eng.kinds
            and not (kind == "complex" and "arrays" in eng.kinds)
        ):
            continue  # jdai's engines for the other kinds of data
        if kind not in eng.kinds and not (kind == "complex" and "arrays" in eng.kinds):
            reason = (
                eng.why.get(kind)
                or eng.why.get("arrays" if kind == "complex" else kind)
                or "not this kind of data"
            )
            report(payload, eng, "save", None, None, "n/a: " + reason)
            continue
        if kind == "complex" and eng.family in ("arrow", "parquet", "bjdata"):
            report(payload, eng, "save", None, None, "n/a: no complex numbers")
            continue
        p = os.path.join(folder, "best_%s_%s.%s" % (payload, eng.name, eng.ext))
        try:
            t, _ = best(lambda: eng.save(p, data))
            report(payload, eng, "save", t, p)
        except NotAvailable as e:
            if eng.name != "simdjson":
                report(payload, eng, "save", None, None, "n/a: %s" % e)
                continue
            if True:  # a parser without a writer: the file from the json module
                with open(p, "wb") as f:
                    f.write(json.dumps(data, separators=(",", ":")).encode())
            report(payload, eng, "save", None, p, "n/a: %s" % e)
        except Exception as e:
            report(payload, eng, "save", None, None, "error: %s" % str(e).splitlines()[0][:100])
            continue
        try:
            if not same(
                fetch(eng, p, one, kind), data[one] if kind != "tree" else get_at(data, one)
            ):
                report(payload, eng, "check", None, p, "error: read back differs")
                continue
        except Exception as e:
            report(payload, eng, "check", None, p, "error: %s" % str(e).splitlines()[0][:100])
            continue

        arrays = kind != "tree"
        timed(payload, eng, "load_all", lambda: eng.load(p), p)
        if arrays and kind != "table":
            timed(payload, eng, "load_all+use", lambda: total(eng.load(p)), p)
        if kind == "tree":

            def read_doc():
                try:
                    return eng.read(p, one)
                except NotAvailable:
                    return get_at(eng.load(p), one)  # the whole file parsed, then the value taken

            timed(payload, eng, "read_one", read_doc, p)
        else:

            def read_any():
                try:
                    return eng.read(p, one)
                except NotAvailable:
                    return eng.load(p)[one]  # no partial read: all of it

            timed(payload, eng, "read_one", read_any, p)
            if kind != "table":
                timed(payload, eng, "read_one+use", lambda: total(read_any()), p)
            if "note" in data:
                timed(payload, eng, "read_small", lambda: fetch(eng, p, "note", kind), p)
            if kind == "table":
                timed(payload, eng, "read_one_text", lambda: read_text(eng, p), p)

        done = []

        def update(key, v):
            def f():
                try:
                    eng.update(p, key, v)
                except NotAvailable:
                    rewrite(eng, p, key, v, kind)
                done.append(key)

            return f

        timed(payload, eng, "update_one", update(one, newone), p)
        if one not in done:  # no update at all (a parser without a writer)
            discard(p)
            continue
        if "note" in data and kind != "tree":
            timed(payload, eng, "update_small", update("note", "changed!"), p)
        try:
            back = fetch(eng, p, one, kind)
        except Exception:
            back = None
        if back is None or not same(back, newone):
            report(
                payload,
                eng,
                "check_update",
                None,
                p,
                "error: the updated value reads back different",
            )
        back = None
        gc.collect()
        discard(p)


def fetch(eng, p, key, kind):
    """One value, by a partial read where the format has one, else from the whole file"""
    try:
        return eng.read(p, key)
    except NotAvailable:
        d = eng.load(p)
        return get_at(d, key) if kind == "tree" else d[key]


def read_text(eng, p):
    try:
        return eng.read(p, "name")
    except NotAvailable:
        return eng.load(p)["name"]


def rewrite(eng, p, key, v, kind):
    """No update: the file read, changed and written again"""
    if eng.family == "json" and eng.name == "simdjson":
        raise NotAvailable("no writer")
    d = eng.load(p)
    if kind == "tree":
        set_at(d, key, v)
    else:
        d = dict(d)
        d[key] = v
    if isinstance(eng, Arrow) and not eng.parquet:
        d = {
            k: (np.array(x) if isinstance(x, np.ndarray) else x) for k, x in d.items()
        }  # off the mapped file
    eng.save(p, d)


print(
    "# jdai %s (%d threads); %s; best of %d, files in %s"
    % (
        jdai.__version__,
        jdai.threads(),
        ", ".join(
            "%s %s" % (m.__name__, getattr(m, "__version__", "?"))
            for m in (
                np,
                h5py,
                hdf5plugin,
                blosc2,
                pa,
                orjson,
                msgpack,
                ormsgpack,
                msgspec,
                simdjson,
                bjdata,
            )
            if m
        ),
        repeats,
        folder,
    )
)
print("payload,family,engine,operation,seconds,bytes,status")
if pa:
    try:
        feather.write_feather(pa.table({"w": np.arange(3)}), os.path.join(folder, "warmup.arrow"))
        os.remove(os.path.join(folder, "warmup.arrow"))
    except Exception:
        pass

for name, kind, make in (
    ("float_arrays", "arrays", float_arrays),
    ("regular_arrays", "arrays", regular_arrays),
    ("int_arrays", "arrays", int_arrays),
    ("complex_arrays", "complex", complex_arrays),
    ("many_small", "small", many_small),
    ("table", "table", table),
):
    if PAYLOADS and name not in PAYLOADS:
        continue
    d = make()
    one = "a3" if kind in ("arrays", "complex") else "v%05d" % (NS // 2) if kind == "small" else "x"
    new = d[one] * 2 if one != "x" else d["x"][::-1].copy()
    run(name, kind, d, one, new)
    d = None
    gc.collect()

for path in documents:
    with open(path, "rb") as f:
        doc = json.loads(f.read())
    one = first_path(doc)
    print("# %s: %s" % (os.path.basename(path).split(".")[0], one), flush=True)
    run(os.path.basename(path).split(".")[0], "tree", doc, one, edited(get_at(doc, one)))

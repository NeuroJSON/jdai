"""Reading a 3-D volume stored in chunks: jdai (.pmat, JData N-D tiles) against Blosc2 NDim (.b2nd)
and HDF5 (chunked datasets), the same tile shapes and codecs on each; and Blosc2 as it is fastest,
the whole volume one chunk of 32^3 blocks (only the blocks a region meets are decompressed).

The volume is the colin27 T1 atlas (181 x 217 x 181 float32) read from its .bnii file. Each engine
saves it, then reads it back from a fresh open of the file: the whole volume, single slices across
each axis, single lines along each axis, a 32^3 block and one voxel. jdai reads a region with
jdai.load_region (the member found through the file's JSON-Mmap table, only the tiles the region meets
decompressed); Blosc2 with blosc2.open(mmap_mode='r')[region]; HDF5 with h5py's dataset[region].
Times are the best of several runs, files in /dev/shm (page cache); every result is checked against
the numpy array.

Usage: bench_volume.py path/to/colin27_t1_tal_lin_clean.bnii [out.csv]
       bench_volume.py synthetic [out.csv]

"synthetic" stands in a smooth random float32 field of the same shape (seeded: the same on every
machine) for the atlas, where the .bnii file is not at hand (CI, bench/compare.sh). Environment:
JDAI_BENCH_THREADS (default: the cores, at most 8), JDAI_BENCH_REPEAT (default 7), JDAI_BENCH_DIR (the
folder for the files, default /dev/shm/jdaibench_$USER/vol).
"""
import contextlib
import os
import sys
import time

import numpy as np

import jdai

try:
    import blosc2
except ImportError:
    blosc2 = None

try:
    import h5py
    import hdf5plugin
except ImportError:
    h5py = None


@contextlib.contextmanager
def plugin_threads():
    """Blosc2 inside HDF5 on one thread: HDF5 runs the filter once per 32^3 chunk (128 KiB), and starting
    threads for each chunk costs more than it saves (whole volume: 127 ms on 8 threads, 14 ms on one).
    Only while HDF5 runs: the variable overrides the threads Blosc2 itself is given, too"""
    old = os.environ.get("BLOSC_NTHREADS")
    os.environ["BLOSC_NTHREADS"] = "1"
    try:
        yield
    finally:
        if old is None:
            del os.environ["BLOSC_NTHREADS"]
        else:
            os.environ["BLOSC_NTHREADS"] = old


THREADS = int(os.environ.get("JDAI_BENCH_THREADS", min(8, os.cpu_count() or 1)))
DIR = os.environ.get("JDAI_BENCH_DIR", "/dev/shm/jdaibench_" + os.environ.get("USER", "u") + "/vol")
REPEAT = int(os.environ.get("JDAI_BENCH_REPEAT", "7"))


def best(fn, n=REPEAT):
    t = float("inf")
    r = None
    for _ in range(n):
        a = time.perf_counter()
        r = fn()
        t = min(t, time.perf_counter() - a)
    return t, r


def synthetic(shape=(181, 217, 181)):
    """a smooth field plus a little noise, about as compressible as the atlas (float32, 28 MB)"""
    rng = np.random.default_rng(27)
    v = rng.standard_normal(shape).astype(np.float32)
    for ax in range(3):  # a box blur of width 9 along each axis
        c = np.cumsum(v, axis=ax, dtype=np.float64)
        n = shape[ax]
        hi = np.take(c, np.minimum(np.arange(n) + 4, n - 1), axis=ax)
        lo = np.take(c, np.arange(n) - 5, axis=ax)
        lo[(slice(None),) * ax + (slice(0, 5),)] = 0
        v = ((hi - lo) / 9).astype(np.float32)
    v = np.round(v * 1000) / 10  # quantised like scanner intensities
    return np.ascontiguousarray(np.clip(v, 0, None), dtype=np.float32)


def regions(shape):
    x, y, z = (s // 2 for s in shape)
    return [
        ("whole", (slice(None),)),
        ("slice axis 0", (x,)),
        ("slice axis 1", (slice(None), y)),
        ("slice axis 2", (slice(None), slice(None), z)),
        ("line axis 0", (slice(None), y, z)),
        ("line axis 1", (x, slice(None), z)),
        ("line axis 2", (x, y)),
        ("block 32^3", (slice(x - 16, x + 16), slice(y - 16, y + 16), slice(z - 16, z + 16))),
        ("voxel", (x, y, z)),
    ]


def UPDATES(shape):
    x, y, z = (s // 2 for s in shape)
    return [
        ("slice axis 0", (x,)),
        ("line axis 2", (x, y)),
        ("block 32^3", (slice(x - 16, x + 16), slice(y - 16, y + 16), slice(z - 16, z + 16))),
        ("voxel", (x, y, z)),
        ("whole, 1 voxel changed", (slice(None),)),
    ]


class Jdai:
    family = "jdai"

    def __init__(self, codec, tiles, extra=None):
        self.codec, self.tiles = codec, tiles
        self.chunks = False if tiles is None else dict({"shape": list(tiles)}, **(extra or {}))
        self.name = "jdai %s %s%s" % (
            codec,
            "x".join(map(str, tiles)) if tiles else "one stream",
            " +index+slack+const" if extra else "",
        )
        self.path = os.path.join(
            DIR,
            "v_%s_%s%s.pmat"
            % (codec, "x".join(map(str, tiles)) if tiles else "flat", "_x" if extra else ""),
        )

    def save(self, v):
        jdai.save(
            {"img": v},
            self.path,
            compression=self.codec,
            shuffle=-1,
            compress_min=0,
            chunks=self.chunks,
        )

    def read(self, r):
        if r == (slice(None),):
            return jdai.load(self.path, keys="img")
        return jdai.load_region(self.path, "img", r)

    def write(self, r, val):
        if r == (slice(None),):
            jdai.update(
                self.path,
                "img",
                val,
                compression=self.codec,
                shuffle=-1,
                compress_min=0,
                chunks=self.chunks,
            )
            return None
        return jdai.update_region(
            self.path, "img", r, val, constants=bool(self.chunks and self.chunks.get("constants"))
        )


class Blosc2:
    family = "blosc2"

    def __init__(self, codec, tiles, clevel, blocks=None):
        self.codec, self.tiles, self.clevel, self.blocks = codec, tiles, clevel, blocks
        t = "x".join(map(str, blocks)) + " blocks" if blocks else "x".join(map(str, tiles))
        self.name = "blosc2 %s%d %s" % (codec, clevel, t)
        self.path = os.path.join(DIR, "v_%s%d_%s.b2nd" % (codec, clevel, t.replace(" ", "_")))

    def save(self, v):
        if os.path.exists(self.path):
            os.replace(self.path, self.path + ".old")
        cp = {
            "codec": getattr(blosc2.Codec, self.codec.upper()),
            "clevel": self.clevel,
            "filters": [blosc2.Filter.SHUFFLE],
            "nthreads": THREADS,
        }
        blosc2.asarray(
            v, chunks=self.tiles, blocks=self.blocks, urlpath=self.path, mode="w", cparams=cp
        )

    def read(self, r):
        a = blosc2.open(self.path, mode="r", mmap_mode="r", dparams={"nthreads": THREADS})
        return a[r]

    def write(self, r, val):
        a = blosc2.open(
            self.path, mode="a"
        )  # (cparams here make set_slice fail; threads set globally)
        a[r] = val
        return None


class H5:
    family = "hdf5"

    def __init__(self, codec, tiles):
        self.codec, self.tiles = codec, tiles
        self.name = "hdf5 %s %s" % (
            {"zlib": "gzip", "blosc2_zstd": "blosc2 zstd"}.get(codec, codec),
            "x".join(map(str, tiles)),
        )
        self.path = os.path.join(DIR, "v_%s_%s.h5" % (codec, "x".join(map(str, tiles))))

    def save(self, v):
        # zlib: HDF5's built-in gzip filter (deflate, the same stream as zlib's), level 4 as h5py's default;
        # blosc2_zstd: the Blosc2 filter (zstd, level 5, its own byte shuffle, threads) in each chunk
        if self.codec == "blosc2_zstd":
            f, shuffle = (
                dict(hdf5plugin.Blosc2(cname="zstd", clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE)),
                False,
            )
        else:
            f = (
                {"compression": "gzip"}
                if self.codec == "zlib"
                else hdf5plugin.Zstd()
                if self.codec == "zstd"
                else hdf5plugin.LZ4()
            )
            shuffle = True
        with plugin_threads(), h5py.File(self.path, "w") as h:
            h.create_dataset("img", data=v, chunks=self.tiles, shuffle=shuffle, **f)

    def read(self, r):
        with plugin_threads(), h5py.File(self.path, "r") as h:
            return h["img"][r]

    def write(self, r, val):
        with plugin_threads(), h5py.File(self.path, "r+") as h:
            h["img"][r] = val
        return None


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    os.makedirs(DIR, exist_ok=True)
    jdai.set_threads(THREADS)
    if blosc2:
        blosc2.set_nthreads(THREADS)
    if src == "synthetic":
        v = synthetic()
    else:
        v = np.ascontiguousarray(jdai.load(src)["NIFTIData"])
    engines = [Jdai("zstd", None)]
    for tiles in ((32, 32, 32), (64, 64, 64)):
        for codec in (
            "zstd",
            "lz4",
            "zlib",
        ):  # zlib: jdai's block-parallel zlibmt, the most portable codec
            engines.append(Jdai(codec, tiles))
            engines.append(Jdai(codec, tiles, {"index": True, "slack": 16, "constants": True}))
            if blosc2:
                engines.append(Blosc2(codec, tiles, 5))
                if codec == "zstd":
                    engines.append(Blosc2(codec, tiles, 1))
            if h5py:
                engines.append(H5(codec, tiles))
        if h5py:
            engines.append(H5("blosc2_zstd", tiles))
    if blosc2:
        for codec, clevel in (("zstd", 1), ("zstd", 5), ("lz4", 5)):
            engines.append(Blosc2(codec, v.shape, clevel, (32, 32, 32)))
    rows = []
    meta = "# volume %s %s %s (%.1f MB); jdai %s, blosc2 %s, h5py %s; %d threads; best of %d" % (
        os.path.basename(src),
        "x".join(map(str, v.shape)),
        v.dtype,
        v.nbytes / 1e6,
        jdai.__version__ if hasattr(jdai, "__version__") else "?",
        blosc2.__version__ if blosc2 else "-",
        h5py.__version__ if h5py else "-",
        THREADS,
        REPEAT,
    )
    print(meta)
    for e in engines:
        ts, _ = best(lambda: e.save(v), 3)
        size = os.path.getsize(e.path)
        rows.append((e.family, e.name, "save", ts, size))
        print("%-38s save %9.2f ms  %7.2f MB" % (e.name, ts * 1e3, size / 1e6), flush=True)
        for label, r in regions(v.shape):
            t, got = best(lambda: e.read(r))
            want = v[r]
            if np.shape(got) != want.shape or not np.array_equal(np.asarray(got), want):
                raise SystemExit("%s %s: wrong result" % (e.name, label))
            rows.append((e.family, e.name, label, t, size))
            print("%-38s %-13s %9.3f ms" % (e.name, label, t * 1e3), flush=True)
        if not hasattr(e, "write") or e.tiles is None:
            continue
        # updates: each repeat writes other values (so no engine can skip unchanged chunks), the
        # region read back and checked, the file's growth recorded
        cur = v.copy()
        for label, r in UPDATES(v.shape):
            times, inplace = [], []
            for i in range(REPEAT):
                if r == (slice(None),):
                    new = cur.copy()
                    x, y, z = (s // 2 for s in v.shape)
                    new[x, y, z] += 1.0 + i
                    val = new
                else:
                    val = (v[r] * (1.0 + 0.01 * (i + 1)) + 0.5 * (i + 1)).astype(v.dtype)
                a = time.perf_counter()
                ip = e.write(r, val)
                times.append(time.perf_counter() - a)
                inplace.append(ip)
                if r == (slice(None),):
                    cur = val
                else:
                    cur[r] = val
            got = e.read(r)
            if not np.array_equal(np.asarray(got), cur[r]):
                raise SystemExit("%s update %s: wrong result" % (e.name, label))
            grown = os.path.getsize(e.path)
            note = (
                ""
                if inplace[0] is None
                else "%d/%d in place" % (sum(bool(x) for x in inplace), len(inplace))
            )
            rows.append((e.family, e.name, "update " + label, min(times), grown))
            print(
                "%-38s update %-13s %9.3f ms  file %7.2f MB %s"
                % (e.name, label, min(times) * 1e3, grown / 1e6, note),
                flush=True,
            )
    if out:
        with open(out, "w") as f:
            f.write(meta + "\n")
            f.write("family,engine,operation,seconds,bytes\n")
            for r in rows:
                f.write("%s,%s,%s,%.6f,%d\n" % r)


if __name__ == "__main__":
    main()

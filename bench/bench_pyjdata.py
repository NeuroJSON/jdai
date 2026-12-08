"""Python: the jdai module against pyjdata (the jdata module: Python, numpy and the bjdata C extension),
the counterpart of bench_matlab.m (jsonlab with the jdai MEX file against jsonlab's .m code).

The same cases as bench_matlab.m: a big array (2048 x 2048 doubles, sin(k*1e-4)*100 + cos(k*3.7e-3))
and many small values (1000 named arrays of 100 random doubles), each saved and loaded as BJData (.bjd)
and as JSON (.json), zlib-compressed (every array: pyjdata's compressarraysize=0, jdai's compress_min=0),
as jsonlab's comparison does. Every load is checked against the data.

Usage: bench_pyjdata.py [folder] [repeats]     (pyjdata importable as jdata, e.g. PYTHONPATH=../pyjdata)
Prints CSV: case,module,format,save_s,load_s,bytes
"""
import os
import sys
import time

import numpy as np

import jdai
import jdata

folder = (
    sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/jdaibench_%s/py" % os.environ.get("USER", "u")
)
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.makedirs(folder, exist_ok=True)

n = 2048
k = np.arange(n * n, dtype=np.float64)
rng = np.random.default_rng(1)
CASES = {
    "big": {"a": (np.sin(k * 1e-4) * 100 + np.cos(k * 3.7e-3)).reshape(n, n)},
    "small": {"v%04d" % i: rng.random(100) for i in range(1, 1001)},
}

MODULES = {
    "jdai": (
        lambda d, p: jdai.save(d, p, compression="zlib", compress_min=0),
        lambda p: jdai.load(p),
    ),
    "pyjdata": (
        lambda d, p: jdata.save(d, p, compression="zlib", compressarraysize=0),
        lambda p: jdata.load(p),
    ),
}


def best(f, r):
    t = []
    for _ in range(r):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return min(t)


def same(a, b):
    if a.keys() != b.keys():
        return False
    return all(np.array_equal(np.asarray(a[x]), np.asarray(b[x])) for x in a)


print(
    "# jdai %s (%d threads), pyjdata (jdata) %s; numpy %s; best of %d, files in %s"
    % (
        getattr(jdai, "__version__", "?"),
        jdai.threads() if hasattr(jdai, "threads") else 0,
        jdata.__version__,
        np.__version__,
        repeats,
        folder,
    )
)
print("case,module,format,save_s,load_s,bytes")
for case, d in CASES.items():
    for fmt in ("bjd", "json"):
        for mod, (save, load) in MODULES.items():
            p = os.path.join(folder, "py_%s_%s.%s" % (case, mod, fmt))
            ts = best(lambda: save(d, p), repeats)
            if not same(d, load(p)):
                raise SystemExit("%s %s %s: read back differs" % (case, mod, fmt))
            tl = best(lambda: load(p), repeats)
            print(
                "%s,%s,%s,%.4f,%.4f,%d" % (case, mod, fmt, ts, tl, os.path.getsize(p)), flush=True
            )

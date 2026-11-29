#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build jdai and compare it with the other formats on this machine, in one command (bench/README.md):
#
#   sh bench/compare.sh [repeats] [--full]        (from the jdai folder; Linux or macOS)
#
# Makes a Python venv with the formats compared (numpy .npz, h5py + hdf5plugin, pyarrow: Arrow IPC
# and Parquet, blosc2, jdata: pyjdata, bjdata, orjson, msgpack), builds jdai with its Python module
# and bench_jdai, checks the build with the tests, then runs
#   bench_jdai        jdai alone in C++                                   -> cpp.csv
#   bench_python.py  jdai against the Python formats                     -> python.csv
#   bench_volume.py  a chunked 3-D volume: jdai, Blosc2 NDim, HDF5        -> volume.csv
# and with --full also bench_best.py (every format at its best; 256 MiB payloads, several GB of
# memory and tens of minutes)                                           -> best.csv
# and writes summary.md (bench/summarize.py) next to them.
#
# Environment (all optional):
#   OUT     results folder            (default bench/results/<date>-<host>)
#   WORK    folder for the files      (default /dev/shm/jdaibench_$USER, else a temporary folder)
#   VENV    the Python venv           (default $WORK/venv-<host>; reused when it exists)
#   PYTHON  the Python that makes it  (default python3)
#   DOCS    folder with citm_catalog.json and canada.json (default: downloaded into $WORK/docs)
#   VOLUME  colin27_t1_tal_lin_clean.bnii for bench_volume.py (default: a synthetic volume)
#   JDAI_BENCH_THREADS                 (default: the cores, at most 8)
set -e
repeats=3
full=0
for a in "$@"; do
    case "$a" in
        --full) full=1 ;;
        *) repeats=$a ;;
    esac
done

here=$(pwd)
[ -f "$here/bench/bench_python.py" ] || { echo "run from the jdai folder"; exit 1; }
host=$(hostname -s 2>/dev/null || hostname)
if [ -z "$WORK" ]; then
    if [ -d /dev/shm ] && [ -w /dev/shm ]; then WORK=/dev/shm/jdaibench_${USER:-ci}; else WORK=${TMPDIR:-/tmp}/jdaibench_${USER:-ci}; fi
fi
VENV=${VENV:-$WORK/venv-$host}
OUT=${OUT:-$here/bench/results/$(date +%F)-$host}
PYTHON=${PYTHON:-python3}
ncpu=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
export JDAI_BENCH_THREADS=${JDAI_BENCH_THREADS:-$([ "$ncpu" -lt 8 ] && echo "$ncpu" || echo 8)}
export JDAI_BENCH_REPEAT=${JDAI_BENCH_REPEAT:-$repeats}
export JDAI_BENCH_DIR=$WORK/vol
export BLOSC_NTHREADS=$JDAI_BENCH_THREADS
mkdir -p "$WORK" "$OUT"
build=$WORK/build-$host

# --- the venv
pkgs="pybind11 numpy pytest h5py hdf5plugin pyarrow blosc2 jdata bjdata orjson msgpack"
[ "$full" = 1 ] && pkgs="$pkgs ormsgpack msgspec pysimdjson"
if [ ! -x "$VENV/bin/python" ]; then
    echo "== venv $VENV"
    if command -v uv > /dev/null; then
        uv venv -q -p "$PYTHON" "$VENV"
    else
        "$PYTHON" -m venv "$VENV"
        "$VENV/bin/python" -m pip install -q --upgrade pip
    fi
fi
if command -v uv > /dev/null; then
    uv pip install -q --python "$VENV/bin/python" $pkgs
else
    "$VENV/bin/python" -m pip install -q $pkgs
fi
py=$VENV/bin/python

# --- build and test
echo "== build $build"
cmake --no-warn-unused-cli -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release -DJDAI_BUILD_PYTHON=ON -DJDAI_BUILD_BENCH=ON \
    -DPython_EXECUTABLE="$py" -DPYTHON_EXECUTABLE="$py" -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" > "$OUT/cmake.log"
cmake --build "$build" -j "$ncpu" > "$OUT/make.log"
ctest --test-dir "$build" --output-on-failure > "$OUT/ctest.log" || { echo "ctest failed: $OUT/ctest.log"; exit 1; }
PYTHONPATH="$build/bindings/python" "$py" -m pytest -q tests/python > "$OUT/pytest.log" || { echo "pytest failed: $OUT/pytest.log"; exit 1; }

# --- inputs: the JSON documents and the volume
if [ -z "$DOCS" ]; then
    DOCS=$WORK/docs
    mkdir -p "$DOCS"
    src=https://raw.githubusercontent.com/miloyip/nativejson-benchmark/478d5727c2a4048e835a29c65adecc7d795360d5/data
    for f in citm_catalog.json canada.json; do
        [ -s "$DOCS/$f" ] || curl -fsSL -o "$DOCS/$f" "$src/$f" || { echo "could not download $f: documents skipped"; rm -f "$DOCS/$f"; }
    done
fi
docs=""
for f in citm_catalog.json canada.json; do [ -s "$DOCS/$f" ] && docs="$docs $DOCS/$f"; done
VOLUME=${VOLUME:-synthetic}

# --- machine
{
    echo "$(date -u '+%F %T UTC')  jdai $(git -C "$here" describe --always --dirty 2>/dev/null || echo '?')"
    uname -a
    if command -v lscpu > /dev/null; then lscpu | sed -n '/Model name/p;/^CPU(s)/p'; else sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null || true; fi
    if command -v free > /dev/null; then free -g | sed -n 2p; fi
    echo "threads $JDAI_BENCH_THREADS, repeats $repeats, files in $WORK"
    "$py" -c "import sys, importlib.metadata as m; print('Python', sys.version.split()[0]); print(', '.join('%s %s' % (p, m.version(p)) for p in sys.argv[1:]))" $pkgs 2>/dev/null || true
} > "$OUT/machine.txt"

# --- the benchmarks
echo "== bench_jdai"
"$build/bench_jdai" "$WORK" "$repeats" $docs > "$OUT/cpp.csv"
echo "== bench_python.py"
PYTHONPATH="$build/bindings/python" "$py" bench/bench_python.py "$WORK" "$repeats" $docs > "$OUT/python.csv"
echo "== bench_volume.py ($VOLUME)"
PYTHONPATH="$build/bindings/python" "$py" bench/bench_volume.py "$VOLUME" "$OUT/volume.csv" > "$OUT/volume.log"
if [ "$full" = 1 ]; then
    echo "== bench_best.py"
    PYTHONPATH="$build/bindings/python" "$py" bench/bench_best.py "$WORK" "$repeats" $docs > "$OUT/best.csv"
fi
"$py" bench/summarize.py "$OUT" > "$OUT/summary.md"
echo "results: $OUT (summary.md)"

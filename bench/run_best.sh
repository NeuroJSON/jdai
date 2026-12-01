#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build jdai for this machine and run bench_best.py (bench/README.md), on a quiet machine:
#
#   sh bench/run_best.sh [repeats]          (from the jdai folder)
#
# Builds into build-<host>, makes a Python venv with the formats compared (venv-<host>, outside the
# source tree: $BENCH_VENV, default /dev/shm/jdaibench_$USER/venv-<host>), checks the build with the
# test suites, writes the files to /dev/shm/jdaibench_$USER (a RAM disk) and the results to
# bench/results/<date>-<host>/best.csv ($OUT: another folder). Documents: jsonlab's test/ folder ($JSONLAB_TEST).
set -e
host=$(hostname -s)
repeats=${1:-3}
here=$(pwd)
work=/dev/shm/jdaibench_$USER
venv=${BENCH_VENV:-$work/venv-$host}
docs=${JSONLAB_TEST:-$here/../../jsonlab/test}
out=${OUT:-$here/bench/results/$(date +%F)-$host}
mkdir -p "$work" "$out"

pkgs="pybind11 numpy h5py hdf5plugin blosc2 pyarrow orjson msgpack ormsgpack msgspec pysimdjson bjdata pytest"
if [ ! -x "$venv/bin/python" ]; then
    if command -v uv > /dev/null; then     # uv: also where Python has no ensurepip
        uv venv -q -p /usr/bin/python3 --python-preference only-system "$venv"
        uv pip install -q --python "$venv/bin/python" $pkgs
    else
        python3 -m venv "$venv"
        "$venv/bin/pip" install -q --upgrade pip
        "$venv/bin/pip" install -q $pkgs
    fi
fi

mkdir -p "build-$host"
(cd "build-$host" && cmake .. -DCMAKE_BUILD_TYPE=Release -DJDAI_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$venv/bin/python" -DPYTHON_EXECUTABLE="$venv/bin/python" \
    -Dpybind11_DIR="$("$venv/bin/python" -m pybind11 --cmakedir)" > "$out/cmake.log" && make -j8 > "$out/make.log")
(cd "build-$host" && ctest --output-on-failure > "$out/ctest.log") || { echo "ctest failed: $out/ctest.log"; exit 1; }
PYTHONPATH="build-$host/bindings/python" "$venv/bin/python" -m pytest -q tests/python > "$out/pytest.log" || { echo "pytest failed: $out/pytest.log"; exit 1; }

{ uname -a; lscpu | sed -n '/Model name/p;/^CPU(s)/p'; free -g | sed -n 2p; uptime; } > "$out/machine.txt"
PYTHONPATH="build-$host/bindings/python" "$venv/bin/python" bench/bench_best.py "$work" "$repeats" \
    "$docs/citm_catalog.json" "$docs/canada.json" "$docs/largebj.json" > "$out/best.csv"
uptime >> "$out/machine.txt"
echo "results: $out/best.csv"

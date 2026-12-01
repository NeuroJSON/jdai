#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Every benchmark behind jdai's published comparisons, one after another on this machine
# (bench/README.md); best on a quiet machine:
#
#   sh bench/run_all.sh [repeats]          (from the jdai folder; repeats: default 3)
#
#   1. run_best.sh       builds jdai (build-<host>), runs ctest and pytest, then bench_best.py:
#                        every format at its best                            -> best.csv
#   2. bench_volume.py   a 3-D volume in 32^3 tiles: jdai, Blosc2 NDim, HDF5 -> volume.csv
#   3. bench_pyjdata.py  the jdai module against pyjdata                     -> pyjdata.csv
#   4. bench_matlab.m    jsonlab with the jdai MEX file against its .m code, in MATLAB and in
#                        GNU Octave, each when installed (the MEX files are rebuilt first from
#                        build-<host>/libjdai.a)                             -> matlab.csv, octave.csv
# all in bench/results/<date>-<host> ($OUT). Before each step the log shows the time, the load, the free
# 2 MiB memory blocks (Linux) and the time to fill a fresh 32 MiB array: 1-3 ms is healthy; much
# more means fragmented memory (it slows every reader that allocates new arrays).
#
# Environment (all optional):
#   OUT           the results folder (default bench/results/<date>-<host>)
#   VOLUME        colin27_t1_tal_lin_clean.bnii for bench_volume.py (default: a synthetic volume)
#   PYJDATA       a pyjdata checkout to test (default: the jdata package, installed if missing)
#   JSONLAB       jsonlab's folder (default: ../../jsonlab, as run_best.sh)
#   SKIP          steps to leave out, e.g. "best volume" (best volume pyjdata matlab octave)
#   MATLAB_VMEM, OCTAVE_VMEM   a virtual-memory cap for each, in KiB (ulimit -v)
#   MATLAB_PRELOAD  LD_PRELOAD for MATLAB (default: the system libstdc++ on Linux, newer than
#                   MATLAB's own, which the MEX file needs when built by the system compiler)
set -e
repeats=${1:-3}
here=$(pwd)
[ -f "$here/bench/run_best.sh" ] || { echo "run from the jdai folder"; exit 1; }
host=$(hostname -s 2>/dev/null || hostname)
out=${OUT:-$here/bench/results/$(date +%F)-$host}
export OUT=$out                         # (run_best.sh writes there too)
work=/dev/shm/jdaibench_$USER
venv=${BENCH_VENV:-$work/venv-$host}
jsonlab=$(cd "${JSONLAB:-$here/../../jsonlab}" && pwd)
build=$here/build-$host
mkdir -p "$work" "$out"

skip() {
    case " $SKIP " in *" $1 "*) return 0 ;; esac
    return 1
}
state() {
    echo "== $(date +%T) $1"
    line="   $(uptime | sed 's/.*load/load/')"
    if [ -r /proc/buddyinfo ]; then
        line="$line; 2 MiB blocks free: $(awk '/Normal/{print $14 + 2 * $15}' /proc/buddyinfo)"
    fi
    echo "$line; users: $(who | awk '{print $1}' | sort -u | tr '\n' ' ')"
    if [ -x "$venv/bin/python" ]; then
        "$venv/bin/python" -c "
import numpy as np, time
t = []
for k in range(5):
    s = time.perf_counter(); a = np.empty(1 << 22); a.fill(1.0); t.append((time.perf_counter() - s) * 1e3); del a
print('   fill a fresh 32 MiB array: ' + ' '.join('%.1f' % x for x in t) + ' ms')" || true
    fi
}

state "start ($out)"

if ! skip best; then
    state "1. run_best.sh $repeats"
    JSONLAB_TEST=$jsonlab/test sh bench/run_best.sh "$repeats"
fi
[ -x "$venv/bin/python" ] || { echo "no venv at $venv (run the best step once)"; exit 1; }
[ -d "$build/bindings/python" ] || { echo "no build at $build (run the best step once)"; exit 1; }
pypath=$build/bindings/python

if ! skip volume; then
    state "2. bench_volume.py (${VOLUME:-synthetic})"
    PYTHONPATH=$pypath "$venv/bin/python" bench/bench_volume.py "${VOLUME:-synthetic}" "$out/volume.csv" > "$out/volume.log" 2>&1
    tail -1 "$out/volume.log"
fi

if ! skip pyjdata; then
    state "3. bench_pyjdata.py"
    if [ -n "$PYJDATA" ]; then
        pypath=$pypath:$PYJDATA
    elif ! "$venv/bin/python" -c "import jdata" 2> /dev/null; then
        if command -v uv > /dev/null; then uv pip install -q --python "$venv/bin/python" jdata; else "$venv/bin/python" -m pip install -q jdata; fi
    fi
    pin=""
    command -v taskset > /dev/null && pin="taskset -c 0-$(($(getconf _NPROCESSORS_ONLN) < 8 ? $(getconf _NPROCESSORS_ONLN) - 1 : 7))"
    PYTHONPATH=$pypath $pin "$venv/bin/python" bench/bench_pyjdata.py "$work/py" "$repeats" > "$out/pyjdata.csv"
    wc -l < "$out/pyjdata.csv" | sed 's/^/   rows: /'
fi

# MATLAB and Octave: the MEX file from this build, then bench_matlab (CSV lines only)
pat='^# \|^case,\|^[a-z0-9_]*,[a-z0-9_]*,[0-9.]*,[0-9.]*,[0-9]*$'
run="addpath('$jsonlab'); addpath('$here/bindings/matlab'); addpath('$here/bench'); bench_matlab('$work/m', $repeats);"
make="cd('$here/bindings/matlab'); make_jdai('$build/libjdai.a');"
preload=${MATLAB_PRELOAD:-}
[ -z "$preload" ] && [ -f /usr/lib/x86_64-linux-gnu/libstdc++.so.6 ] && preload=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
if ! skip matlab && command -v matlab > /dev/null; then
    state "4a. bench_matlab.m in MATLAB"
    (
        [ -n "$MATLAB_VMEM" ] && ulimit -v "$MATLAB_VMEM"
        LD_PRELOAD=$preload matlab -batch "$make" > "$out/matlab.log" 2>&1
        LD_PRELOAD=$preload OPENBLAS_NUM_THREADS=8 matlab -batch "$run" >> "$out/matlab.log" 2>&1
    )
    grep -a "$pat" "$out/matlab.log" > "$out/matlab.csv" || true
    wc -l < "$out/matlab.csv" | sed 's/^/   rows: /'
fi
if ! skip octave && command -v octave-cli > /dev/null; then
    state "4b. bench_matlab.m in Octave"
    (
        [ -n "$OCTAVE_VMEM" ] && ulimit -v "$OCTAVE_VMEM"
        OPENBLAS_NUM_THREADS=8 octave-cli -q --eval "$make" > "$out/octave.log" 2>&1
        OPENBLAS_NUM_THREADS=8 octave-cli -q --eval "$run" >> "$out/octave.log" 2>&1
    )
    grep -a "$pat" "$out/octave.log" > "$out/octave.csv" || true
    wc -l < "$out/octave.csv" | sed 's/^/   rows: /'
fi

state "done: $out"

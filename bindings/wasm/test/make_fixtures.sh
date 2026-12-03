#!/bin/sh
# Files the WebAssembly tests compare against, written by a native jdaiconv:
#   sh make_fixtures.sh JDAICONV OUTDIR
# OUTDIR/native/<tool>_<case>.<to>: the native conversion of each reference file (run.js converts the same
# file in WebAssembly and expects the same bytes); OUTDIR/syn.*: a synthetic volume compressed
# with every method, chunked, and with a JSON-Mmap table (.pmat, .jmat); OUTDIR/syn.tiles.bjd and
# OUTDIR/labels.lac.bjd: chunked with a chunk index, for chunked()
set -e
conv=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
ref=$here/../../../tests/reference
mkdir -p "$out/native"

for f in "$ref"/led-bjdata/bjdata/*.bjd "$ref"/led-bjdata/bjdata/*.json "$ref"/python-msgpack/msgpack/*.json \
         "$ref"/python-msgpack/msgpack/*.msgpack; do
    b=$(basename "$(dirname "$(dirname "$f")")")_$(basename "$f")
    "$conv" "$f" -t json "$out/native/$b.json" 2>/dev/null || echo "$b" >> "$out/native/refused.txt"
    "$conv" "$f" -t bjdata "$out/native/$b.bjd" 2>/dev/null || true
    "$conv" "$f" -t bjdata -z zstd -s -m 8 "$out/native/$b.zstd.bjd" 2>/dev/null || true
done

python3 - "$out/syn.json" <<'PY'
import json, sys
import numpy as np
x, y, z = np.meshgrid(np.linspace(-1, 1, 96), np.linspace(-1, 1, 80), np.linspace(-1, 1, 48), indexing='ij')
vol = np.exp(-4 * (x * x + y * y + z * z))
lab = (vol * 7).astype(np.uint8)
def nd(a, t):
    return {"_ArrayType_": t, "_ArraySize_": list(a.shape), "_ArrayData_": a.ravel().tolist()}
doc = {"name": "synthetic phantom µ", "affine": nd(np.eye(4), "double"), "vol": nd(vol, "double"),
       "labels": nd(lab, "uint8"), "seq": list(range(10)), "meta": {"unit": "mm", "ok": True, "none": None}}
json.dump(doc, open(sys.argv[1], "w"))
json.dump({"name": "labels", "labels": nd(lab, "uint8")}, open(sys.argv[1].replace("syn.json", "labels.json"), "w"))
PY

for m in zlib gzip lz4 lz4hc lzma lzip xz zstd; do
    "$conv" "$out/syn.json" -z $m -s "$out/syn.$m.bjd"
done
"$conv" "$out/syn.json" -z zstd -s --chunks 32,32,16 "$out/syn.chunks.bjd"
"$conv" "$out/syn.json" -z zstd -s "$out/syn.pmat"
"$conv" "$out/syn.json" -z zlib -s "$out/syn.jmat"
"$conv" "$out/syn.json" "$out/syn.bjd"
# tiles read one by one (chunked()): zstd tiles of the volume, labelac and slabelac tiles of the labels
"$conv" "$out/syn.json" -z zstd -s --chunks 32,32,16 --chunk-index --chunk-constants --mmap "$out/syn.tiles.bjd"
"$conv" "$out/labels.json" -z labelac -m 0 --chunks 16,16,16 --chunk-index --chunk-constants --mmap "$out/labels.lac.bjd"
"$conv" "$out/labels.json" -z slabelac -m 0 --chunks 16,16,16 --chunk-index --chunk-constants --mmap "$out/labels.slac.bjd"
ls -l "$out" | tail -n +2

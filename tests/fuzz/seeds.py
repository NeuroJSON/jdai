"""Seed inputs for the libFuzzer targets: the reference files, with the last byte each target reads as
its choice of format or codec. usage: python3 tests/fuzz/seeds.py OUTPUT_FOLDER"""

import pathlib
import sys

ref = pathlib.Path(__file__).resolve().parent.parent / "reference"
out = pathlib.Path(sys.argv[1])
LOAD = {".json": 1, ".bjd": 2, ".msgpack": 4}  # tests/fuzz/fuzz_load.cpp: formats[]
CODECS = {"zlib": 0, "gz": 1, "lz4": 2, "lz4hc": 2, "lzma": 3, "lzip": 4, "lz": 4, "xz": 5}
CODECS.update({"zstd": 6, "zst": 6, "base64": 9, "b64": 9})  # fuzz_codecs.cpp: the switch

count = {"load": 0, "codecs": 0}
for name in count:
    (out / name).mkdir(parents=True, exist_ok=True)
for f in sorted(p for p in ref.rglob("*") if p.is_file() and p.stat().st_size < 65536):
    kinds = [("load", LOAD.get(f.suffix))]
    if f.parent.name == "codec":
        kinds.append(("codecs", CODECS.get(f.suffix[1:].split("-")[0])))
    for target, pick in kinds:
        if pick is not None:
            # + 6: with the JData annotations decoded; + 24 k: written back in format 1 + k
            pick += 6 + 24 * (count[target] % 5) if target == "load" else 0
            (out / target / (f.parent.parent.name + "-" + f.name)).write_bytes(
                f.read_bytes() + bytes([pick])
            )
            count[target] += 1
# JSON-Mmap tables before a document, as text and as BJData
MMAP = {
    "mmap.json": b'[["_MmapVersion_","0.5"],["$",[1,15]],["$.a",[6,1]],["$.b",[12,3]]]{"a":1,"b":"xy"}',
    "mmap.bjd": b"[[SU\x01$[U\x01U\x09]][SU\x03$.a[$U#U\x02\x05\x02]][CnSU\x01v]]{U\x01aU\x07U\x01bT}",
}
for name, doc in MMAP.items():
    for k in range(5):
        pick = LOAD["." + name.split(".")[1]] + 6 + 24 * k
        (out / "load" / ("%d-%s" % (k, name))).write_bytes(doc + bytes([pick]))
        count["load"] += 1
print("seeds:", count)

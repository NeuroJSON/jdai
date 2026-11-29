"""Rebuild the benchmark page: the published page as a template, the best-of-each section added, the
data of bench_best.py (buzhou) put in. Usage: build_page.py published.html best.csv out_template.html out_page.html"""
import csv
import json
import re
import sys

src, best_csv, tpl_out, page_out = sys.argv[1:]
s = open(src).read()
s = s[s.index("<title>"):s.rindex("</body>")].rstrip() + "\n"

# the data: the old sections' data kept, the new rows added
m = re.search(r'(<script type="application/json" id="data">)(.*?)(</script>)', s, re.S)
D = json.loads(m.group(2))
s = s[:m.start(2)] + "__DATA__" + s[m.end(2):]

meta, rows = [], []
for line in open(best_csv):
    line = line.rstrip("\n")
    if line.startswith("# "):
        meta.append(line[2:])
        continue
    r = next(csv.reader([line]))
    if r[0] == "payload":
        continue
    rows.append([r[0], r[1], r[2], r[3], round(float(r[4]) * 1e3, 5) if r[4] else None, int(r[5]), r[6]])
D["best"] = {"meta": meta, "rows": rows}


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep('''.legend{display:flex''', '''.mx{border-collapse:separate;border-spacing:0;width:100%;min-width:760px;margin-top:4px}
.mx th{font:600 13px Inter,sans-serif;color:var(--muted);text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule);white-space:nowrap}
.mx td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid var(--rule);white-space:normal;min-width:7.2em}
.mx td:first-child{font-weight:600;white-space:nowrap}
.mx .t{font:700 15px "Space Grotesk",Inter,sans-serif;font-variant-numeric:tabular-nums;display:block}
.mx .e{font-size:12px;color:var(--muted);display:block;line-height:1.3}
.mx .r{font-size:12px;display:block;line-height:1.3;color:var(--muted)}
.mx .r.ahead{color:var(--ink);font-weight:600}
.mx td.jc{background:color-mix(in srgb,var(--acc) 9%,transparent)}
.mx td.jc .t{color:var(--acc)}
.mx td.na{color:var(--muted);font-size:12px}
.mx td.fast{box-shadow:inset 3px 0 0 var(--ink)}
.tag{display:inline-block;font-size:11px;border:1px solid var(--rule);border-radius:4px;padding:0 4px;margin-top:2px;color:var(--muted)}
.old{font-size:14px;color:var(--muted);margin:0 0 10px}
.legend{display:flex''')

# the headline: this run's findings
rep('''  <p class="lede" id="lede">With its JSON-Mmap table, a jdai <b>.pmat</b> file reads and updates a single member faster than Arrow, Parquet, HDF5 or .mat, saves compressed data many times faster than HDF5 or compressed .mat, and stores a string table smaller than Parquet.</p>''',
    '''  <p class="lede" id="lede">Arrays and tables: a jdai <b>.pmat</b> file is the fastest to load, to read one member and to update one in place, and the smallest on disk; HDF5 stays ahead on complex arrays and on many small ones. JSON-like documents: msgspec and ormsgpack save 1.5 to 7 times faster and load up to twice as fast; jdai reads or changes one record of a big document 20 to 60 times faster than any of them.</p>''')

rep('''<div class="band sec" id="ws"><div class="wrap">''', '''<div class="band sec" id="best"><div class="wrap">
  <h2>jdai at its best against the best of each format</h2>
  <p>Every format with everything it has. jdai: <b>.pmat</b> (BJData) and <b>.jmat</b> (JSON) files with a JSON-Mmap table, members and paths read through it, zero-copy views of the mapped file, 8-thread zlib, zstd and lz4 with byte shuffling, in-place updates of members and paths, enumerated string columns. The others: npz; HDF5 with gzip, zstd, lz4 and 8-thread Blosc2; Arrow IPC memory-mapped and Parquet; MessagePack by msgpack, ormsgpack and msgspec (arrays as raw bytes); JSON by orjson (with its numpy support for arrays), msgspec, pysimdjson (lazy reads) and the json module; the bjdata C extension. Each cell is the fastest engine of that family for the operation; a format that cannot hold the payload says why. Python on a quiet machine (buzhou, AMD Ryzen 9 5900X); milliseconds; shorter is faster.</p>
  <div class="controls" id="best-ops" role="group" aria-label="Operation"></div>
  <div class="scroll"><div id="best-matrix"></div></div>
  <p style="font-size:13px;color:var(--muted);margin:10px 0 0">The bar on a cell's left marks the fastest family in the row. <span class="tag">whole file</span>: the format has no partial read or no in-place update, so the time is for parsing or writing the whole file. Ratios are against jdai's best engine for the same payload and operation. “Load all” with views returns before the data is read; “+ use” sums every array, so those pages are read too.</p>
  <h3 style="margin:28px 0 10px;font-size:20px">Every engine, one payload</h3>
  <div class="controls" id="best-pay" role="group" aria-label="Payload"></div>
  <div class="legend"><span><b style="background:var(--acc)"></b>jdai</span><span><b style="background:var(--neu)"></b>other formats</span></div>
  <div class="grid" id="best-charts"></div>
  <details><summary>Numbers</summary><div class="scroll" id="best-table"></div></details>
</div></div>

<div class="band sec" id="ws"><div class="wrap">
  <p class="old">The sections below are earlier runs on another machine (AMD Ryzen 7 9800X3D), each format as a black box.</p>''')
rep('''    if (!opt.size && r.bytes) info.push('file ' + fmtMB(r.bytes));''', '''    if (!opt.size && r.bytes) info.push('file ' + fmtMB(r.bytes));
    if (r.note) info.push(r.note);''')

# key figures from this run
a = s.index("const FIGS = [")
b = s.index("document.getElementById('figs')")
s = s[:a] + '''const BR = (D.best || {rows: []}).rows;
const bestOf = (pay, fam, op) => BR.filter(r => r[0] === pay && r[1] === fam && r[3] === op && r[4] != null).sort((x, y) => x[4] - y[4])[0];
const sizeOf = (pay, fam) => BR.filter(r => r[0] === pay && r[1] === fam && r[3] === 'save' && r[4] != null).sort((x, y) => x[5] - y[5])[0];
const otherBest = (pay, op) => BR.filter(r => r[0] === pay && r[1] !== 'jdai' && r[3] === op && r[4] != null).sort((x, y) => x[4] - y[4])[0];
const ENGN = e => ({hdf5: 'HDF5', arrow_ipc: 'Arrow IPC', simdjson: 'pysimdjson', parquet_zstd: 'Parquet zstd'})[e] || e.replace(/_/g, ' ');
const f1 = bestOf('float_arrays', 'jdai', 'read_one+use'), o1 = otherBest('float_arrays', 'read_one+use');
const f2 = bestOf('table', 'jdai', 'read_one'), o2 = otherBest('table', 'read_one');
const f3 = sizeOf('table', 'jdai'), o3 = sizeOf('table', 'parquet');
const f4 = bestOf('largebj', 'jdai', 'read_one'), o4 = otherBest('largebj', 'read_one');
const FIGS = f1 && f2 && f3 && f4 ? [
  [fmtT(f1[4]), `to read one 32 MiB array and use it (a view of the mapped file); the fastest other format, ${ENGN(o1[2])}, takes ${fmtT(o1[4])}`],
  [fmtT(f2[4]), `to read one column of a 1M-row table; ${ENGN(o2[2])}: ${fmtT(o2[4])}`],
  [fmtMB(f3[5]), `the 1M-row table with enumerated strings; Parquet: ${fmtMB(o3[5])}`],
  [fmtT(f4[4]), `to read one record of a 25 MB document through the table; ${ENGN(o4[2])}: ${fmtT(o4[4])}, the others parse it all`]
] : [];
''' + s[b:]

# the best section's code (before the tooltips)
rep('''// ---- tooltips ----''', open(__file__.replace("build_page.py", "best_section.js")).read() + '''
// ---- tooltips ----''')
rep('''document.getElementById('meta').textContent = [D.mmap.meta[0], D.python.meta[0], D.matlab.meta[0], D.octave.meta[0]].filter(Boolean).join(' · ');''',
    '''document.getElementById('meta').textContent = [D.best && D.best.meta[0], D.mmap.meta[0], D.python.meta[0], D.matlab.meta[0], D.octave.meta[0]].filter(Boolean).join(' · ');''')
rep('''Machine: AMD Ryzen 7 9800X3D (8 cores, 16 threads), 30 GB RAM, Ubuntu 22.04. Harnesses:''',
    '''Machines: the best-of-each section on buzhou (AMD Ryzen 9 5900X, 12 cores, 31 GB RAM, Ubuntu 22.04; quiet, <code>bench/bench_best.py</code> through <code>bench/run_best.sh</code>, results in <code>bench/results/2026-11-25-buzhou/</code>, after this afternoon's speedups: tables read without parsing all of them, in-place updates written from the arrays' memory, saves written straight from Python objects; the morning's run is in <code>2026-11-25-buzhou-before/</code>); the other sections on an AMD Ryzen 7 9800X3D (8 cores, 16 threads), 30 GB RAM, Ubuntu 22.04. Harnesses:''')

open(tpl_out, "w").write(s)
open(page_out, "w").write(s.replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/")))
print(len(rows), "rows;", len(s), "bytes of template")

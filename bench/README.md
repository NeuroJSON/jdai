# jdai benchmarks

Save and load timings of jdai, from C++, Python and MATLAB/Octave, next to the formats people use
for the same data. Every script prints `case,format,save_s,load_s,bytes`: each save and load is the
best of a few warm runs, files on a RAM disk (`/dev/shm`) so the numbers are the codecs' and
parsers', not the disk's.

## Compare on your own machine

    sh bench/compare.sh [repeats] [--full]       # from the jdai folder; Linux or macOS

One command: it makes a Python venv with the formats compared (numpy, h5py + hdf5plugin, pyarrow,
blosc2, jdata/pyjdata, bjdata, orjson, msgpack; with `uv` when it is installed), builds jdai with
its Python module and `bench_jdai`, runs the C++ and Python tests, then `bench_jdai`,
`bench_python.py` and `bench_volume.py` (and `bench_best.py` with `--full`: 256 MiB payloads,
several GB of memory). The JSON documents (`citm_catalog.json`, `canada.json`) are downloaded from
nativejson-benchmark at a fixed commit; the volume is a seeded synthetic field the shape of colin27
unless `VOLUME` names the `.bnii` file. Results: `bench/results/<date>-<host>/` (`cpp.csv`,
`python.csv`, `volume.csv`, `machine.txt` and `summary.md`, the tables in Markdown, by
`summarize.py`). The script's header lists the environment variables (`OUT`, `WORK`, `VENV`, `DOCS`,
`VOLUME`, `JDAI_BENCH_THREADS`).

For the full set behind jdai's published comparisons (the format ranking, the 3-D volume, pyjdata,
MATLAB and Octave), on a quiet machine:

    sh bench/run_all.sh [repeats]                # from the jdai folder

It runs `run_best.sh` (build, tests, `bench_best.py`), `bench_volume.py`, `bench_pyjdata.py`, and
`bench_matlab.m` in MATLAB and in Octave when they are installed (the MEX files rebuilt from that
build first), one after another, into one folder: `best.csv`, `volume.csv`, `pyjdata.csv`,
`matlab.csv`, `octave.csv`. Its log notes, before each step, the load, the free 2 MiB memory blocks
and the time to fill a fresh 32 MiB array: 1-3 ms is healthy, tens of ms mean fragmented memory,
which slows every reader that allocates arrays (on a long-running Linux machine, compact it first:
`echo 1 > /proc/sys/vm/compact_memory` as root). Settings: `OUT`, `VOLUME`, `PYJDATA`, `JSONLAB`,
`SKIP`, `MATLAB_VMEM`/`OCTAVE_VMEM` (memory caps), `MATLAB_PRELOAD` (the script's header).

CI runs the same script on every push and pull request (`.github/workflows/bench.yml`, Ubuntu and
macOS runners): the tables are on the run's summary page and the CSV files in its artifact. Shared
runners have few cores and noisy neighbours, so compare formats within one run rather than runs
with each other; the numbers below are from a quiet machine.

| script | runs | compares |
|---|---|---|
| `bench_jdai.cpp` (`-DJDAI_BUILD_BENCH=ON`, target `bench_jdai`) | `bench_jdai FOLDER REPEATS [doc.json ...]` | jdai alone: BJData raw/zlib/zstd/lz4, JSON, UBJSON, MessagePack |
| `bench_python.py` | `python bench_python.py FOLDER REPEATS [doc.json ...]` | the jdai module, numpy `.npz`, HDF5 (h5py), Arrow IPC and Parquet (pyarrow), pyjdata, `json`, orjson, msgpack, bjdata |
| `bench_matlab.m` | `bench_matlab(FOLDER, REPEATS)` in MATLAB or Octave | jsonlab with the jdai MEX file, jsonlab's own `.m` code, `save -v7`/`-v7.3` (MATLAB), `-binary`/`-v7`/`-hdf5` (Octave) |
| `bench_volume.py` | `python bench_volume.py VOLUME.bnii\|synthetic [out.csv]` | a chunked 3-D float32 volume: jdai N-D tiles (`load_region`, `update_region`) against Blosc2 NDim and chunked HDF5, the same tile shapes and codecs |
| `bench_pyjdata.py` | `python bench_pyjdata.py FOLDER REPEATS` | the jdai module against pyjdata (the `jdata` package), BJData and JSON with zlib: the counterpart of `bench_matlab.m` |
| `compare.sh` | `sh bench/compare.sh [repeats] [--full]` | all of the above that run without MATLAB, in one go (above) |
| `run_all.sh` | `sh bench/run_all.sh [repeats]` | `run_best.sh`, `bench_volume.py`, `bench_pyjdata.py` and `bench_matlab.m` (MATLAB, Octave), in one go (above) |

Cases: `rand_big` (2048 x 2048 normal doubles, 32 MiB, incompressible), `smooth_big` (a smooth
signal, 32 MiB), `zero_big` (zeros), `int_big` (int32 below 10^6, 16 MiB), `small` (1000 members of
1 x 100 doubles), `nested` (lists and objects, 80 KB); Python adds `table` (1 million rows: int64,
two float64, int32, bool, a 20-value category and a 50000-value string column, mimagen's T10 table);
`citm_catalog` and `canada` are the classic JSON documents (jsonlab's `test/` folder), saved and
loaded as trees.

From jdai 0.2.3 on, the shuffled jdai cases store large arrays in blocks of 256 KiB (the default);
the runs below are of one payload per array (`chunks=False` now). They are of November 2026, before
jdai 0.2; the newest figures, of 0.2.3, are in the [main README](../README.md#how-jdai-compares).

Formats whose package is missing are skipped. Arrow and Parquet hold tables: an array case is one
flattened column per array, shape in the schema metadata, read back into numpy arrays of that shape.

## Run of 2026-11-24

AMD Ryzen 7 9800X3D (8 cores, 16 threads), 30 GB RAM, Ubuntu 22.04, files on `/dev/shm`; jdai 0.1.0
with 8 threads, g++ 10.5 `-O2` (Release); Python 3.10.12 with numpy 2.2.6, h5py 3.14.0, pyarrow
25.0.1, jdata 0.9.4 (pyjdata), bjdata 0.6.6, orjson 3.11.1, msgpack 1.1.1; MATLAB R2019b; Octave
6.4.0. Raw results: `results/2026-11-24/*.csv` (there the MEX file is still under its old name,
`jdaimex`). Times in milliseconds.

### Big arrays (Python): 32 MiB of normal doubles, 16 MiB of int32

| format | rand_big save | load | MB | int_big save | load | MB |
|---|---:|---:|---:|---:|---:|---:|
| jdai BJData, raw | 4.8 | 5.8 | 33.6 | 2.3 | 0.9 | 16.8 |
| jdai BJData, zstd | 31.7 | 7.3 | 32.2 | 66.1 | 3.7 | 13.1 |
| jdai BJData, zlib | 51.2 | 17.7 | 32.2 | 19.9 | 5.7 | 13.2 |
| jdai BJData, lz4 | 12.6 | 13.5 | 33.7 | 4.4 | 2.5 | 16.8 |
| HDF5 (h5py), raw | 4.8 | 2.0 | 33.6 | 1.9 | 1.1 | 16.8 |
| HDF5 (h5py), gzip | 612.8 | 85.8 | 32.3 | 347.7 | 63.5 | 13.3 |
| Arrow IPC, raw | 4.9 | 5.1 | 33.6 | 2.0 | 0.8 | 16.8 |
| Arrow IPC, zstd | 23.7 | 20.5 | 32.2 | 10.6 | 7.4 | 13.2 |
| Parquet, zstd | 51.7 | 14.6 | 33.2 | 47.9 | 6.6 | 15.2 |
| numpy `.npz` | 22.4 | 20.7 | 33.6 | 10.7 | 9.0 | 16.8 |
| numpy `.npz`, compressed | 783.8 | 94.9 | 32.2 | 584.8 | 66.3 | 13.2 |
| pyjdata BJData (zlib) | 772.7 | 91.7 | 32.2 | 578.6 | 61.5 | 13.2 |

Compressed, jdai saves 5-25 times faster than HDF5+gzip, compressed `.npz` or pyjdata (zstd on
doubles, zlib on integers), and loads 5-25 times faster. Raw, it is as fast as HDF5 and Arrow to
save (HDF5 reads raw data faster). Arrow's zstd is faster than jdai's on integers (a gap in jdai's
zstd encoder, below).

### A table (Python): 1 million rows, 7 columns

| format | save | load (to numpy + Python strings) | load (Arrow table only) | MB |
|---|---:|---:|---:|---:|
| jdai BJData, raw | 132.7 | 154.5 | | 47.8 |
| jdai BJData, lz4 | 132.3 | 155.9 | | 30.9 |
| jdai BJData, zstd | 292.6 | 160.0 | | 25.8 |
| Arrow IPC, lz4 | 54.1 | 712.9 | 5.8 | 20.4 |
| Arrow IPC, zstd | 56.4 | 717.0 | | 10.9 |
| Parquet, zstd | 103.6 | 724.6 | 13.4 | 10.0 |

Where Python objects are wanted, jdai loads the table 4.5 times faster than pyarrow can turn its
table into them; kept as Arrow columns, Arrow's read is in another league. Parquet's files are 2.6
times smaller: it dictionary-encodes the string columns, which jdai does only for
structure-of-arrays records, not for a column given as a list of strings.

### Tree documents (Python)

| format | citm_catalog save | load | canada save | load |
|---|---:|---:|---:|---:|
| jdai JSON | 4.1 | 4.9 | 14.2 | 12.4 |
| jdai BJData | 4.5 | 4.2 | 10.9 | 9.6 |
| jdai MessagePack | 4.0 | 4.3 | 10.5 | 8.8 |
| `json` | 2.8 | 2.4 | 25.9 | 14.2 |
| orjson | 0.3 | 1.5 | 2.6 | 4.0 |
| msgpack | 0.9 | 1.9 | 2.3 | 3.4 |
| bjdata (C extension) | 2.5 | 2.6 | 3.3 | 4.3 |
| pyjdata (JSON) | 136.9 | 148.9 | 400.6 | 386.3 |

On documents of many small values jdai is behind the parsers that build Python objects directly:
jdai parses into its own tree (1.5 ms for citm in C++) and converts that. It is about 30 times
faster than pyjdata.

### MATLAB R2019b (jsonlab with the jdai MEX file) and Octave 6.4

| format | MATLAB smooth_big save | load | small save | load | Octave smooth_big save | load | small save | load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| savebj/loadbj (jdai MEX), raw | 16.9 | 27.3 | 0.5 | 1.2 | 17.4 | 35.3 | 1.0 | 1.8 |
| savebj/loadbj (jdai MEX), zlib | 230.5 | 46.3 | 24.2 | 2.8 | 226.9 | 48.4 | 30.6 | 3.4 |
| savebj/loadbj (jdai MEX), zstd | 228.3 | 41.0 | 16.2 | 2.3 | 210.5 | 42.8 | 30.8 | 3.8 |
| savejson/loadjson (jdai MEX), zlib | 92.6 | 81.7 | 19.3 | 3.0 | 92.9 | 84.8 | 27.3 | 3.6 |
| savebj/loadbj (`.m`), zlib | 874.4 | 246.6 | 127.9 | 159.4 | 944.5 | 197.1 | 986.7 | 2018.1 |
| savejson/loadjson (`.m`), zlib | 1281.7 | 806.8 | 146.2 | 167.0 | 962.9 | 943.6 | 364.6 | 2121.1 |
| MATLAB `save -v7` | 398.6 | 94.2 | 9.1 | 4.1 | | | | |
| MATLAB `save -v7 -nocompression` | 4.3 | 2.5 | 0.4 | 0.4 | | | | |
| MATLAB `save -v7.3` (HDF5) | 569.4 | 99.4 | 7.0 | 9.3 | | | | |
| Octave `save -binary` | | | | | 4.3 | 11.6 | 0.5 | 0.7 |
| Octave `save -v7` | | | | | 803.4 | 108.7 | 45.4 | 2.3 |
| Octave `save -hdf5` | | | | | 9.3 | 5.1 | 17.0 | 26.2 |

The jdai MEX file makes jsonlab 4-11 times faster than its `.m` code on big arrays and up to 600
times on many small ones. On big arrays it also saves compressed data faster than `save -v7`/`-v7.3`
(on `small`, MATLAB's `-v7` is faster). Uncompressed, MATLAB's and Octave's own formats are faster
still: the MEX file copies between mxArrays and jdai's buffers.

### Reading one member through a JSON-Mmap table (C++, rerun after the table support)

A `.pmat` file of eight 2048 x 2048 double arrays and a short string (268 MB), and a `.jmat` file of
one such array and the string (81 MB of JSON); `load(path, keys={"note"})` reads the string through
the file's table, against a full `load`. Raw results: `results/2026-11-24-mmap/` (the same machine;
every other case within run-to-run noise of the first run).

| file | save (with its table) | the member, through the table | full load |
|---|---:|---:|---:|
| `.pmat` (BJData, 268 MB) | 37.5 | 0.027 | 53.2 |
| `.jmat` (JSON, 81 MB) | 224.8 | 0.027 | 206.2 |

### Whole files and single members: .pmat against Arrow, Parquet, HDF5 and .mat (Python)

`bench_mmap.py`: a workspace of 8 arrays of 2048 x 2048 doubles (256 MiB, a smooth signal plus
noise) and a short string, and the 1-million-row table. Each format reads one member the best way it
has: jdai through the `.pmat` file's JSON-Mmap table (`load(keys=...)`), h5py one dataset, Arrow
(memory-mapped) and Parquet one column (the string in the schema metadata), scipy
`loadmat(variable_names=...)`. Updates: `jdai.update` (in place when the new value fits, else moved
to the end of the file), h5py writes into the dataset; Arrow, Parquet and `.mat` write the file
again. A v7.3 `.mat` file is HDF5: the h5py rows stand for it. Best of 3, warm, `/dev/shm`;
milliseconds. Raw results: `results/2026-11-24-mmap/mmap.csv`.

| workspace | save | load all | read the string | read one array | update the string | update one array | MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| jdai `.pmat`, uncompressed | 41.4 | 52.9 | 0.012 | 5.6 | 0.015 | 13.1 | 268.4 |
| jdai `.pmat`, zlib (zlibmt, 8 threads; run of 2026-11-25) | 340.6 | 112.4 | 0.019 | 13.2 | 0.019 | 44.2 | 249.5 |
| jdai `.pmat`, zstd | 207.3 | 97.0 | 0.014 | 7.5 | 0.019 | 46.0 | 254.1 |
| jdai `.pmat`, lz4 | 77.3 | 87.9 | 0.015 | 13.3 | 0.019 | 18.4 | 269.5 |
| HDF5 (h5py) | 42.6 | 135.3 | 0.093 | 2.5 | 0.112 | 1.7 | 268.4 |
| HDF5, gzip | 4981.7 | 838.7 | 0.093 | 91.9 | 0.118 | 646.6 | 245.3 |
| Arrow IPC | 51.6 | 30.6 | 0.021 | 4.6 | 73.2 | 73.2 | 268.5 |
| Arrow IPC, lz4 | 50.2 | 39.1 | 0.027 | 6.0 | 83.9 | 78.2 | 268.5 |
| Arrow IPC, zstd | 77.9 | 58.9 | 0.066 | 21.1 | 114.3 | 110.9 | 253.6 |
| Parquet, snappy | 280.0 | 54.1 | 0.040 | 7.1 | 319.1 | 321.7 | 277.3 |
| Parquet, zstd | 420.9 | 55.8 | 0.041 | 15.1 | 480.1 | 473.6 | 262.0 |
| `.mat` v5 (scipy) | 162.0 | 55.7 | 0.039 | 6.5 | 149.7 | 164.7 | 268.4 |
| `.mat` v5, compressed | 6865.2 | 743.1 | 2.9 | 88.1 | 7465.8 | 7509.4 | 255.2 |

| table (1M rows) | save | load all | read column `x` | read column `name` | MB |
|---|---:|---:|---:|---:|---:|
| jdai `.pmat`, uncompressed | 118.0 | 67.2 | 0.46 | 44.8 | 32.6 |
| jdai `.pmat`, zlib (zlibmt, 8 threads; run of 2026-11-25) | 426.1 | 81.8 | 2.8 | 48.6 | 10.1 |
| jdai `.pmat`, zstd | 286.5 | 75.2 | 2.9 | 45.0 | 7.8 |
| jdai `.pmat`, lz4 | 120.4 | 71.5 | 1.2 | 45.6 | 14.8 |
| (before enumerations: `.pmat`) | 131.2 | 152.0 | 0.46 | 72.9 | 47.8 |
| (before enumerations: `.pmat`, zstd) | 295.4 | 156.4 | 2.9 | 72.1 | 25.8 |
| Arrow IPC | 48.3 | 716.4 | 1.0 | 23.9 | 45.9 |
| Arrow IPC, zstd | 54.7 | 722.4 | 4.2 | 28.1 | 10.9 |
| Parquet, snappy | 102.7 | 731.7 | 8.5 | 36.6 | 14.4 |
| Parquet, zstd | 103.8 | 733.2 | 5.2 | 36.9 | 10.0 |

With its table, a `.pmat` file reads a small member in 12 microseconds (faster than any of the
others) and one 32 MiB array in 5.6 ms (HDF5 2.5, Arrow 4.6), and updates the string in place in 15
microseconds; replacing an array costs 13 ms in place, where Arrow, Parquet and `.mat` write the
whole file (73 to 7500 ms) and only HDF5 is faster (it copies into the dataset). Compressed, jdai
stays far ahead of HDF5+gzip and compressed `.mat` (24 to 33 times faster saves). Where it is
behind: reading one array (a copy out of the mapped file, where HDF5 reads into the result) and a
column of 1 million strings (2 times Arrow).

The jdai table rows are with JData enumerations (`_EnumKey_`/`_EnumValue_`, the default since
2026-11-25): a list of strings with at most half as many distinct ones as items is stored as the
distinct strings and integer codes. The 20-value `cat` and 50000-value `name` columns then take
7.8 MB with zstd, less than Parquet's 10.0 MB, and the whole table loads in half the time
(`results/2026-11-24-mmap/mmap_enum.csv`; the rows above them in `mmap.csv` are without).

## Run of 2026-11-25: parsing straight into Python objects

`jdai.load`/`jdai.loads` now parse JSON, BJData and UBJSON straight into dicts, lists, strings and
numpy arrays (`jdai::Builder`, `include/jdai/builder.hpp`), with no `Value` tree in between. JData
annotations met on the way are held back and decoded together once their root has ended, on jdai's
threads, as `jdata_decode` does for a tree. Times in ms, best of 3 (`results/2026-11-25-builder/`;
earlier column: `results/2026-11-25/`).

| load (Python) | before | now | `json` | orjson | bjdata (C) | msgpack |
|---|---:|---:|---:|---:|---:|---:|
| citm_catalog, JSON | 4.7 | 2.3 | 2.3 | 1.4 | | |
| citm_catalog, BJData | 4.2 | 2.1 | | | 2.6 | 1.9 |
| canada, JSON | 12.2 | 8.3 | 14.2 | 4.1 | | |
| canada, BJData | 9.7 | 5.4 | | | 4.0 | 3.4 |
| table (1M rows), BJData raw | 68.5 | 57.2 | | | | |
| table, BJData zstd | 76.1 | 56.7 | | | | |
| table, JSON zstd | 81.8 | 58.7 | | | | |
| 1000 members of 100 doubles, zlib | 2.0 | 1.7 | | | | |

jdai now loads citm as fast as `json` and faster than the bjdata C extension, and is within 1.6
times orjson on JSON. MessagePack still goes through the tree (4.4 ms for citm). The C++, MATLAB and
Octave numbers in that folder are the same as before within noise, since they do not use this path.
The `mmap.csv` workspace rows are not comparable with the earlier run: the machine was short of
memory (swap full), and the loads of fresh 32 to 256 MiB buffers were slower for every format, HDF5
and `.mat` included.

### A big document of small values: jsonlab's `test/largebj` (GitHub events)

11351 event records (nested objects of short strings and integers), 25 MB as BJData, 30 MB as JSON
(`results/2026-11-25-builder/largebj_*.csv`; `bench_python.py --docs-only`, `bench_largebj.m`).
Times in ms.

| Python | save | load |
|---|---:|---:|
| jdai JSON | 123 | 83 |
| jdai BJData | 115 | 80 |
| jdai MessagePack | 113 | 154 |
| `json` | 84 | 86 |
| orjson | 11 | 75 |
| msgpack | 25 | 83 |
| bjdata (C extension) | 46 | 96 |
| pyjdata (JSON) | 2442 | 2434 |

jdai alone in C++ (to and from its tree): JSON 80 save / 86 load, BJData 67 / 74.

| jsonlab | MATLAB R2019b, MEX | .m | Octave 6.4, MEX | .m |
|---|---:|---:|---:|---:|
| loadbj | 231 | 10183 | 821 | 74726 |
| loadjson | 460 | 4457 | 1030 | 70131 |
| savebj | 246 | 7859 | 848 | 103775 |
| savejson | 151 | 7268 | 1352 | 97034 |

Every Python load takes 75 to 96 ms: the time goes on creating the Python objects, and jdai is level
with the others. Saving is where jdai is behind (115 ms against orjson's 11): it turns the Python
objects into a jdai tree first, then writes it. In jsonlab the MEX file is 10 to 120 times faster
than the .m code; most of its time goes on building the struct array, not on the parsing (74 ms).

## What these runs pointed at (November 2026)

- jdai's zstd encoder is slow on integer data (`int_big`: 66 ms against Arrow's 11 ms for the same
  size, and slower than jdai's own zlib).
- The MEX file copies arrays in both directions; decoding straight into the mxArray (jdai's
  `Allocator`) and writing from its memory would close most of the gap to `save -nocompression`.
- Tree documents: done for Python loads (a builder, 2026-11-25); still to do for MessagePack, the
  MEX file (mxArrays built directly) and saving from Python objects (written without a tree in
  between: `largebj` saves in 115 ms against orjson's 11).
- Columns of repeated strings: done (JData enumerations, 2026-11-25).
- MessagePack has no typed arrays: a big array becomes a list of numbers (70 ms to load 32 MiB).

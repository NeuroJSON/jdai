![jdai](https://neurojson.org/wiki/upload/neurojson_banner_long.png)

# jdai: a fast, portable C++11 library and Python/MATLAB/Octave toolbox for JSON, BJData, UBJSON, MessagePack and YAML with JData annotations

- **Copyright:** (C) 2026 Qianqian Fang \<q.fang at neu.edu\>
- **License:** BSD 3-Clause License or GNU General Public License version 3 or later, at your
  choice; see LICENSE_BSD.txt and LICENSE_GPLv3.txt
- **Version:** 0.2.3 (Master Qui-Gon Jinn, Update 3)
- **URL:** https://neurojson.org/Page/jdai
- **Github:** https://github.com/NeuroJSON/jdai
- **Acknowledgement:** This project is part of the [NeuroJSON project](https://neurojson.org)
  supported by US National Institute of Health (NIH)
  grant [U24-NS124027](https://reporter.nih.gov/project-details/10308329)

[![CI](https://github.com/NeuroJSON/jdai/actions/workflows/ci.yml/badge.svg)](https://github.com/NeuroJSON/jdai/actions/workflows/ci.yml)
[![Benchmark](https://github.com/NeuroJSON/jdai/actions/workflows/bench.yml/badge.svg)](https://github.com/NeuroJSON/jdai/actions/workflows/bench.yml)
[![Wheels](https://github.com/NeuroJSON/jdai/actions/workflows/wheels.yml/badge.svg)](https://github.com/NeuroJSON/jdai/actions/workflows/wheels.yml)
[![Release](https://img.shields.io/github/v/release/NeuroJSON/jdai.svg)](https://github.com/NeuroJSON/jdai/releases)
[![PyPI](https://img.shields.io/pypi/v/jdai.svg)](https://pypi.org/project/jdai/)
[![Python versions](https://img.shields.io/pypi/pyversions/jdai.svg)](https://pypi.org/project/jdai/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause%20OR%20GPL--3.0--or--later-blue.svg)](https://github.com/NeuroJSON/jdai/blob/main/LICENSE_BSD.txt)

[![codecov](https://codecov.io/gh/NeuroJSON/jdai/graph/badge.svg)](https://codecov.io/gh/NeuroJSON/jdai)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/NeuroJSON/jdai/badge)](https://scorecard.dev/viewer/?uri=github.com/NeuroJSON/jdai)
[![C++11](https://img.shields.io/badge/C%2B%2B-11%20or%20later-blue.svg)](https://github.com/NeuroJSON/jdai#compile-jdai)
[![Single header](https://img.shields.io/badge/single%20header-jdai.hpp-blue.svg)](https://github.com/NeuroJSON/jdai#a-single-header)
[![MATLAB and Octave](https://img.shields.io/badge/MATLAB%20%7C%20Octave-MEX-orange.svg)](https://github.com/NeuroJSON/jdai#using-jdai-in-matlab-and-gnu-octave)

## Table of Contents

- [What's New](#whats-new)
- [Introduction](#introduction)
- [Installation](#installation)
- [Using jdai in Python](#using-jdai-in-python)
- [Using jdai in MATLAB and GNU Octave](#using-jdai-in-matlab-and-gnu-octave)
- [Using jdai in C++ and C](#using-jdai-in-c-and-c)
- [Using jdai in Fortran](#using-jdai-in-fortran)
- [Using jdai in JavaScript (WebAssembly)](#using-jdai-in-javascript-webassembly)
- [The jdaiconv command line tool](#the-jdaiconv-command-line-tool)
- [Compile jdai](#compile-jdai)
- [Performance](#performance)
- [Contribution and Feedback](#contribution-and-feedback)
- [Acknowledgement](#acknowledgement)

## What's New

### jdai 0.2.3 (Master Qui-Gon Jinn, Update 3)

Bug fixes, and faster compressed arrays; upgrading is recommended for all users, and most of all for
programs built with 64-bit MinGW.

- **MinGW (64-bit)** — an error thrown by jdai 0.2.2 and caught by the calling program could leave
  garbage in `double` values the caller held in registers (a GCC bug, seen with 14.2, that jdai's
  stack check set off). Values that jdai returned were right. Linux, macOS and MSVC builds were
  not affected.
- **Malformed input** — a BJData structure-of-arrays without records may ask for at most 2^20 empty
  rows: a 22-byte file could take 2 GB of memory, or more.
  So could a 10-byte UBJSON file with a count of `false` or `null` values: such counts are limited
  to 2^20 too. An array with an unknown codec is refused before it is allocated, and numbers far
  out of range in annotations (`1e99` as a payload byte) are clamped, no longer converted with
  undefined behaviour. Lists and mappings used as keys inside a YAML flow collection
  (`{{a: 1}: 2}`) may take at most 2^20 bytes of text, or 16 per byte of the input: a 60-byte line
  of nested ones could take gigabytes. The readers and codecs are now fuzzed with libFuzzer (`make fuzz`).
- **YAML speed** — reading time grows with the length of a document, no longer with its square, for
  mappings of many keys, merge keys (`<<`), and flow collections and quoted strings over many lines
  (a flow list over 40,000 lines: 3.1 to 0.009 s).
- **Large shuffled arrays are stored in blocks** — arrays of 1 MiB or more saved with `shuffle` and
  zstd (up to level 9), lz4, lz4hc, zlib or gzip in a binary format are now cut into blocks of
  256 KiB (512 KiB for complex arrays), unless `chunks` says otherwise. With zstd, 256 MiB of
  doubles save 1.8 times faster and load 1.3 times faster, in a file 4% larger (1% for noisy int32
  and 8% for smooth, 5% for complex doubles). `chunks=False` (C++: `block_bytes = 0`) keeps one
  payload, for the smallest file. Files written before load as they did, and jdai 0.2.2 and jsonlab
  (with or without the MEX file) read the new ones. What the MEX file writes is unchanged.
- **zstd** — levels 2 and 3 compress noisy shuffled doubles about 37% faster, up to 2% larger.

### jdai 0.2.2 (Master Qui-Gon Jinn, Update 2)

A bug-fix release of 0.2.1, from a memory-safety sweep and from tests shared with jdai-rs;
upgrading is recommended for all users.

- **Deep documents** — a document nested up to `max_depth` (1024) is read, written, decoded and
  freed on a thread with a small stack (macOS secondary threads, Python's `threading.stack_size`)
  instead of crashing: when the stack runs low, the work continues on a new 8 MiB stack. A
  structure-of-arrays schema nested past `max_depth` is an error, not a crash.
- **Malformed input** — a declared array size its data cannot fill is refused before the array is
  allocated (4 numbers declaring 191M doubles took 1.4 GB before failing); YAML aliases that
  expand a document past 2^20 nodes ("billion laughs") are an error in under 1 ms; a `\` ending
  the input inside a double-quoted YAML string no longer reads past the buffer.
- **slabelac** — 65536 distinct labels are refused (at most 65535; labelac takes 65536): their
  stream decoded to zeros. Every other stream is unchanged.
- **Files** — a folder is refused at once, and a pipe or other special file is read from the
  descriptor already open. `[NaN` and `[Infinity` are sniffed as JSON, not BJData.
- **Python** — a path whose `__fspath__` returns bytes opens that path; half-precision complex
  arrays no longer overrun their buffer; deep nesting no longer crashes on small-stack threads.
- **MEX** — `savebj` writes an empty struct as `[]`, as `savebj.m` does; `saveyaml` of a struct
  array with unset fields no longer crashes MATLAB; `%d` number formats print 64-bit integers
  whole; complex half-precision arrays load as their values; `savebj` with zlib is 3.6 times
  faster (2048x2048 doubles: 0.40 to 0.11 s).
- **Speed and compilers** — writing structure-of-arrays text columns with many distinct values is
  about 100 times faster; the YAML writer no longer throws on GCC 4.8, whose `<regex>` is broken.
- **WebAssembly** — `bindings/wasm/build.sh` builds again, and labelac and slabelac decode as fast
  as in 0.2.0 (0.2.1 made them 32% and 14% slower in WebAssembly).
- **MinGW** — jdai builds with MinGW again: the thread stack bounds no longer need
  `GetCurrentThreadStackLimits`, which MinGW declares only for Windows 8 and newer.

### jdai 0.2.1 (Master Qui-Gon Jinn)

A bug-fix release of 0.2.0; upgrading is recommended for all users.

- **`_ByteStream_`** — a compressed (object) value is decoded before its payload is read, and a
  1-byte non-char array under `_ByteStream_` is written as Base64 (JSON, YAML) or `[$B` (BJData).
- **Byte and char data** — byte arrays are annotated `_ArrayType_ "byte"` (was `"uint8"`), and
  `"byte"` is read back as bytes. Char data that form valid UTF-8 are read as UTF-8, otherwise one
  code point per element (surrogate pairs joined, invalid ones `U+FFFD`), as the JData
  specification now states.
- **Format sniffing** — YAML that starts with a quoted key, a `key: ` line, `[word` or `{word` is
  no longer taken for JSON or BJData, and a byte-order mark means text; in Python, `loads()` takes
  a YAML `str` too. An unpaired `\u` surrogate in JSON or YAML becomes `U+FFFD`.
- **labelac and slabelac** — memory no longer grows with the square of the number of distinct
  labels (16384 labels: 4 GB to 0.01 GB), and 65536 labels no longer loop forever; the streams
  are unchanged.
- **MEX `saveyaml`** — struct-array field indentation and empty structs, as jsonlab writes them.

### jdai 0.2.0 (Master Qui-Gon Jinn)

- **Single header** — `single_include/jdai.hpp` is the whole library (C++ and C API) in one file,
  and `single_include/jdai_zlibmt.hpp` the block-parallel zlib/gzip codecs alone, for projects
  without CMake: define `JDAI_IMPLEMENTATION` in one C++ file, include the header everywhere.
  `tools/amalgamate.py` makes them (zlib and gzip by default; zstd, lz4 and labelac on request).
  Defining `JDAI_API` empty beforehand keeps an embedded copy's C functions out of a shared
  library's exports. See [A single header](#a-single-header).
- **YAML (experimental)** — `.yaml`/`.yml` files (or `format="yaml"`) are read and written as
  jsonlab's `loadyaml`/`saveyaml` read and write them, with the same JData annotations as JSON:
  block and flow collections, quoted, plain and block (`|`, `>`) scalars, comments, anchors,
  aliases and merge keys, and several documents. Not read: complex keys (`? `). In Python,
  `jdai.dumps(x, format="yaml")` gives a `str`; in MATLAB and Octave, `jdai.loadyaml` and
  `jdai.saveyaml` back jsonlab's functions.
- **WebAssembly** — `bindings/wasm` builds jdai with Emscripten for browsers and Node.js, with the
  same output as native jdai byte for byte. It reads one member of a JSON-Mmap file, or the tiles
  of a chunked array that a region meets, through `File.slice` or HTTP Range requests, and
  `jdai.pool()` decodes tiles in Web Workers. Builds without some codecs, formats or the writers
  are down to 219 kB. See [bindings/wasm/README.md](bindings/wasm/README.md).
- **Fortran** — `bindings/fortran/jdai.f90`, a Fortran 2008 module over the C interface
  (`-DJDAI_BUILD_FORTRAN=ON`), reads documents with their arrays in column-major order and writes
  real, integer and complex arrays. See [Using jdai in Fortran](#using-jdai-in-fortran).
- **Aligned payloads and DLPack** — `align=64` (`WriteOptions::align`, `jdaiconv --align 64`)
  pads a BJData file with no-op bytes so that every uncompressed array starts at a multiple of 64
  bytes, in a JSON-Mmap file too; `load(..., view=True)` then gives aligned zero-copy views.
  `jdai/dlpack.hpp` (and `jdai_to_dlpack`/`jdai_from_dlpack` in C) exchanges N-D arrays with
  PyTorch, JAX, CuPy and numpy as DLPack tensors, sharing their memory; in Python, `jdai.save`
  stores any object with `__dlpack__` through a numpy view of it.
- **Faster loads** — large arrays in huge pages when the kernel has them to spare, their page
  faults taken on several threads, and zstd and lz4 decoded straight into the arrays: loading
  256 MiB of compressed doubles is 2-3 times faster (zstd+shuffle 351 -> 97 ms on a 64-core
  machine).
- **Codecs for label arrays (experimental)** — for segmentations, atlases and masks, `labelac`
  codes each element from its 3-D neighbours (adaptive contexts and rANS; lossless): the NextBrain
  atlas in 3-D tiles takes 3.4 MB, against 11.4 MB with zlib and shuffling. `slabelac` first codes
  the 4×4×4 blocks of one label as a coarse array, is about as small, and decodes about 1.7 times
  as fast. `compression="slabelac"` in Python, `jdaiconv -z slabelac`, and readable by jsonlab
  and by the WebAssembly build.
- **JData parity with jsonlab** — `_ArrayZipType_` can be a list of codecs, applied in turn (in
  Python, `compression=["base64", "zlib"]`); the `identity` codec; `_ByteStream_` and `[$B` byte
  streams; integers beyond 64 bits kept exactly; and MessagePack's typed N-D arrays (extension
  `0xc1`, jsonlab's `PackedArray`).
- **MATLAB and Octave** — the `jdai` class (`jdai.m`) with a static method per operation:
  `jdai.loadbj`, `jdai.savejson`, `jdai.loadmsgpack`, `jdai.savemsgpack`, ..., and
  `jdai.zip`/`jdai.unzip` for raw bytes, which jsonlab's `zlibencode`, `zlibdecode`,
  `gzipencode` and `gzipdecode` use before ZMat and Java.
- **Smaller builds** — the CMake options `JDAI_WITH_ZSTD`, `JDAI_WITH_LZ4`, `JDAI_WITH_LZMA` and
  `JDAI_WITH_LABELAC` leave codecs out; `jdaiconv` gains `--chunk-index`, `--chunk-constants`,
  `--mmap`/`--no-mmap` and `--align`.
- **Fixes** — in Python, `shuffle=True` shuffled by 1 byte (no effect); it now shuffles by the
  element size, as `-1` does. An explicit `nonfinite="null"` was ignored when arrays were
  JData-encoded; `JsonWriteOptions::NonFiniteAuto`, the new default, keeps the earlier behaviour
  (JData strings when encoding, else `null`). On Windows, files that cannot be mapped are read
  into an aligned buffer. Several MEX fixes (`+_Inf_`, complex64, joined complex lists,
  structure-of-arrays fields).

### jdai 0.1.1

- **Records with integer fields as a structure of arrays** — a list of dicts (or BJData records)
  with integer fields is written as a structure of arrays, as `soa=` asks: an integer column
  takes the smallest type that holds all its values. In 0.1.0, a Python int's own smallest type
  differed from value to value, and such lists were always written as lists of objects (and
  `load(..., soa="columns")` gave them back as records).

### jdai 0.1.0

- **First release** — one C++11 library, with no dependencies beyond the C++ standard library,
  that reads and writes JSON, BJData (Draft 4), UBJSON and MessagePack, and decodes and encodes
  [JData](https://neurojson.org/jdata) annotations: N-D arrays of any element type and memory
  order, complex, sparse and compressed arrays, structure-of-arrays records, enumerations and
  more.
- **Codecs built in** — zlib, gzip, zstd, lz4, lz4hc, lzma, lzip and xz, plus base64; zlib is
  block-parallel (zlibmt: still a standard zlib stream, inflated on several threads), and
  payloads can be byte-shuffled.
- **N-D chunks** — arrays can be compressed in N-D tiles (`chunks="auto"` picks tiles of about
  256 KiB to 1 MiB), so that a slice, a line or a block is read, or written back, by
  decompressing only the tiles it meets.
- **JSON-Mmap** — `.pmat`/`.jmat` files carry a table of the byte locations of their values, so
  that one member is read, or updated in place, without parsing the rest of the file.
- **An intuitive C++ interface** — `neurojson::jdata`, written like nlohmann/json
  (`j["a"]["b"] = 1`, initializer lists, `get<T>()`, `items()`, `parse`/`dump`), with typed
  N-D arrays from nested braces (`matrix({{1, 2}, {3, 4}})`), your own types as records, and
  faster than nlohmann/json at building, looking up, parsing and binary I/O.
- **Python, MATLAB and Octave** — a Python module (numpy arrays in and out, zero-copy views of
  mapped files), and a MEX file that jsonlab's `loadjson`, `loadbj`, `savejson` and `savebj`
  use by themselves when it is on the path.

## Introduction

jdai ("JData Interface") is a fast and compact reader and writer of the JSON-based data formats of
the NeuroJSON project. A JSON or binary JSON document is read into a value (`neurojson::jdata` in
C++, a nlohmann/json-style class), or straight into the caller's objects (Python dicts and numpy
arrays, MATLAB structs and arrays), with the JData annotations it holds decoded on the way: an
object such as

```json
{"_ArrayType_": "single", "_ArraySize_": [181, 217, 181], "_ArrayZipType_": "zstd",
 "_ArrayZipSize_": [1, 7109137], "_ArrayZipData_": "KLUv/WBQ..."}
```

becomes a 181 x 217 x 181 array of floats. Writing does the reverse, choosing the annotations a
value needs. The formats are chosen from the file name (`.json`/`.jdt`/`.jnii`/`.jmsh`/`.jbids`:
JSON; `.bjd`/`.jdb`/`.bnii`/`.bmsh`/`.pmat`/`.jbat`: BJData; `.ubj`: UBJSON; `.msgpack`/`.mpk`:
MessagePack; `.yaml`/`.yml`: YAML, experimental) or from the content.

jdai follows the specifications it implements, and is checked against them and against jsonlab,
the reference implementation, on every commit:

- [JSON](https://www.rfc-editor.org/rfc/rfc8259) (RFC 8259), with exact, locale-independent
  number conversion and the shortest text that reads back the same double;
- [BJData Draft 4](https://neurojson.org/bjdata/draft4) and UBJSON, including typed N-D arrays,
  structure-of-arrays containers and the extension type, and MessagePack;
- [JData](https://neurojson.org/jdata/draft3) annotations, including compressed and chunked
  arrays, byte shuffling, enumerations, and JData files of several roots;
- [JSON-Mmap](https://neurojson.org/jsonmmap/draft1) tables for direct access to members.

The work is done in C++ with up to 8 threads: compression and decompression of large payloads,
of the chunks of an array, and of the arrays of a document. Among the codecs, `lz4` is the
fastest; `zstd` gives smaller files at a similar speed when decoding; `zlib`/`gzip` are the most
widely readable (jsonlab reads them with no extra toolbox, Python with its standard library);
`lzma`/`xz` compress most, slowly. For label arrays (segmentations, atlases, masks), the
experimental `labelac` and `slabelac` codecs give files about a third the size of zlib's.

## Installation

The Python module is on [PyPI](https://pypi.org/project/jdai/), with prebuilt wheels for Linux
(x86_64 and aarch64), macOS (Intel and Apple Silicon) and Windows, for Python 3.9 to 3.14:

```shell
pip install jdai
```

The C++/C library, the `jdaiconv` tool and the MEX file for MATLAB and Octave are built from source.
jdai builds from source with CMake 3.10 or newer and a C++11 compiler (GCC 4.8 or newer, Clang,
Apple Clang, MinGW-w64, or MSVC; the CI uses Visual Studio 2022). The library, the `jdaiconv` tool,
the tests, the Python module and the MEX file share one source tree:

```shell
git clone https://github.com/NeuroJSON/jdai.git jdai
cd jdai
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

This builds the static library `libjdai.a` (`jdai_static.lib` with MSVC), the shared library
`libjdai.so`/`libjdai.dylib`/`jdai.dll`, and `jdaiconv`. `cmake --install build` installs them with
the headers (`include/jdai`).

To build the Python module from the source tree instead (with scikit-build-core):

```shell
pip install .
```

For MATLAB and Octave, see [Using jdai in MATLAB and GNU Octave](#using-jdai-in-matlab-and-gnu-octave).

### A single header

To use jdai in another project without building it, copy one file from `single_include/`:

| file | contents | size |
|---|---|---|
| `jdai.hpp` | the whole library: the C++ API, the C API (`jdai.h`), JSON, BJData, UBJSON, MessagePack, YAML, JData, JSON-Mmap | 1.2 MB |
| `jdai_zlibmt.hpp` | the codecs alone (`jdai::codec`): block-parallel zlib and gzip, base64 | 280 kB |

Both keep zlib, gzip, base64 and identity; zstd, lz4, labelac and the LZMA family are left out
(they throw "... is not in this build of jdai"). In exactly one C++ file, define
`JDAI_IMPLEMENTATION` before including the header; every other file just includes it:

```cpp
// jdai_impl.cpp
#define JDAI_IMPLEMENTATION
#include "jdai.hpp"
```

```cpp
// anywhere else
#include "jdai.hpp"
jdai::Value v = jdai::load("scan.bjd");
jdai::codec::Bytes z = jdai::codec::zlib_compress(p, n);   // deflated on several threads, one zlib stream
```

C files include the same `jdai.hpp` and use the C API (`jdai_load`, `jdai_compress`, the `JData`
table, ...); the implementation file must be C++. Build with C++11 or later and link the thread
library (`g++ -std=c++11 -pthread`); MSVC needs `/bigobj` for the implementation file. The headers
are tested with GCC 4.8, 5 and 7 to 12, and Clang 14; GCC 6 stops with an internal compiler error on
`jdai.hpp`'s implementation (not on `jdai_zlibmt.hpp`), so use the CMake build there.

Other codec sets are made with the script (Python 3):

```shell
python3 tools/amalgamate.py                              # single_include/jdai.hpp
python3 tools/amalgamate.py --zlibmt                     # single_include/jdai_zlibmt.hpp
python3 tools/amalgamate.py --codecs zstd,lz4,labelac -o my/jdai.hpp
```

`ctest` builds the tests in `tests/single_header` against the committed headers, and checks that
they are what the script makes from the current sources.

## Using jdai in Python

```python
import numpy as np
import jdai

obj = {"name": "scan", "image": np.zeros((256, 256, 64), np.uint16), "tags": ["a", "b"]}

jdai.save(obj, "scan.bjd", compression="zstd")   # format from the file name
back = jdai.load("scan.bjd")                     # numpy arrays come back with their dtype and shape

b = jdai.dumps(obj)                              # BJData bytes
t = jdai.dumps(obj, format="json", indent=2)     # JSON text (arrays as JData annotations)
obj = jdai.loads(b)

ann = jdai.encode(obj, compression="zlib")       # the JData-annotated form (dicts)
obj = jdai.decode(ann)
```

Reading part of a file:

```python
jdai.save({"meta": {"subject": "s01"}, "image": vol, "n": 7}, "scan.pmat",
         compression="zstd", shuffle=True, chunks="auto")   # N-D tiles, with a JSON-Mmap table

jdai.load("scan.pmat", keys="n")                  # 7: only those bytes are parsed
jdai.load("scan.pmat", keys="$.meta.subject")     # a JSON-Mmap path
jdai.load_region("scan.pmat", "image", (90,))     # one slice: only the tiles it meets are decoded
jdai.update("scan.pmat", "n", 8)                  # in place
jdai.update_region("scan.pmat", "image", (slice(0, 32), slice(0, 32), slice(0, 32)), block)
jdai.load("raw.pmat", view=True)                  # uncompressed arrays as zero-copy views of the file

jdai.save({"x": x}, "raw.bjd", align=64)           # every array at a multiple of 64 bytes in the file
t = torch.from_dlpack(jdai.load("raw.bjd", view=True)["x"])   # a tensor over the mapped file, no copy
```

The options (`compression`, `level`, `shuffle`, `chunks`, `soa`, `indent`, `nonfinite`, ...),
the mapping between Python and stored values, and the JSON-Mmap functions are described in
[bindings/python/README.md](bindings/python/README.md). `jdai.set_threads(n)` sets the number of
threads.

More complete programs are in [examples/python](examples/README.md): `hello_jdai.py` (documents,
text, bytes and members of a file), `arrays.py` (numpy arrays, compression, tiles, regions read
and written, zero-copy views) and `tables.py` (records as a structure of arrays, enumerations,
other Python values).

## Using jdai in MATLAB and GNU Octave

jdai gives [jsonlab](https://github.com/NeuroJSON/jsonlab) a compiled backend: the `jdai` class
(`jdai.m`) and the MEX file behind it, `jdai_mex.mexa64` (MATLAB) or `jdai_mex.mex` (Octave). Once
they are on the path, jsonlab's `loadjson`, `loadbj`, `loadyaml`, `loadmsgpack`, `savejson`,
`savebj`, `saveyaml` and `savemsgpack` use them by themselves (their `Backend` option: `'auto'`, the
default; `'mex'` requires it; `'m'` never uses it), with the same results as jsonlab's `.m`
code: for JSON and BJData, 3 to 86 times faster in MATLAB and 2.5 to 300 times in Octave (against
jsonlab as of 2026-11-30, with its vectorized `.m` readers and writers). Options or values jdai
does not handle fall back to the `.m` code.

To build it, compile the static library first, then run `make_jdai` in MATLAB or Octave:

```shell
cmake -S . -B build -DJDAI_BUILD_SHARED=OFF -DJDAI_BUILD_TESTS=OFF -DJDAI_BUILD_TOOLS=OFF
cmake --build build -j
```

```matlab
cd bindings/matlab
make_jdai('../../build/libjdai.a')
addpath(pwd)                  % with jsonlab on the path too

data = loadbj('scan.bjd');    % jdai does the work
savejson('', data, 'FileName', 'scan.json', 'Compression', 'zlib');
```

`savebj` and `savejson` compress each array as one payload. To shuffle its bytes too, or to store it
in tiles, annotate the data with jsonlab's `jdataencode` first, and save the result as it is:

```matlab
ann = jdataencode(data, 'FormatVersion', 4, 'AnnotateArray', 1, 'Compression', 'zlib', ...
                  'ArrayShuffle', -1, 'ArrayChunks', 'auto');   % for savejson: 'Base64', 1 too
savebj('', ann, 'FileName', 'scan.bjd', 'Compression', '');
```

The methods of the `jdai` class can also be called directly (options as a struct or name/value
pairs; `help jdai`):

```matlab
[data, needdecode] = jdai.loadbj('scan.bjd');
bytes = jdai.savebj('', data, 'Compression', 'zstd');
text = jdai.saveyaml('', data);
z = jdai.zip(uint8(bytes), 'zstd');   % raw bytes, compressed; jdai.unzip(z, 'zstd') gives them back
jdai.threads(4);
jdai.version()
```

`test_jdai` checks the MEX file against jsonlab's `.m` readers and writers (`test_jdai('loadbj')`,
`'loadjson'`, `'savebj'`, `'savejson'`, `'loadmsgpack'`, `'savemsgpack'`, `'loadyaml'`,
`'saveyaml'`, `'mmap'`), and `test_jdai('corners')` its options, files and errors.

## Using jdai in C++ and C

C++ (`#include "jdai/jdai.hpp"`, C++11, link `jdai_static` or `jdai::jdai` in CMake) has a
[nlohmann/json](https://github.com/nlohmann/json)-style interface, `neurojson::jdata`. Code written
for nlohmann/json reads the same, and typed N-D arrays, compression and the binary formats come with
it:

```cpp
#include "jdai/jdai.hpp"
using neurojson::jdata;
using namespace neurojson::literals;

jdata j = {
    {"name", "scan"},
    {"tags", {"a", "b"}},                                    // a list
    {"affine", neurojson::matrix({{1., 0.}, {0., 1.}})},     // a typed 2x2 double array
    {"img", neurojson::zeros<float>({181, 217, 181})},       // a typed N-D array of zeros
    {"spectrum", std::vector<double>(1024)}                  // a typed 1-D array
};
j["meta"]["subject"] = "s01";                                // members are created on assignment
j["tags"].push_back("c");
std::string name = j["name"];                                // or j["name"].get<std::string>()
std::vector<double> s = j["spectrum"];                       // from a typed array or a list
auto img = j["img"].nd<float>();                             // a typed view: img(i, j, k), img.shape()
img(90, 108, 90) = 1.0f;
for (auto& el : j.items()) { el.key(); el.value(); }

std::string text = j.dump(2);                                // JSON (small arrays as plain lists)
std::vector<std::uint8_t> bytes = jdata::to_bjdata(j);       // also to_msgpack, to_ubjson
jdata k = jdata::parse(text), b = jdata::from_bjdata(bytes);
jdata t = R"({"a": [1, 2]})"_jdata;
t.at_path("$.a[1]") = 3;                                     // JSON-Mmap paths, and JSON Pointers: at_pointer("/a/1")

neurojson::SaveOptions o;
o.jdata.compression = "zstd";
o.jdata.shuffle = -1;                                        // byte-shuffle by the element size
o.jdata.chunk_auto = true;                                   // N-D tiles for large arrays
j.save("scan.pmat", o);                                      // format from the file name
jdata back = jdata::load("scan.pmat");
```

Numeric arrays and matrices are written as nested braces. `matrix` (the same function as
`ndarray`) takes the shape from the nesting and the element type from the numbers, promoting
them as numpy does:

```cpp
using neurojson::matrix;

jdata v = matrix({1, 2, 3});                          // int32, 3
jdata m = matrix({{1, 2.5}, {3, 4}});                 // double, 2x2 (any double makes it double)
jdata f = matrix({{1.f, 2.f}, {3.f, 4.f}});           // single, 2x2
jdata c = matrix({{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}); // int32, 2x2x2
jdata u = matrix<std::uint8_t>({{1, 2}, {3, 4}});     // the type given: each number checked to fit
jdata z = neurojson::zeros<float>({64, 64, 64});      // a shape, zero-filled
```

Any `double`, or `float`s mixed with integers, give `double`; `float`s alone `single`; integers
the widest of their types (signed when any is signed, wide enough for the unsigned ones);
booleans `logical`. Variables work as literals do, `{{1}, {2}}` is a 2x1 column, and ragged
braces are an error.

User types convert with a macro, or with `to_jdata`/`from_jdata` functions in their namespace,
as nlohmann/json's `to_json`/`from_json`; a list of them is stored as records (a structure of
arrays in BJData):

```cpp
struct Point { double x, y; std::string label; };
JDAI_DEFINE_TYPE(Point, x, y, label)                          // in Point's namespace

std::vector<Point> pts(1000);
jdata p = pts;                                               // [{"x":..,"y":..,"label":..}, ...]
std::vector<Point> again = p;
```

Where it differs from nlohmann/json, it does so to keep JData's types and arrays:

- numbers keep their C++ type (`int8_t`, `float`, `uint64_t`, ...), as BJData can store it;
  `get<T>()` checks the range (`neurojson::out_of_range`) and the kind (`neurojson::type_error`);
- a container of numbers (`std::vector<double>`, `std::array<int, 3>`, ...) becomes a typed 1-D
  array, not a list of values (`jdata::list(v)` makes a list); `j["v"][3]` on such an array is a
  `type_error`: its elements are read and written through `j["v"].nd<double>()`;
- `dump()` writes real arrays of 1 or 2 dimensions as plain lists, and larger or complex ones as
  JData annotations; `dump(indent, true)` annotates them all, which keeps their element types.

A lookup index makes member access in large objects fast; members keep their insertion order, as
in `nlohmann::ordered_json`. Measured with `bench/bench_cxx_api.cpp` (AMD Ryzen 9 5900X, one thread,
the best of 7 runs, milliseconds; nlohmann/json 3.11.3):

| | `neurojson::jdata` | `nlohmann::json` | `nlohmann::ordered_json` |
|---|---:|---:|---:|
| an object of 100000 members, `j[key] = i` | 11.7 | 16.3 | 12448 |
| 1e6 lookups in an object of 1000 members, `j.at(key)` | 37.8 | 73.2 | 1241 |
| 10000 small documents from initializer lists | 5.8 | 8.0 | 8.6 |
| `std::vector<double>` of 1e6 to a value | 0.23 | 25.1 | 20.3 |
| the value back to `std::vector<double>` | 1.1 | 1.3 | 1.3 |
| the 1e6 doubles to BJData / from BJData | 1.9 / 0.9 | 8.5 / 61.7 | 7.9 / 79.6 |
| parse `citm_catalog.json` / `canada.json` | 3.2 / 10.4 | 7.9 / 23.2 | 12.0 / 23.1 |
| dump `citm_catalog.json` / `canada.json` | 1.2 / 7.3 | 1.2 / 6.7 | 1.2 / 7.0 |

More complete programs are in [examples/](examples/README.md): `hello_jdata.cpp` (documents,
text and BJData), `arrays.cpp` (matrices, volumes, views, compression and tiles, reading single
members back) and `user_types.cpp` (your own types and standard containers); CMake builds them
and `ctest` runs them.

The same library is also reachable at a lower level, in namespace `jdai`: the parsers and writers
with all their options, parsing straight into your own objects (`builder.hpp`), N-D chunk access
(`jdai::ChunkedArray`) and in-place updates of files (`jdai::update`); `include/jdai/jdai.hpp`
documents them.

C (`#include "jdai/jdai.h"`, C99) has the same interface as one constant struct, `JData`, so that
calls read as they do in the other languages:

```c
#include "jdai/jdai.h"

double affine[4][4] = {{1, 0, 0, -90}, {0, 1, 0, -126}, {0, 0, 1, -72}, {0, 0, 0, 1}};

jdai_value* doc = JData.object();
JData.set(doc, "name", JData.string("scan"));             /* set and append take ownership */
JData.set(doc, "age", JData.integer(31));
JData.set(doc, "affine", JData.matrix(JDAI_DOUBLE, 4, 4, affine));   /* a typed 4x4 */
JData.set(doc, "subject", JData.parse("{\"id\": \"s01\"}"));

jdai_save_options o = JData.options();
o.compression = "zstd";
JData.save_with("scan.pmat", doc, &o);                    /* or JData.save(path, doc) */

jdai_value* back = JData.load("scan.pmat");
printf("%s %s\n", JData.as_string(JData.get(back, "name"), NULL),
                  JData.as_string(JData.get(back, "$.subject.id"), NULL));   /* or "/subject/id" */
char* text = JData.dumps(back, 2);                        /* JSON text */
JData.release_buffer(text);
JData.release(back);
JData.release(doc);
```

Functions return NULL, or a negative number, on failure, and `JData.error()` says why. With C11,
`JDAI_VAL(x)` makes a value of `x`'s C type: `JDAI_VAL(31)` an int32, `JDAI_VAL(2.5)` a double,
`JDAI_VAL("text")` a string. Every member of `JData` is also a plain function (`jdai_load`,
`jdai_get`, `jdai_new_matrix`, ...), and C++ code uses `neurojson::jdata` instead (in C++, `jdai` is
a namespace, so the `JData` object is declared for C only). See
[examples/c/hello_jdata.c](examples/c/hello_jdata.c).

N-D arrays go to and come from other libraries as [DLPack](https://dmlc.github.io/dlpack) tensors,
with no copy (`#include "jdai/dlpack.hpp"`; in C, `jdai_to_dlpack`, `jdai_from_dlpack` and their
`_unversioned` forms for DLPack 0.x). A tensor made by `jdai::to_dlpack` keeps the array's memory
alive after the value is gone; one given to `jdai::from_dlpack` is released, through its deleter,
with the last copy of the value. Loaded with `ReadOptions::zero_copy` (C: `JDAI_ZERO_COPY`), the
uncompressed arrays of a BJData file are views of the mapped file; written with
`WriteOptions::align` (C: `jdai_save_options.align`), they are aligned there too:

```cpp
jdai::SaveOptions so;
so.binary.align = 64;                              // no-op padding before each uncompressed array
jdai::save("vol.bjd", doc, so);

jdai::LoadOptions lo;
lo.binary.zero_copy = true;                        // arrays point into the mapped file
DLManagedTensorVersioned* t = jdai::to_dlpack(jdai::load("vol.bjd", lo)["vol"]);
// ... hand t to a consumer, which calls t->deleter(t) when done (the file stays mapped till then)
```

The headers in `include/jdai` document the rest: `value.hpp` and `convert.hpp` (the value and
its conversions), `json.hpp` and `bjdata.hpp` (the parsers and writers), `jdata.hpp` (the
annotations), `codec.hpp` (the codecs), `mmap.hpp` (JSON-Mmap tables), `builder.hpp` (parsing
into your own objects) and `dlpack.hpp` (DLPack tensors).

## Using jdai in Fortran

`bindings/fortran/jdai.f90` is a Fortran 2008 module over the C interface (build it with
`-DJDAI_BUILD_FORTRAN=ON`). Documents are read with their arrays in column-major order, so a JSON
list `[[1,2,3],[4,5,6]]` and an annotated, compressed array of size `[2,3]` both arrive as a
Fortran `a(2,3)`:

```fortran
use jdai
type(jd_value) :: cfg, out
real(8), allocatable :: node(:,:)
character(len=:), allocatable :: id

cfg = jd_load('input.json')
call jd_get(cfg, '$.Session.ID', id)
call jd_get_array(cfg, '$.Mesh.MeshNode', node)
out = jd_object()
call jd_set(out, 'MeshNode', node)
call jd_save('out.jdb', out, compression='zlib')
call jd_free(out)
call jd_free(cfg)
```

See [bindings/fortran/README.md](bindings/fortran/README.md) for the whole interface.

## Using jdai in JavaScript (WebAssembly)

`bindings/wasm` builds jdai with Emscripten (`sh bindings/wasm/build.sh docker`) for browsers and
Node.js 18 or later: `jdai.js`/`jdai.wasm` on one thread, `jdai-mt.js` with threads on
cross-origin isolated pages, and `jdai-api.js`, the JavaScript interface over either. It loads,
saves and converts JSON, BJData, UBJSON and MessagePack with every codec, byte for byte as native
jdai does (YAML is in the `.wasm` but not yet in `jdai-api.js`), and reads parts of large files
without downloading them:

```js
const jd = await jdai.init({ threads: self.crossOriginIsolated });
const v = jd.load(bytes);                                   // N-D arrays as jd.NDArray
const b = jd.save(v, { compression: 'zstd', shuffle: true });

const f = await jd.open('https://example.org/atlas.pmat');  // a URL, a File or a Blob
const meta = await f.get('$.meta');                         // one member, over an HTTP Range request
const pool = await jdai.pool({ script: 'jdai.js' });        // Web Workers that decode tiles
const vol = await f.chunked('$.labels', { pool });          // a chunked array, read tile by tile
const slice = await vol.slice(2, 90);                       // fetches and decodes only its tiles
```

Smaller builds leave out codecs, formats or the writers (219 kB, in 0.2.0, for a read-only
zlib/gzip/zstd build optimized for size). See [bindings/wasm/README.md](bindings/wasm/README.md).

## The jdaiconv command line tool

`jdaiconv` converts between the formats, compressing arrays on the way:

```shell
jdaiconv data.json data.bjd                      # JSON to BJData
jdaiconv -z zstd -s data.bjd data.jdt            # to JSON with zstd-compressed, shuffled arrays
jdaiconv -z zstd -s data.json data.bjd           # to BJData; large arrays in blocks of 256 KiB
jdaiconv -z zlib --chunks auto vol.bnii vol.pmat # N-D tiles
jdaiconv --align 64 vol.bnii vol_aligned.bjd     # uncompressed arrays at multiples of 64 bytes
jdaiconv -p data.bjd                             # a summary of the structure
jdaiconv -v data.bjd                             # only check that it parses
```

`jdaiconv -h` lists the options.

## Compile jdai

The CMake options are

| option | default | builds |
|---|---|---|
| `JDAI_BUILD_SHARED` | `ON` | the shared library, beside the static one |
| `JDAI_BUILD_TOOLS` | `ON` | `jdaiconv` |
| `JDAI_BUILD_TESTS` | `ON` | the C++ and C tests (`ctest`), and the Python tests when the module is built |
| `JDAI_BUILD_PYTHON` | `OFF` | the Python module (needs pybind11 and numpy) |
| `JDAI_BUILD_EXAMPLES` | `ON` | the C++ examples (`examples/cpp`), run by `ctest` with the Python ones (`examples/python`) when the module is built |
| `JDAI_BUILD_FORTRAN` | `OFF` | the Fortran module `jdai` (`libjdai_fortran.a`, `jdai.mod`), its test and example (needs a Fortran 2008 compiler) |
| `JDAI_BUILD_BENCH` | `OFF` | `bench_jdai`, and `bench_cxx_api` (against nlohmann/json when its header is found, or `-DJDAI_NLOHMANN_INCLUDE=dir`) |
| `JDAI_BUILD_FUZZ` | `OFF` | the libFuzzer targets (`tests/fuzz`; needs Clang; `make fuzz` builds and runs them) |
| `JDAI_WITH_LZMA` | `ON` | lzma, lzip and xz (the bundled LZMA SDK); `OFF` leaves them out |
| `JDAI_WITH_LZ4` | `ON` | lz4 and lz4hc (the bundled LZ4); `OFF` leaves them out |
| `JDAI_WITH_LABELAC` | `ON` | the experimental labelac and slabelac codecs; `OFF` leaves them out |
| `JDAI_WITH_ZSTD` | `ON` | zstd (jdai's own coder); `OFF` leaves it out |

A codec left out is reported as missing by `codec::has_method()`, and its functions throw "the lzma
codec is not in this build of jdai". With LZMA, LZ4 and labelac off, `libjdai.a` goes from 2.9 to
2.4 MB, and `jdaiconv` from 1.6 to 1.2 MB.

for example

```shell
cmake -S . -B build -DJDAI_BUILD_PYTHON=ON -DJDAI_BUILD_BENCH=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
PYTHONPATH=build/bindings/python python -m pytest tests/python
```

The CI (`.github/workflows/ci.yml`) checks the formatting (`make pretty`), builds and tests jdai
with GCC (4.8, 5 and current), Clang, AddressSanitizer and UndefinedBehaviorSanitizer on Linux,
Apple Clang on macOS and MSVC and MinGW on Windows, and checks the MEX file against jsonlab in MATLAB and
Octave. It also measures the line coverage of the C++ and Python tests (`make coverage`, with GCC and
gcovr), and fuzzes the readers and the decompressors (`make fuzz`, with Clang). Python wheels are built by `.github/workflows/wheels.yml` (cibuildwheel).

## Performance

### Choosing the options

How an array is stored decides what reading it costs. A compressed array is always decoded
(there is no zero-copy view of compressed data); one compressed as a single payload is decoded
whole even to read one slice; one stored in N-D tiles is decoded only where a read meets it. The
options below are those of the Python module. In C++ they are members of
`neurojson::SaveOptions::jdata` (`compression`, `level`, `shuffle`, `chunks`/`chunk_auto`, `block_bytes`,
`compress_min`; see the example after the table); `jdaiconv` and the C `jdai_save_options`
have most of them (the C interface has no chunk setting yet: its large shuffled arrays are always
stored in blocks, as are `jdaiconv`'s without `--chunks`). In MATLAB and Octave, `savebj` and
`savejson` take `Compression` and `CompressArraySize`; shuffling and chunks are options of
jsonlab's `jdataencode` (see [the MATLAB section](#using-jdai-in-matlab-and-gnu-octave)).

| the data, the need | options | what it gives |
|---|---|---|
| **The default we recommend:** numeric arrays where a small file and fast reads both matter | `.pmat`, `compression="zstd"`, `shuffle=True`, `chunks="auto"` | byte shuffling makes numbers compress much better (256 MiB of noisy doubles: 201 MB instead of 254 MB); tiles of 256 KiB to 1 MiB are decoded on all threads and make slices and blocks cheap |
| Files that jsonlab without zmat, or Python's standard library, must read | `compression="zlib"` (with `shuffle` and `chunks` as above) | jdai's zlib is block-parallel (zlibmt) but its output is a standard zlib stream; within a few percent of zstd's size; single-threaded zstd decodes 10-40% faster, and with 8 threads zlib loads as fast or faster |
| The fastest saves and loads, size second | `compression="lz4"`, `shuffle=True` | 1.5 to 2 times faster than zstd to write; files 2-6% larger |
| Whole arrays, never read in part | `compression="zstd"`, `shuffle=True` | arrays of 1 MiB or more in blocks of 256 KiB, saved and loaded on all threads: the fastest zstd |
| The smallest files (archives) | `compression="zstd"`, `shuffle=True`, `chunks=False` | one payload per array: usually 1-5% smaller than blocks (7% for a smooth int32 array we tried), slower to save and load |
| The fastest reads of large arrays from a local disk or RAM | no compression, `.pmat`, `load(..., view=True)` | arrays are views of the mapped file: no copy, pages read when used (little-endian numeric arrays; complex and logical ones are copied) |
| Slices, lines or blocks of big arrays, updated in place | `chunks={"shape": "auto", "index": True, "slack": 16}`, then `load_region` / `update_region` | the index finds a tile without reading the others; spare bytes after each tile let a changed tile be written back in place |
| Tables: a list of records, or columns | a list of dicts with the same keys (stored as structure-of-arrays columns), `compression="zstd"` or `"lz4"`, `shuffle=True` | string columns with repeated values are stored as enumerations by default: a 1-million-row table takes 5.9 MB, against Parquet's 8.5 MB |
| Label volumes (segmentations, atlases, masks) | `compression="slabelac"`, `chunks="auto"` | lossless, about a third of zlib's size (the NextBrain atlas: 3.4 MB against 11.4 MB); the tiles are decoded on all threads. Readers need the codec: jdai, or jsonlab 3.0.0 or later (now its development version on GitHub) |
| Many small arrays (a few hundred elements each) | no compression (the default `compress_min=300` leaves arrays of up to 300 elements alone) | 10000 arrays of 100 doubles take 8.7 MB uncompressed and 9.9 MB with zstd, which is 3 to 5 times slower |
| Documents of many small values | `.pmat` (BJData with a JSON-Mmap table); `load(..., keys=...)` to read members | one member read in a millisecond from a 25 MB document; `update` rewrites it in place |
| Text that people read or edit | `.jmat`/`.json` with the same options | base64 payloads are a third larger than binary ones, and text is slower to parse |

The recommended default in C++:

```cpp
neurojson::SaveOptions o;
o.jdata.compression = "zstd";                 // or "zlib" for files every reader can open
o.jdata.shuffle = -1;                         // byte-shuffle by the element size
o.jdata.chunk_auto = true;                    // N-D tiles for arrays of 2 MiB or more; without it,
                                              // blocks (o.jdata.block_bytes; 0: one payload)
doc.save("scan.pmat", o);                     // doc: a neurojson::jdata

neurojson::LoadOptions lo;
lo.keys = {"meta", "n"};                      // only these members, through the file's table
neurojson::jdata part = neurojson::jdata::load("scan.pmat", lo);
```

A few rules behind these choices: `chunks` applies only to compressed arrays (without
`compression` it is ignored); `update_region` needs N-D tiles (`chunks` with a shape or
`"auto"`); and `jdai.update` writes a member with the options it is given, not those it was
saved with (tiled arrays keep their tiles), so pass the same `compression`, `shuffle` and
`chunks` again.

### How jdai compares

Measured with `bench/bench_best.py` and `bench/bench_volume.py` on an AMD Ryzen 9 5900X (8 threads
for every library that has them), files on a RAM disk, the best of 3 runs (7 for the volume); times
in milliseconds. Each format is used at its best: HDF5 through h5py (with hdf5plugin's codecs),
Arrow IPC memory-mapped and Parquet through pyarrow, Blosc2 NDim arrays through python-blosc2.
"Load" includes summing the arrays, so that lazily mapped data is read too.

**Eight arrays of 2048 x 2048 doubles (256 MiB, a smooth signal plus noise):**

| format | save | load | read one array | update one array | MB |
|---|---:|---:|---:|---:|---:|
| jdai `.pmat`, uncompressed, `view=True` | 90 | 30 | 3.9 | 4.3 | 268.4 |
| jdai `.pmat`, zstd + shuffle | 210 | 74 | 8.1 | 28 | 201.3 |
| jdai `.pmat`, zstd + shuffle, `chunks=False` | 331 | 91 | 10.7 | 23 | 196.8 |
| jdai `.pmat`, zlib + shuffle | 289 | 71 | 7.9 | 31 | 202.4 |
| jdai `.pmat`, lz4 + shuffle | 131 | 87 | 8.1 | 9.5 | 205.4 |
| HDF5, uncompressed | 92 | 62 | 7.6 | 5.1 | 268.4 |
| HDF5, zstd | 565 | 283 | 36 | 66 | 248.5 |
| HDF5, Blosc2 zstd | 353 | 148 | 19.0 | 38 | 197.1 |
| Arrow IPC, uncompressed | 90 | 28 | 5.4 | 160 | 268.4 |
| Arrow IPC, zstd | 142 | 48 | 29 | 241 | 253.3 |
| Parquet, zstd | 301 | 86 | 13.7 | 401 | 203.7 |
| Blosc2 (python-blosc2), zstd | 568 | 81 | 11.2 | 668 | 199.6 |
| numpy `.npz`, compressed | 7053 | 938 | 118 | 7939 | 242.1 |

The compressed jdai rows are of the default blocks, and of one payload per array where `chunks=False`
is named. A changed array that no longer fits its old place is added at the end of the file, and
the old place is unused until `jdai.repack`.

In blocks, jdai reads one compressed array faster than the other formats, and its zstd files load faster
than all but compressed Arrow, which barely compresses these arrays (253 MB); with one payload, its
files are as small as the smallest here. jdai and HDF5 update an array in the file, where Arrow,
Parquet, Blosc2 and `.npz` write the whole file again. Uncompressed, jdai's views load about as fast as
Arrow's.

**A table of 1 million rows** (int64, two float64, int32, bool, a 20-value category and a
50000-value string column):

| format | save | load all | read one column | MB |
|---|---:|---:|---:|---:|
| jdai `.pmat`, zstd + shuffle | 91 | 97 | 2.5 | 5.9 |
| jdai `.pmat`, uncompressed, `view=True` | 58 | 90 | 0.10 | 32.6 |
| Arrow IPC, zstd | 90 | 975 | 6.8 | 10.9 |
| Parquet, zstd | 155 | 995 | 8.1 | 8.5 |
| HDF5, zstd | 563 | 665 | 9.4 | 95.2 |

"Load all" gives numpy arrays and Python strings; kept as an Arrow table, Arrow's load takes a few
milliseconds. Reading the string column alone, Arrow is faster (54 ms against jdai's 79).

**A 3-D volume (the colin27 atlas, 181 x 217 x 181 float32, 28 MB) in 32^3 tiles:**

| format | save | whole | slice | line | 32^3 block | voxel | update block | update voxel | MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| jdai, zstd, tiles + index + slack | 30 | 7.8 | 0.57 | 0.23 | 0.32 | 0.09 | 2.1 | 0.87 | 13.4 |
| jdai, lz4, tiles + index + slack | 13 | 6.9 | 0.41 | 0.18 | 0.23 | 0.06 | 1.1 | 0.21 | 14.2 |
| jdai, zstd, one payload (`chunks=False`) | 77 | 8.7 | 7.36 | 7.43 | 7.33 | 6.76 | | | 12.5 |
| Blosc2 NDim, zstd level 1 | 102 | 13.5 | 1.93 | 0.51 | 0.55 | 0.25 | 7.5 | 0.47 | 12.4 |
| HDF5, zstd | 44 | 18.2 | 2.49 | 0.59 | 0.87 | 0.28 | 2.3 | 0.49 | 12.6 |

The same volume in one compressed payload costs a full decode for any read. In tiles, jdai reads
the whole volume and every region 1.7 to 4.4 times faster than Blosc2 and HDF5 with the same tile
shape and codec; with zstd, Blosc2 and HDF5 update a single voxel faster.

**Documents of many small values (a 25 MB list of GitHub event records; Python):**

| | save | load | read one member | update one member |
|---|---:|---:|---:|---:|
| jdai `.pmat` | 65 | 138 | 0.97 | 2.6 |
| orjson | 24 | 123 | 142 | 169 |
| msgspec (MessagePack) | 22 | 107 | 128 | 154 |
| pysimdjson (lazy) | | 158 | 23 | |

Loading a whole document takes about as long with every library (the time goes on creating the
Python objects). Saving one from Python objects is where jdai is behind (3 times orjson); reading or
changing one member through the JSON-Mmap table is 25 to 150 times faster than parsing the
document.

### Running the benchmarks

`sh bench/compare.sh` builds jdai and runs the comparison on your machine, against numpy's `.npz`,
HDF5 (h5py, hdf5plugin), Apache Arrow and Parquet (pyarrow), Blosc2, pyjdata, bjdata, orjson and
msgpack, in a Python venv it makes; `--full` adds `bench_best.py`, which the tables above come
from. The CI runs it on every commit and posts the tables on the run's summary page.
[bench/README.md](bench/README.md) describes the scripts, and has earlier runs (November 2026), MATLAB
and Octave included.

## Contribution and Feedback

jdai is an open-source project. This means you can not only use it and modify it as you wish,
but also you can contribute your changes back to jdai so that everyone else can enjoy the
improvement. For anyone who want to contribute, please download the jdai source code from its
source code repository by using the following command:

```shell
git clone https://github.com/NeuroJSON/jdai.git jdai
```

or browse the github site at https://github.com/NeuroJSON/jdai

You can make changes to the files as needed. Once you are satisfied with your changes, and ready
to share them with others, please submit your changes as a "pull request" on github. The project
maintainer, Dr. Qianqian Fang, will review the changes and choose to accept the patch.

Before committing, run `make pretty` from the top of the repository: it formats the C/C++ code
with astyle 3.1, the Python code with black 23.12.1 (100 columns) and the MATLAB/Octave code with
MISS_HIT 0.9.44 (`miss_hit.cfg`), and the CI's format job fails when it would change anything.
After changing the library's sources, run `python3 tools/amalgamate.py` (and `--zlibmt`) to
regenerate the single headers, which `ctest` checks.

We appreciate any suggestions and feedback from you. Please use the NeuroJSON forum to report
any questions you may have regarding jdai:

[NeuroJSON forum](https://github.com/orgs/NeuroJSON/discussions)

Please report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Acknowledgement

jdai's DEFLATE (zlib, gzip) and Zstandard codecs, its parsers and writers are its own. It bundles
the below open-source libraries, unmodified (see `licensing.json`):

1. **LZ4**: https://github.com/lz4/lz4 (version 1.10.0)
   - Copyright (c) 2011-2020, Yann Collet
   - License: BSD 2-Clause License (third_party/lz4/LICENSE)
   - Used for: the lz4 and lz4hc codecs
2. **LZMA SDK**: https://www.7-zip.org/sdk.html (version 26.00)
   - Author: Igor Pavlov
   - License: public domain
   - Used for: the lzma, lzip and xz codecs
3. **Ryu**: https://github.com/ulfjack/ryu
   - Copyright 2018 Ulf Adams
   - License: Apache License 2.0 or Boost Software License 1.0
   - Used for: the shortest decimal text of floating-point numbers in the JSON writer
4. **fast_float**: https://github.com/fastfloat/fast_float (version 6.1.6)
   - Copyright (c) 2021 The fast_float authors (Daniel Lemire and contributors)
   - License: Apache License 2.0, MIT License or Boost Software License 1.0
   - Used for: exact, locale-independent number parsing in the JSON reader
5. **DLPack**: https://github.com/dmlc/dlpack (version 1.1)
   - Copyright the DLPack contributors
   - License: Apache License 2.0 (third_party/dlpack/LICENSE)
   - Used for: the tensor structs of `jdai/dlpack.hpp` (header only)

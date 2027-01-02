# Changes in jdai

The newest release comes first; the [README](README.md) introduces jdai.

## Unreleased

- **Saving over an existing file is safe** — on Linux and macOS, the new file is written next to the old
  one and then takes its name. Before, arrays loaded with `view=True` and saved back to the file they
  came from crashed the program, and the file was lost; a save that failed or was interrupted also lost
  it. Permissions, owner, group and symbolic links are kept. During the save, the disk needs room for
  both files. Files with hard links, access control lists or user attributes, and those in folders that
  take no new files, are still written in place, from a copy in memory. A program killed during a save
  can leave a `<name>.tmp-<number>-<number>` file.
- **Changes in place at any depth** — `update` takes the path of any value (`"$.a.b[2]"`) and moves nested
  values as it moves top-level ones. Before, a nested value that grew had the whole file written again.
  New members go into room before the end of their object; `SaveOptions::member_room` reserves it, and
  `update` makes some when there is none.
- **Parts of uncompressed arrays** — `update_region` writes, and `load_region` reads, only the region;
  both, and `ChunkedArray`, take paths at any depth. `update_region` no longer refuses arrays that are not
  in tiles. New in C++: `load_region` and `update_region`.
- **Arrays that grow** — `resize` (C++ and Python) changes an array's shape. Along the slowest dimension of an
  array in tiles this is done in place: 2000 blocks of 0.8 MB are appended in 8 ms each on average.
- **A value moved twice broke the file for other readers** — when a value outgrew its place a second time,
  its first replacement record was overwritten with a stub, which the JData specification does not allow. jdai
  read such files through their table; readers without one, and `jdata_replace`, did not. Saving the
  file again, or `repack`, repairs it.
- **Arrays of constant tiles** — an array whose tiles were all of one value, saved with constant chunks but no
  chunk index, could not be read back. Files written so are now read.
- **Smaller zstd output for shuffled arrays** — blocks end where the bytes of one significance do, so each kind
  has its own code table: 1 to 3% smaller, at the same speed, on arrays of doubles in chunks of 0.5 MB.
  `codec::zstd_compress` and `CodecOptions` have a new argument `plane` for it.
- **Faster compression** — shuffled arrays compress about 1.5 to 3 times faster in memory with lz4 (8 threads),
  and up to 1.6 times faster with zstd and zlib on regular data: the bytes are shuffled 16 elements at a time
  (SSE2 on x86-64, NEON on 64-bit ARM), and the chunks of an array share their working buffers. The bytes
  written are the same. Saving to a file gains less (256 MiB of noisy doubles with lz4: about 10%), as most of
  that time is spent writing.
- **Faster zstd compression** — levels 1 to 3 (3 is the default) find matches in one pass with small
  tables, and the entropy coder writes 64 bits at a time. Shuffled arrays compress 2 to 4.5 times faster
  at the default level (8 threads, Ryzen 9 5900X). Most files keep their size within 1%; very regular
  data (a linspace, a counter's bit pattern) can come out up to 3 times larger than before, still 25 to
  100 times smaller than the array. The frames are standard zstd; levels 4 and up write the same bytes
  as before.
- **Tiled arrays load faster** — a 181 x 217 x 181 volume in 32^3 tiles decodes in 2.0 ms instead of 4.4 with
  zstd: tiles that share cache lines are decoded by one thread, and their rows are copied inline.
- **lz4 acceleration** — a level below 0 (`compression="lz4", level=-4`) compresses data with little to gain
  faster, into slightly larger files that every LZ4 reader opens. The default is unchanged.
- **Faster saves of large files to a local disk** — on Linux with ext4 or XFS, files of 16 MiB and more are
  filled by several threads at once: 256 MiB of noisy doubles save in 83-95 ms with lz4 instead of 130 ms
  to an NVMe disk, 116 instead of 200 ms over an existing file (AMD Ryzen 9 5900X, 8 threads). Such a file,
  also a new one, is written under a temporary name and renamed when it is complete. Other file systems and
  RAM disks are written as before.
- **Complex arrays load twice as fast** — and compress 1.7 to 2.3 times faster in memory with zstd and lz4: the real and
  imaginary parts are joined and split chunk by chunk, without a second copy of the whole array. The bytes
  written are the same.
- **Builds with Emscripten 7** — `src/zstd.cpp` used `std::string` without including `<string>`.

## jdai 0.3.1 (Master Mace Windu)

A bug fix, for programs that read files they do not trust.

- **Empty arrays from hostile files** — a file of a few bytes can declare an array without elements but
  with a billion empty rows (`1000000000 x 0`). To write it as plain lists, in JSON, MessagePack or
  UBJSON without JData annotations (`--raw`), asked for gigabytes of memory; above 2^20 lists it is now
  an error. With annotations, and as a typed array in BJData, such arrays are read and written as before
  (BJData has no typed booleans: without annotations, those are lists too).

## jdai 0.3.0 (Master Mace Windu)

Faster loads and saves, above all from Python, smaller chunk indexes, and bug fixes; upgrading is
recommended for all users. Times are of a Ryzen 9 5900X with 8 threads.

- **Compressed arrays load faster** — payloads are decompressed where they are in the input, without
  a copy, and large freed buffers are used again. 256 MiB of shuffled doubles load in 44 ms with
  zstd (0.2.3: 74), 44 with zlib (71) and 41 with lz4 (87); one 32 MiB array of them in 4.5-5.3 ms (8).
- **Memory** — freed array buffers of 4 MiB or more are kept for the next arrays, at most 256 MiB of
  them. On Linux the kernel may take that memory back when it runs short. `set_buffer_cache(bytes)`
  (C++ and Python) changes the limit, and 0 turns it off.
- **Documents in Python** — MessagePack is loaded straight into Python objects, as BJData and JSON
  are: a 25 MB list of records in 114 ms (246), `citm_catalog` in 2.4 ms (8.1), `canada` in 5.1 ms
  (20.7). Saving BJData no longer builds a tree first: the same list in 33 ms (65),
  `citm_catalog` in 0.79 ms (6.1), `canada` in 1.4 ms (2.0). The bytes written are the same.
- **Tables** — text and category columns load about 1.4 times faster, and a text column of many
  distinct values no longer takes seconds to save (in C++ too).
- **Chunk indexes of half the size** — `_ArrayChunkIndex_` is written as `uint32` when every offset
  fits, `uint64` otherwise. jdai 0.2.3 reads the new files, finding the tiles by their headers.
- **MessagePack annotations** — as in BJData and JSON, a JData keyword in a map makes an array only when
  it is the map's first member (Python).
- **Wrong text in Python (0.2.2 and 0.2.3)** — loading several documents from one input, each with an
  enumeration, or several tables with `decode=False`, could give a string the text of an earlier
  one. The files are right; load them again.
- **Chunk indexes that do not match** — `load_region` crashed on an index pointing far outside the
  file, and an array loaded with `decode=False` and saved again in Python kept the index of the old
  file. An index is now used only when it ends where the tiles do.
- **Mostly constant volumes** — arrays saved with `chunks={"constants": True}` and lz4 or base64 were
  refused on load ("declares ... bytes, more than its payload can hold") when most tiles held one
  value. The files are right, and load now.
- **Tiles of NaN, of an infinity or of -0.0** — JSON saved with `chunks={"constants": True}` could not be
  loaded when all of a tile was NaN or an infinity ("the encoded length is not a multiple of 4"), and a
  tile of -0.0 came back as 0 in every format. JSON files with NaN or infinity tiles are right, and load now.
- **NaN tiles written as null** — `nonfinite="null"` with `chunks={"constants": True}` stored a tile of NaN or
  of an infinity as null, an empty tile, and it came back as 0. Saving one is now an error (JSON only).
- **jdai inside plugins (Linux, 0.2.2 and 0.2.3)** — a shared library that jdai is linked into, and that
  has more than a little thread-local data of its own, could not be loaded while a program runs
  ("cannot allocate memory in static TLS block"): Python extensions, MEX files, plugins. It loads now.
  The Python wheels, which are not affected, keep the faster access to thread-local data;
  `-DJDAI_TLS_INITIAL_EXEC` turns it on in other builds.
- **Shared libraries built with GCC 5** — they could not be loaded ("undefined symbol: __cpu_model");
  they load now, with a slightly slower zlib checksum. GCC 6 and later are not affected.

## jdai 0.2.3 (Master Qui-Gon Jinn, Update 3)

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

## jdai 0.2.2 (Master Qui-Gon Jinn, Update 2)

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

## jdai 0.2.1 (Master Qui-Gon Jinn)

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

## jdai 0.2.0 (Master Qui-Gon Jinn)

- **Single header** — `single_include/jdai.hpp` is the whole library (C++ and C API) in one file,
  and `single_include/jdai_zlibmt.hpp` the block-parallel zlib/gzip codecs alone, for projects
  without CMake: define `JDAI_IMPLEMENTATION` in one C++ file, include the header everywhere.
  `tools/amalgamate.py` makes them (zlib and gzip by default; zstd, lz4 and labelac on request).
  Defining `JDAI_API` empty beforehand keeps an embedded copy's C functions out of a shared
  library's exports. See [A single header](README.md#a-single-header).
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
  real, integer and complex arrays. See [Using jdai in Fortran](README.md#using-jdai-in-fortran).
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

## jdai 0.1.1

- **Records with integer fields as a structure of arrays** — a list of dicts (or BJData records)
  with integer fields is written as a structure of arrays, as `soa=` asks: an integer column
  takes the smallest type that holds all its values. In 0.1.0, a Python int's own smallest type
  differed from value to value, and such lists were always written as lists of objects (and
  `load(..., soa="columns")` gave them back as records).

## jdai 0.1.0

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

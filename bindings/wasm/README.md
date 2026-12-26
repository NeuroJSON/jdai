# jdai in WebAssembly (proof of concept)

jdai compiled with Emscripten. It loads, saves and converts JSON, BJData, UBJSON and MessagePack,
and loads YAML, with JData annotations, in browsers and Node.js. Its output is byte for byte what
native jdai writes. This build adds three things jda (pure JavaScript) lacks:

- **Every jdai codec:** zlib, gzip, lz4, lz4hc, zstd, lzma, lzip and xz, and the experimental
  labelac and slabelac for label arrays.
- **Partial reads:** open a File, a Blob or a URL with a JSON-Mmap table (.pmat, .jmat, .bmmap,
  .jmmap), and read one value through `File.slice` or an HTTP Range request. A GB-sized file is
  never read whole.
- **Speed:** native-code codecs, with threads when the page allows them.

## Build

```sh
sh bindings/wasm/build.sh docker      # or with em++ on the PATH: sh bindings/wasm/build.sh
```

`bindings/wasm/dist/` then holds the following files:

| File | What it is |
|---|---|
| `jdai.js`, `jdai.wasm` | One thread. Any page of a current browser, and Node.js 18 or later. 930 kB, 365 kB gzipped (0.2.0) |
| `jdai-mt.js`, `jdai-mt.wasm` | Threads (pthreads). Needs a cross-origin isolated page: the server sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. 984 kB, 382 kB gzipped (0.2.0) |
| `jdai-api.js` | The JavaScript interface over either build |

### Smaller builds

`build.sh` takes four settings, which can be combined:

| Setting | Effect | Name suffix |
|---|---|---|
| `CODECS=min` | Keeps zlib, gzip and zstd only: built with `JDAI_NO_LZMA`, `JDAI_NO_LZ4` and `JDAI_NO_LABELAC` (as the CMake options `JDAI_WITH_LZMA`, `JDAI_WITH_LZ4` and `JDAI_WITH_LABELAC` set to `OFF`), so lz4, lzma, lzip, xz, labelac and slabelac are left out along with the LZ4 and LZMA SDK sources | `-min` |
| `LZ4=on` (with `CODECS=min`) | Keeps lz4 and lz4hc as well (`JDAI_NO_LZ4` is not set) | `-minlz4` |
| `LABELAC=on` (with `CODECS=min`) | Keeps labelac and slabelac as well (`JDAI_NO_LABELAC` is not set), for label arrays | `-minlac` (with `LZ4=on`: `-minlz4lac`) |
| `FORMATS=min` | Keeps JSON, BJData and UBJSON only. YAML and MessagePack are left out | `-lean` |
| `WRITERS=off` | Read-only. Only the loading, inspecting and decompressing functions are exported, so the linker drops the writers, the JData encoder and the compressors | `-ro` |
| `OPT=-Oz` | Optimizes for size instead of speed (the default is `-O3`) | (none) |

A left-out codec or format throws, for example "lz4 is not in this build of jdai (built with zlib,
gzip and zstd only)". In a read-only build, `save`, `dumps`, `convert` and `compress` throw,
`jd.readOnly` is true, and `load`, `open` and `decompress` work as in the full build.

The output of a smaller build is the same as the full build's, byte for byte (read-only builds: what
they decode). The `.wasm` sizes, plain and gzipped, as of jdai 0.2.0 (later
versions are a little larger):

| Build | One thread | Threads |
|---|---:|---:|
| full (`jdai`) | 930 kB / 365 kB | 984 kB / 382 kB |
| `-min` | 746 kB / 293 kB | 786 kB / 306 kB |
| `-lean` | 704 kB / 279 kB | 753 kB / 298 kB |
| `-min-lean` | 535 kB / 216 kB | 569 kB / 227 kB |
| `-ro` (read-only, every codec and format) | 474 kB / 195 kB | 506 kB / 206 kB |
| `-min-lean-ro` | 329 kB / 133 kB | 359 kB / 144 kB |
| `-minlz4`, `-minlz4-lean`, `-minlz4-lean-ro` | 798 / 312, 587 / 235, 332 / 134 kB | |
| `-minlac-lean-ro` (labelac and slabelac) | 351 kB / 142 kB | |
| `-min-lean`, `OPT=-Oz` | 338 kB / 153 kB | |
| `-min-lean-ro`, `OPT=-Oz` | 219 kB / 100 kB | |

Leaving codecs, formats or writers out costs no speed. `-Oz` makes saving 1.3–1.5× slower, and
loading zstd and parsing JSON about 1.4× slower; loading zlib is unchanged.

To use a smaller build, pass its factory: `jdai.init({ module: require('./jdai-min-lean.js') })`, or
`module: createJdai` after loading it with `<script>`.

## Use

```html
<script src="jdai.js"></script>          <!-- and/or jdai-mt.js -->
<script src="jdai-api.js"></script>
<script>
(async () => {
  const jd = await jdai.init({ threads: self.crossOriginIsolated });

  const v = jd.load(bytes);                                // any format, JData decoded
  v.vol;                                                   // a jd.NDArray: data, shape, dtype, order, complex
  const b = jd.save(v, { compression: 'zstd', shuffle: true });          // BJData bytes
  const j = jd.convert(b, { format: 'json', compression: 'lzma' });     // no JavaScript values made

  const f = await jd.open(fileFromInput);                  // or a Blob, or a URL
  f.keys();                                                // the members its JSON-Mmap table locates
  const vol = await f.get('vol');                          // reads only that member's bytes
})();
</script>
```

In Node.js, `require('./dist/jdai-api.js')` finds the builds next to it.

| Call | What it does |
|---|---|
| `jdai.init({threads, locateFile})` | Loads a build. `threads: true` picks the pthreads build, and a number also sets the thread count |
| `jd.load(bytes, {format, decode, order, numericArrays, soa})` | Parses and JData-decodes bytes, giving JavaScript values (N-D arrays become `jd.NDArray`, sparse arrays `{sparse, size, i, j, re, im}`) |
| `jd.save(value, {format, compression, level, shuffle, compressMin, compact, keepOrder, soa, indent, floatDigits, encode})` | Serializes a value. Typed arrays, `jd.NDArray`s and BigInts keep their types |
| `jd.dumps(value, {...save options})` | JSON text of a value (a string) |
| `jd.convert(bytes, {from, ...save options})` | Re-encodes from one format or codec to another inside WebAssembly |
| `jd.compress(method, bytes, level)`, `jd.decompress(method, bytes, size)` | Raw codecs |
| `jd.threads(n)`, `jd.version`, `jd.readOnly` | The thread count of jdai's parallel work (set when `n` is given), jdai's version, and whether this is a read-only build |
| `jd.open(src)` → `{table, keys(), paths(), locate(path), get(path), chunked(path, opts)}` | Partial reads through a JSON-Mmap table. `src` is a File, a Blob, a URL, or `{size(), read(offset, length)}`. A file without a table is read whole on the first `get` |
| `f.chunked(path, {cacheBytes, pool})` → `{shape, region(lo, hi), slice(axis, i), prefetch(lo, hi), stats}` | A chunked array (`_ArrayChunks_` with an `_ArrayChunkIndex_`) read tile by tile: a region or slice fetches and decodes only the tiles it meets, and keeps them |
| `jdai.pool({script, wasm, workers})` → `{size, decode(...), close()}` | Workers that each load their own copy of a build (`script`: its `.js` URL in a browser; in Node.js, a path, `jdai.js` by default) and decode tiles in parallel: pass it as `chunked(path, { pool })`. Needs no cross-origin isolation, so it gives the one-thread build threads on any page (up to 8 workers by default) |

## Tests

```sh
sh test/make_fixtures.sh JDAICONV /dev/shm/jdai-wasm-test      # needs a native jdaiconv
node test/run.js /dev/shm/jdai-wasm-test [mt]
node test/bench.js path/to/jdata.cjs path/to/bjdata.cjs          # against jda
node test/serve.js 8765 /wasm=dist /fix=/dev/shm/jdai-wasm-test /jda=.../jsdata/dist \
     /bjd=.../js-bjdata/dist /=test                                # then open /browser.html
```

`run.js` runs 522 checks:

- the zlib, gzip, zmat, xz-utils and zstd reference streams in `tests/reference`;
- 351 conversions that must match native `jdaiconv` byte for byte;
- every codec, chunked arrays, and JSON-Mmap partial reads;
- `chunked()` regions and slices of zstd, labelac and slabelac tiles, on the main thread and in a
  `jdai.pool()`;
- JavaScript values that must survive a round trip in all four formats.

`browser.html` repeats the main checks in a browser, over HTTP Range requests and `Blob.slice`.

## Speed

The data is a smooth 256×256×128 double volume plus a uint8 label volume (72 MiB), byte-shuffled.
Times are the best of 3, in ms, on a 16-core machine; jdai's threaded build used 8 threads.

| | jda | jdai, one thread | jdai, threads |
|---|---:|---:|---:|
| **Chrome 158** | | | |
| save zlib | 1916 (async on Workers: 396) | 451 | 177 |
| load zlib | 281 (async: 162) | 106 | 50 |
| save lz4 | 133 | 81 | 55 |
| load lz4 | 100 | 27 | 25 |
| save zstd | — | 322 | 115 |
| load zstd | — | 37 | 26 |
| **Node.js 22** (jda uses Node's native zlib) | | | |
| save zlib | 1005 (async: 372) | 454 | 180 |
| load zlib | 136 (async: 144) | 114 | 53 |
| save lzma | — | 6756 | 2423 |
| load lzma | — | 983 | 969 |

In a JSON-Mmap test file (.pmat, 682 kB), reading the "labels" member took the first 16 kB for
the table, then 10 kB more, over HTTP Range requests.

Chunked reading, `chunked()` in Node.js 22: one slice of the NextBrain atlas (460×1145×910 uint16
labels in 24×32×32 tiles, slices in tiles not yet decoded), the slowest of the three axes, in ms:

| File | One thread | `jdai.pool()`, 8 workers |
|---|---:|---:|
| zlib + shuffle, 11.4 MB | 25 | 17 |
| labelac, 3.41 MB | 134 | 32 |
| slabelac, 3.40 MB | 77 | 20 |

## Notes and limits

- **Memory:** wasm32 heaps stop at 4 GB, and bytes are copied into and out of the heap, so a
  single array (or one decompressed payload) must fit in that. `_ArrayChunks_` and JSON-Mmap
  partial reads keep each piece small.
- **Threads in a browser:** a finished thread's Web Worker returns to Emscripten's pool only when
  the thread that started it yields to its event loop. So in WebAssembly, jdai keeps its threads
  for later calls (`fork_join` in `src/threads.cpp`) instead of starting new ones. The threaded
  build works on the main thread, but a long call there blocks the page; prefer a Worker.
- **Files:** no file system is built in (`-sFILESYSTEM=0`), so the path-based functions of
  `jdai.h` (`jdai_load_file`, `jdai_save_file`) fail. Use bytes, or `open()` for partial reads.
- **Not exported yet:** YAML is read when the format is sniffed (`format` left out), but
  `format: 'yaml'`, the YAML writer, and a choice of chunks when writing are in the .wasm but not
  in `jdai-api.js`'s options yet. Large arrays saved with `shuffle` are stored in blocks
  (`_ArrayChunks_`), as native jdai stores them from 0.2.3 on.

#!/bin/sh
# Build jdai for WebAssembly with Emscripten (em++ on the PATH, or through the emscripten/emsdk
# Docker image: sh bindings/wasm/build.sh docker). Output in bindings/wasm/dist/:
#   jdai.js + jdai.wasm         one thread; any page of a current browser, and Node.js 18 or later
#   jdai-mt.js + jdai-mt.wasm   threads (pthreads); needs a cross-origin isolated page (COOP/COEP
#                               headers) in a browser, or Node.js 18 or later
#   jdai-api.js                 the JavaScript interface over either
# Smaller builds (the names get a suffix: jdai-min.js, jdai-lean-mt.js, jdai-min-lean.js ...):
#   CODECS=min    zlib, gzip and zstd only: built with JDAI_NO_LZMA, JDAI_NO_LZ4 and
#                 JDAI_NO_LABELAC (CMake: JDAI_WITH_LZMA/LZ4/LABELAC=OFF), without the LZ4 and
#                 LZMA SDK sources; suffix -min
#   LZ4=on        with CODECS=min, keep lz4 and lz4hc too; suffix -minlz4
#   LABELAC=on    with CODECS=min, keep labelac too (label arrays); suffix -minlac (-minlz4lac)
#   FORMATS=min   JSON, BJData and UBJSON only (formats_min.cpp in place of YAML and
#                 MessagePack); suffix -lean
#   WRITERS=off   read-only: only the loading, inspecting and decompressing functions are
#                 exported, so the linker leaves out the writers, encoders and compressors;
#                 suffix -ro
#   OPT=-Oz       optimize for size rather than speed (default -O3)
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

if [ "$1" = docker ]; then
    shift
    mkdir -p /dev/shm/jdai-emcache
    exec docker run --rm -u "$(id -u):$(id -g)" -e EM_CACHE=/emcache -e VARIANTS -e JOBS -e LDEXTRA -e CODECS -e LZ4 -e LABELAC -e FORMATS -e WRITERS -e OPT -v /dev/shm/jdai-emcache:/emcache \
        -v "$root":/src -w /src emscripten/emsdk:4.0.10 sh bindings/wasm/build.sh "$@"
fi

cd "$root"
jobs=${JOBS:-8}
src="src/deflate.cpp src/zstd.cpp src/labelac.cpp src/lzcodecs.cpp src/zmat.cpp src/threads.cpp src/value.cpp
     src/ndops.cpp src/bjdata_read.cpp src/bjdata_write.cpp src/fileio.cpp src/msgpack.cpp src/json.cpp src/yaml.cpp
     src/chunks.cpp src/jdata.cpp src/mmap.cpp src/builder.cpp src/api.cpp src/capi.cpp src/dlpack.cpp src/jdata_class.cpp
     bindings/wasm/jdai_wasm.cpp"
csrc="$(ls third_party/lz4/*.c; ls third_party/lzma-sdk/*.c | grep -v SwapBytes) third_party/ryu/ryu/d2s.c third_party/ryu/ryu/f2s.c"
suffix=
if [ "$CODECS" = min ]; then
    # as CMake's JDAI_WITH_LZMA, JDAI_WITH_LZ4 (unless LZ4=on) and JDAI_WITH_LABELAC off
    csrc="third_party/ryu/ryu/d2s.c third_party/ryu/ryu/f2s.c"
    codecdef="-DJDAI_NO_LZMA -DJDAI_NO_LZ4 -DJDAI_NO_LABELAC"
    suffix=-min
    if [ "$LZ4" = on ]; then
        csrc="$csrc third_party/lz4/lz4.c third_party/lz4/lz4hc.c"
        codecdef="-DJDAI_NO_LZMA -DJDAI_NO_LABELAC"
        suffix=-minlz4
    fi
    if [ "$LABELAC" = on ]; then
        codecdef=$(echo $codecdef | sed 's/ *-DJDAI_NO_LABELAC//')
        suffix=${suffix}lac
    fi
fi
if [ "$FORMATS" = min ]; then
    src=$(echo $src | sed 's|src/yaml.cpp|bindings/wasm/formats_min.cpp|; s|src/msgpack.cpp||')
    suffix=$suffix-lean
fi
if [ "$WRITERS" = off ]; then
    suffix=$suffix-ro
fi
inc="-Iinclude -isystem third_party/dlpack/include -isystem third_party/lz4 -isystem third_party/lzma-sdk -isystem third_party/ryu -isystem third_party/fast_float/include"
exports=$(grep -ohE '^JDAI_API [^(]*\b(jdai_[a-z0-9_]+)\(' include/jdai/jdai.h | sed -E 's/.*\b(jdai_[a-z0-9_]+)\($/_\1/' | grep -v dlpack | sort -u | tr '\n' ',')
exports="${exports}_jw_last_error,_jw_set_threads,_jw_threads,_jw_compress,_jw_decompress,_jw_mmap_table,_jw_chunk_decode,_malloc,_free"
rodef=
if [ "$WRITERS" = off ]; then
    # what builds, saves, serializes or compresses stays unexported (and so is left out)
    exports=$(echo "$exports" | tr ',' '\n' | grep -vE 'save|dumps|to_bjdata|_new_|append|object_set|mutable|_jdai_compress|jw_compress' | tr '\n' ',' | sed 's/,$//')
    rodef=-DJDAI_WASM_READONLY
fi
runtime=HEAPU8,wasmMemory,UTF8ToString,stringToUTF8,lengthBytesUTF8

for variant in ${VARIANTS:-st mt}; do
    obj=bindings/wasm/build/$variant$suffix${OPT:+-${OPT#-}}
    mkdir -p "$obj" bindings/wasm/dist
    # one-thread build: the LZMA SDK must not start its own threads either (Z7_ST)
    if [ $variant = mt ]; then thr="-pthread"; name=jdai$suffix-mt; export_name=createJdaiMt; else thr="-DZ7_ST"; name=jdai$suffix; export_name=createJdai; fi
    flags="${OPT:--O3} -fwasm-exceptions -msimd128 -msse2 $thr $rodef $codecdef"
    # compile in parallel; each object is named after its source
    for f in $src $csrc; do echo "$f"; done | xargs -P "$jobs" -I{} sh -c '
        f={}; o='"$obj"'/$(echo "$f" | tr / _).o
        case "$f" in *.c) em++ -x c -std=c99 -w '"$flags $inc"' -c "$f" -o "$o" ;;
                     *)   em++ -std=c++11 -Wall -Wextra '"$flags $inc"' -c "$f" -o "$o" ;; esac'
    link="-sMODULARIZE=1 -sEXPORT_NAME=$export_name -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB
          -sENVIRONMENT=web,worker,node -sEXPORTED_FUNCTIONS=$exports -sEXPORTED_RUNTIME_METHODS=$runtime
          -sSTACK_SIZE=1MB -sFILESYSTEM=0"
    if [ $variant = mt ]; then link="$link -sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency -sPTHREAD_POOL_SIZE_STRICT=0"; fi
    em++ $flags $link $LDEXTRA $obj/*.o -o bindings/wasm/dist/$name.js
    ls -l bindings/wasm/dist/$name.*
done

cp bindings/wasm/jdai-api.js bindings/wasm/dist/

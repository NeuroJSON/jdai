// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// libFuzzer target (make fuzz): any bytes through each decompressor (the last byte picks it), with
// a 1 MiB output limit. A damaged or hostile stream must be an error (codec::BadData or
// std::invalid_argument), never a memory error, a hang or an allocation far past the limit.

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "jdai/codec.hpp"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    jdai::set_threads(1);    // each fuzzing process on its own core
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    namespace c = jdai::codec;
    const std::size_t limit = std::size_t(1) << 20;

    if (size == 0) {
        return 0;
    }

    const unsigned pick = data[--size];

    try {
        switch (pick % 10) {
            case 0:
                c::zlib_decompress(data, size, limit);
                break;

            case 1:
                c::gzip_decompress(data, size, limit);
                break;

            case 2:
                c::lz4_decompress(data, size, 0, limit);
                break;

            case 3:
                c::lzma_decompress(data, size, limit);
                break;

            case 4:
                c::lzip_decompress(data, size, limit);
                break;

            case 5:
                c::xz_decompress(data, size, limit);
                break;

            case 6:
                c::zstd_decompress(data, size, limit);
                break;

            case 7:
                c::labelac_decompress(data, size, limit);
                break;

            case 8:
                c::slabelac_decompress(data, size, limit);
                break;

            default:
                c::decompress("base64", data, size);
                break;
        }
    } catch (const c::BadData&) {
    } catch (const std::invalid_argument&) {
    }

    return 0;
}

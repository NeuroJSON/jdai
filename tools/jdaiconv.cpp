// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdaiconv.cpp
 * @brief   jdaiconv: convert, validate and summarize JSON, BJData, UBJSON, MessagePack and YAML files
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>

#include "jdai/jdai.hpp"

using namespace jdai;

namespace {

void usage(std::FILE* f) {
    std::fprintf(f,
                 "jdaiconv %s - convert JSON, BJData, UBJSON, MessagePack and YAML (JData annotations decoded and encoded)\n\n"
                 "usage: jdaiconv [options] INPUT [OUTPUT]\n\n"
                 "  INPUT, OUTPUT          file names; '-' for standard input/output\n"
                 "  -f, --from FMT         input format: json, bjdata, ubjson, msgpack, yaml (default: from the\n"
                 "                         file name, else the content)\n"
                 "  -t, --to FMT           output format (default: from the file name, else bjdata)\n"
                 "  -z, --compress METHOD  compress arrays: zlib, gzip, lz4, lz4hc, lzma, lzip, xz, zstd; label\n"
                 "                         arrays: labelac, slabelac (faster to decode; experimental)\n"
                 "  -l, --level N          compression level (default: the method's)\n"
                 "  -m, --min N            compress arrays of more than N elements (default 300)\n"
                 "  -s, --shuffle          byte-shuffle compressed payloads (smaller files for numbers);\n"
                 "                         arrays of 1 MiB or more are then stored in blocks of 256 KiB\n"
                 "      --chunks SHAPE     compress arrays in chunks: N-D tiles (64,64,64), 1-D chunks (N), or\n"
                 "                         auto (tiles of about 256 KiB-1 MiB for arrays of 2 MiB or more)\n"
                 "      --chunk-index      BJData: give chunked arrays an _ArrayChunkIndex_ (the byte offsets\n"
                 "                         of their chunks), for reading single chunks directly\n"
                 "      --chunk-constants  store chunks whose elements are all one value as that number\n"
                 "      --mmap             write a JSON-Mmap table first (the default for .pmat, .jmat, .bmmap\n"
                 "                         and .jmmap files), for reading single members; --no-mmap: never\n"
                 "      --align N          BJData: uncompressed arrays start at multiples of N bytes in the\n"
                 "                         file (no-op padding), for zero-copy views of a mapped file (64)\n"
                 "  -c, --compact          BJData/MessagePack: whole numbers in the smallest integer type (as savebj)\n"
                 "  -i, --indent N         JSON indentation: 0 compact (default), N spaces, -1 a tab\n"
                 "      --soa MODE         BJData lists of records: col (default), row, off\n"
                 "      --row-major        store column-major arrays in row-major order\n"
                 "      --raw              do not decode or encode JData annotations\n"
                 "  -n, --numeric-arrays   JSON input: rectangular lists of numbers as N-D arrays (so\n"
                 "                         they can be compressed and stored typed)\n"
                 "  -v, --validate         only check that INPUT parses (exit status 0 when it does)\n"
                 "  -p, --print            print a summary of INPUT's structure\n"
                 "  -V, --version          print the version\n"
                 "  -h, --help             print this help\n",
                 version());
}

std::string kind_text(const Value& v) {
    switch (v.kind()) {
        case Value::Null:
            return "null";

        case Value::Bool:
            return v.as_bool() ? "true" : "false";

        case Value::Number: {
            char b[64];

            if (dtype_is_signed(v.dtype())) {
                std::snprintf(b, sizeof b, "%s %lld", dtype_name(v.dtype()), static_cast<long long>(v.as_int64()));
            } else if (dtype_is_integer(v.dtype()) || v.dtype() == DType::Byte) {
                std::snprintf(b, sizeof b, "%s %llu", dtype_name(v.dtype()), static_cast<unsigned long long>(v.as_uint64()));
            } else {
                std::snprintf(b, sizeof b, "%s %.17g", dtype_name(v.dtype()), v.as_double());
            }

            return b;
        }

        case Value::String: {
            const std::string& s = v.str();
            return "string \"" + (s.size() > 40 ? s.substr(0, 37) + "..." : s) + "\"";
        }

        case Value::BigNum:
            return "bignum " + v.str();

        case Value::Array:
            return "array [" + std::to_string(v.size()) + "]";

        case Value::Object:
            return "object {" + std::to_string(v.size()) + "}";

        case Value::ND: {
            const NDArray& a = v.nd();
            std::string d;

            for (std::size_t k = 0; k < a.dims.size(); ++k) {
                d += (k ? "x" : "") + std::to_string(a.dims[k]);
            }

            return std::string(a.complex ? "complex " : "") + dtype_name(a.dtype) + " array " + d +
                   (a.order == Order::ColMajor && !a.order_free() ? " (column-major)" : "");
        }

        case Value::Ext:
            return "extension type " + std::to_string(v.ext().type) + ", " + std::to_string(v.ext().bytes.size()) + " bytes";
    }

    return "?";
}

void print_tree(const Value& v, const std::string& name, int level, int maxlevel) {
    std::printf("%*s%s%s\n", 2 * level, "", name.empty() ? "" : (name + ": ").c_str(), kind_text(v).c_str());

    if (level >= maxlevel) {
        return;
    }

    const std::size_t limit = 20;

    if (v.is_object()) {
        for (std::size_t k = 0; k < v.size() && k < limit; ++k) {
            print_tree(v.members()[k].second, v.members()[k].first, level + 1, maxlevel);
        }

        if (v.size() > limit) {
            std::printf("%*s... %zu more\n", 2 * (level + 1), "", v.size() - limit);
        }
    } else if (v.is_array()) {
        for (std::size_t k = 0; k < v.size() && k < limit; ++k) {
            print_tree(v.array_items()[k], "[" + std::to_string(k) + "]", level + 1, maxlevel);
        }

        if (v.size() > limit) {
            std::printf("%*s... %zu more\n", 2 * (level + 1), "", v.size() - limit);
        }
    }
}

bool need_arg(int k, int argc, const char* opt) {
    if (k + 1 >= argc) {
        std::fprintf(stderr, "jdaiconv: %s needs a value\n", opt);
        return false;
    }

    return true;
}

} // namespace

int main(int argc, char** argv) {
    LoadOptions lo;
    SaveOptions so;
    so.binary.keep_order = true;
    bool validate = false, print = false, raw = false;
    std::string in, out;

    for (int k = 1; k < argc; ++k) {
        const std::string a = argv[k];

        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        } else if (a == "-V" || a == "--version") {
            std::printf("jdaiconv %s\n", version());
            return 0;
        } else if (a == "-f" || a == "--from" || a == "-t" || a == "--to") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            Format f;

            if (!format_from_name(argv[++k], f)) {
                std::fprintf(stderr, "jdaiconv: unknown format '%s'\n", argv[k]);
                return 2;
            }

            (a == "-f" || a == "--from" ? lo.format : so.format) = f;
        } else if (a == "-z" || a == "--compress") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            so.jdata.compression = argv[++k];

            if (!codec::has_method(so.jdata.compression.c_str()) || so.jdata.compression == "base64") {
                const std::string& m = so.jdata.compression;
                const bool left_out = m == "lz4" || m == "lz4hc" || m == "lzma" || m == "lzip" || m == "xz" || m == "labelac" || m == "slabelac";
                std::fprintf(stderr, left_out ? "jdaiconv: the %s codec is not in this build of jdai\n" : "jdaiconv: unknown compression method '%s'\n",
                             argv[k]);
                return 2;
            }
        } else if (a == "-l" || a == "--level") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            so.jdata.level = std::atoi(argv[++k]);
        } else if (a == "-m" || a == "--min") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            so.jdata.compress_min = std::strtoull(argv[++k], nullptr, 10);
        } else if (a == "--chunks") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            const std::string c = argv[++k];
            so.jdata.chunks.clear();
            so.jdata.chunk_auto = c == "auto";

            for (std::size_t at = 0; !so.jdata.chunk_auto && at <= c.size();) {
                std::size_t end = c.find_first_of(",x", at);
                end = end == std::string::npos ? c.size() : end;
                char* stop = nullptr;
                const std::string part = c.substr(at, end - at);
                const unsigned long long n = std::strtoull(part.c_str(), &stop, 10);

                if (part.empty() || *stop || n == 0) {
                    std::fprintf(stderr, "jdaiconv: --chunks takes 'auto' or a shape such as 64,64,64\n");
                    return 2;
                }

                so.jdata.chunks.push_back(n);
                at = end + 1;
            }
        } else if (a == "--chunk-index") {
            so.jdata.chunk_index = true;
        } else if (a == "--chunk-constants") {
            so.jdata.chunk_constants = true;
        } else if (a == "--mmap") {
            so.mmap = SaveOptions::MmapOn;
        } else if (a == "--no-mmap") {
            so.mmap = SaveOptions::MmapOff;
        } else if (a == "-s" || a == "--shuffle") {
            so.jdata.shuffle = -1;
        } else if (a == "--align") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            const long n = std::atol(argv[++k]);

            if (n < 0 || n > 65536) {
                std::fprintf(stderr, "jdaiconv: --align takes 0 to 65536 bytes\n");
                return 2;
            }

            so.binary.align = static_cast<std::size_t>(n);
        } else if (a == "-c" || a == "--compact") {
            so.binary.compact = true;
        } else if (a == "-i" || a == "--indent") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            const int n = std::atoi(argv[++k]);
            so.json.indent = n < 0 ? std::string("\t") : std::string(static_cast<std::size_t>(n), ' ');
        } else if (a == "--soa") {
            if (!need_arg(k, argc, a.c_str())) {
                return 2;
            }

            const std::string m = argv[++k];
            so.binary.soa = m == "row" ? WriteOptions::SoARow : m == "off" ? WriteOptions::SoAOff : WriteOptions::SoAColumn;
        } else if (a == "--row-major") {
            so.binary.keep_order = false;
            so.jdata.keep_order = false;
        } else if (a == "-n" || a == "--numeric-arrays") {
            lo.json.numeric_arrays = true;
        } else if (a == "--raw") {
            raw = true;
        } else if (a == "-v" || a == "--validate") {
            validate = true;
        } else if (a == "-p" || a == "--print") {
            print = true;
        } else if (a.size() > 1 && a[0] == '-' && a != "-") {
            std::fprintf(stderr, "jdaiconv: unknown option '%s' (see --help)\n", a.c_str());
            return 2;
        } else if (in.empty()) {
            in = a;
        } else if (out.empty()) {
            out = a;
        } else {
            std::fprintf(stderr, "jdaiconv: too many file names\n");
            return 2;
        }
    }

    if (in.empty() || (out.empty() && !validate && !print)) {
        usage(stderr);
        return 2;
    }

    lo.decode = !raw;
    so.encode = !raw;
    so.jdata.keep_order = so.binary.keep_order;

    try {
        Value v;

        if (in == "-") {
            const std::string bytes((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
            v = load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), lo);
        } else {
            v = load(in, lo);
        }

        if (validate) {
            std::printf("%s: ok\n", in.c_str());
        }

        if (print) {
            print_tree(v, std::string(), 0, 4);
        }

        if (!out.empty()) {
            if (out == "-") {
                if (so.format == Format::Auto) {
                    so.format = Format::JSON;   // text on the terminal
                }

                if (so.format == Format::JSON) {
                    so.json.final_newline = true;
                }

                const std::string b = save_bytes(v, so);
                std::fwrite(b.data(), 1, b.size(), stdout);
            } else {
                if (so.format == Format::JSON || (so.format == Format::Auto && format_of_path(out) == Format::JSON)) {
                    so.json.final_newline = true;
                }

                save(out, v, so);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "jdaiconv: %s\n", e.what());
        return 1;
    }

    return 0;
}

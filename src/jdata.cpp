// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdata.cpp
 * @brief   JData annotations: decoding (jdata_decode) and encoding (jdata_encode)
 *
 * Ported from mimagen's jdatadecode/jdataencode (mima_jdata.cpp) and the array decoder of its
 * native files (mima_native.cpp: decode_array, decode_numeric_pure), onto jdai values. As there,
 * compressed payloads are inflated straight into the result's memory (unshuffled on the way);
 * unlike there, arrays keep the memory order they were stored in (row-major unless _ArrayOrder_
 * says otherwise) instead of being permuted to column-major, so a row-major payload needs no
 * transpose unless the caller asks for one.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "jdai/codec.hpp"
#include "jdai/jdata.hpp"
#include "bits.hpp"
#include "chunks.hpp"
#include "ndops.hpp"
#include "threads.hpp"

namespace jdai {

const Value* jdata_field(const Value& obj, const char* keyword) {
    if (!obj.is_object()) {
        return nullptr;
    }

    const Value* v = obj.find(keyword);

    if (v) {
        return v;
    }

    // jsonlab's encodevarname forms of a leading '_': x0x5F_ (MATLAB) and x_ (Octave)
    v = obj.find(std::string("x0x5F") + keyword);
    return v ? v : obj.find(std::string("x") + keyword);
}

namespace {

[[noreturn]] void bad(const std::string& what) {
    throw Error("jdata: " + what);
}

bool truthy(const Value* v) {
    if (!v) {
        return false;
    }

    if (v->is_bool() || v->is_number()) {
        return v->as_bool();
    }

    if (v->is_ndarray()) {
        return v->nd().numel() > 0 && v->nd().get(0) != 0;
    }

    if (v->is_array() && v->size() == 1) {
        return truthy(&v->array_items()[0]);  // [true], as jsonlab's SingletArray writes a flag
    }

    return false;
}

std::string text_of(const Value* v) {
    return v && v->is_string() ? v->str() : std::string();
}

/** @brief _ArrayZipType_ as one name, or several codecs (a list) joined by commas, first to last;
 *  "" when missing or not text */
std::string method_of(const Value* v) {
    if (v && v->is_array()) {
        std::string m;

        for (std::size_t k = 0; k < v->size(); ++k) {
            const Value& x = v->array_items()[k];

            if (!x.is_string() || x.str().empty()) {
                return std::string();
            }

            m += (k ? "," : "") + x.str();
        }

        return m;
    }

    return text_of(v);
}

/** @brief The codecs of a method_of name, first (the last applied) to last */
std::vector<std::string> methods_of(const std::string& m) {
    std::vector<std::string> r;
    std::size_t at = 0;

    while (at <= m.size()) {
        const std::size_t c = m.find(',', at);
        r.push_back(m.substr(at, c == std::string::npos ? std::string::npos : c - at));

        if (c == std::string::npos) {
            break;
        }

        at = c + 1;
    }

    return r;
}

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) {
    return b && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

/** @brief How many numbers numbers() would give for v, without making them */
std::uint64_t number_count(const Value& v) {
    if (v.is_ndarray()) {
        return sat_mul(v.nd().numel(), v.nd().complex ? 2 : 1);
    }

    if (v.is_array()) {
        if (JDAI_UNLIKELY(stack_low())) {   // (a list: on a new stack when this one runs low)
            return stack_hop([&]() {
                return number_count(v);
            });
        }

        std::uint64_t n = 0;

        for (const Value& x : v.array_items()) {
            n = sat_add(n, number_count(x));
        }

        return n;
    }

    return v.is_null() || v.is_object() ? 0 : 1;
}

/** @brief At least the bytes of the payload(s) in _ArrayZipData_: a string's text (Base64 text
 *  is longer than its bytes), an NDArray's bytes, 8 per number; a list of chunks, their sum */
std::uint64_t payload_bound(const Value& z) {
    if (z.is_ndarray()) {
        return z.nd().nbytes();
    }

    if (z.is_string()) {
        return z.str().size();
    }

    if (z.is_array()) {
        if (JDAI_UNLIKELY(stack_low())) {   // (a list: on a new stack when this one runs low)
            return stack_hop([&]() {
                return payload_bound(z);
            });
        }

        std::uint64_t n = 0;

        for (const Value& x : z.array_items()) {
            n = sat_add(n, payload_bound(x));
        }

        return n;
    }

    return z.is_null() || z.is_object() ? 0 : 8;
}

/** @brief The most a codec's output can exceed its input (deflate's 1032:1, LZ4's 255:1; zstd
 *  and LZMA have no such bound but are held to generous ones), or 0 for no check */
std::uint64_t codec_ratio(const std::string& method) {
    if (method == "zlib" || method == "gzip" || method == "deflate") {
        return 1032;
    }

    if (method == "lz4" || method == "lz4hc") {
        return 255;
    }

    if (method == "zstd") {
        return 65536;
    }

    if (method == "lzma" || method == "xz" || method == "lzip") {
        return std::uint64_t(1) << 20;
    }

    return method == "base64" || method == "identity" ? 1 : 0;
}

/**
 * @brief An error, before the array is allocated, when its declared size is more than its data
 *  can fill: fewer numbers in _ArrayData_ than the elements declared, or more bytes than the
 *  compressed payload can expand to (plus 1 MiB, and the bytes of its tiles of one value).
 *  Without it a few bytes of text claiming a 4 GB array allocate (and touch) 4 GB before the
 *  mismatch is found.
 */
void plausible_size(std::size_t total, std::uint64_t count, DType dt, const Value* data, const Value* zd, const std::string& method,
                    std::uint64_t constant) {
    if (zd) {
        const std::uint64_t ratio = codec_ratio(method);

        if (!ratio) {
            // several codecs, or label arrays (whose streams have no bound): only that each is known,
            // for an unknown one to be refused before the array is allocated
            try {
                for (const std::string& m : methods_of(method)) {
                    codec::decompress(m.c_str(), nullptr, 0);
                }
            } catch (const std::invalid_argument& e) {
                bad(e.what());
            }

            return;
        }

        const std::uint64_t n = payload_bound(*zd);

        if (total > sat_add(sat_add(sat_mul(n, ratio), constant), std::uint64_t(1) << 20)) {
            bad("a compressed array declares " + std::to_string(total) + " bytes, more than its " + std::to_string(n) + "-byte " + method +
                " payload can hold");
        }
    } else if (data && dt != DType::Char && number_count(*data) < count) {
        // (char data may be text: one string for many code units)
        bad("array data have the wrong number of elements");
    }
}

/** @brief Whether a payload may stop short of the size it declares by more than deflate's ratio
 *  (zstd, LZMA): its array is then allocated untouched, so memory is used only as it is filled */
bool loose_size(std::size_t total, const Value* zd, const std::string& method) {
    return zd && method != "zlib" && method != "gzip" && method != "deflate" && method != "lz4" && method != "lz4hc" && method != "base64" &&
           total > sat_mul(payload_bound(*zd), 1032);
}

/** @brief Memory left untouched until it is written (the default allocator touches large arrays'
 *  pages up front, on threads, to fill them faster) */
class UntouchedAllocator : public Allocator {
  public:
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) {
        Buffer b;
        std::uint8_t* raw = static_cast<std::uint8_t*>(std::malloc(nbytes + 64));

        if (!raw) {
            // (declared by a small payload, which most likely does not hold it: an error of the file)
            bad("not enough memory for the " + std::to_string(nbytes) + " bytes a compressed array declares");
        }

        b.owner = std::shared_ptr<void>(raw, std::free);
        b.data = raw + (64 - (reinterpret_cast<std::uintptr_t>(raw) & 63));
        b.size = nbytes;
        return b;
    }
};

/** @brief Memory for an array decoded in chunks: its pages are faulted in by the threads that decode
 *  the chunks, as they write them, not by a pass over the whole array before */
class ChunkAllocator : public Allocator {
  public:
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) {
        return allocate_buffer(nbytes, false);
    }
};

/** @brief Numbers of a list, an NDArray or a scalar, in memory (row-major) order */
void numbers(const Value& v, std::vector<double>& out) {
    if (v.is_number() || v.is_bool()) {
        out.push_back(v.as_double());
    } else if (v.is_ndarray()) {
        const NDArray a = v.nd().order == Order::RowMajor || v.nd().order_free() ? v.nd() : v.nd().to_order(Order::RowMajor);
        const std::uint64_t n = a.numel() * (a.complex ? 2 : 1);
        const std::size_t es = dtype_size(a.dtype);

        for (std::uint64_t k = 0; k < n; ++k) {
            NDArray one;
            one.dtype = a.dtype;
            one.dims.assign(1, 1);
            one.buf.data = const_cast<std::uint8_t*>(a.bytes() + static_cast<std::size_t>(k) * es);
            out.push_back(one.get(0));
        }
    } else if (v.is_array()) {
        if (JDAI_UNLIKELY(stack_low())) {   // (a list: on a new stack when this one runs low)
            stack_hop([&]() {
                numbers(v, out);
            });
            return;
        }

        for (std::size_t k = 0; k < v.size(); ++k) {
            numbers(v.array_items()[k], out);
        }
    } else if (v.is_string()) {
        const std::string& s = v.str();
        out.push_back(s == "_NaN_" ? std::numeric_limits<double>::quiet_NaN() : s == "_Inf_" || s == "+_Inf_" ? std::numeric_limits<double>::infinity() :
                      s == "-_Inf_" ? -std::numeric_limits<double>::infinity() : (bad("a non-numeric string in array data"), 0.0));
    } else if (!v.is_null()) {
        bad("array data must be numbers");
    }
}

/** @brief The bits of 64-bit integers in a list (exact for integer-typed numbers; saturating casts of others) */
void exact_ints(const Value& v, bool sign, std::vector<std::uint64_t>& out) {
    if (v.is_number() && dtype_is_integer(v.dtype())) {
        const bool src_signed = dtype_is_signed(v.dtype());

        if (sign) {
            const std::int64_t i = src_signed ? v.as_int64()
                                   : static_cast<std::int64_t>(std::min<std::uint64_t>(v.as_uint64(), static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));
            out.push_back(static_cast<std::uint64_t>(i));
        } else {
            out.push_back(src_signed && v.as_int64() < 0 ? 0 : v.as_uint64());
        }
    } else if (v.is_array()) {
        if (JDAI_UNLIKELY(stack_low())) {   // (a list: on a new stack when this one runs low)
            stack_hop([&]() {
                exact_ints(v, sign, out);
            });
            return;
        }

        for (std::size_t k = 0; k < v.size(); ++k) {
            exact_ints(v.array_items()[k], sign, out);
        }
    } else if (v.is_ndarray()) {
        const NDArray& a = v.nd();
        const NDArray c = nd::cast(a.order == Order::RowMajor || a.order_free() ? a : a.to_order(Order::RowMajor), sign ? DType::Int64 : DType::UInt64);
        const std::uint64_t* q = c.data<std::uint64_t>();
        out.insert(out.end(), q, q + c.numel() * (c.complex ? 2 : 1));
    } else {
        std::vector<double> d;
        numbers(v, d);
        NDArray src;
        src.dtype = DType::Double;
        src.dims.assign(1, d.size());
        src.buf.data = reinterpret_cast<std::uint8_t*>(d.data());
        const std::size_t at = out.size();
        out.resize(at + d.size());
        nd::convert(src.bytes(), DType::Double, reinterpret_cast<std::uint8_t*>(out.data() + at), sign ? DType::Int64 : DType::UInt64, d.size());
    }
}

std::vector<std::uint64_t> uint_list(const Value* v, const char* what) {
    std::vector<double> d;

    if (v) {
        numbers(*v, d);
    }

    std::vector<std::uint64_t> r;

    for (std::size_t k = 0; k < d.size(); ++k) {
        if (!(d[k] >= 0) || d[k] != std::floor(d[k]) || d[k] > 9007199254740992.0) {
            bad(std::string(what) + " must hold nonnegative integers");
        }

        r.push_back(static_cast<std::uint64_t>(d[k]));
    }

    return r;
}

/** @brief Whether v is one value for a whole tile (a constant chunk, or _ArrayFillValue_): a number, a
 *  boolean, or the string that JSON has for NaN or an infinity (no Base64 text holds a '_'); d: it */
bool constant_value(const Value& v, double& d) {
    if (v.is_number()) {
        d = v.as_double();
    } else if (v.is_bool()) {
        d = v.as_bool() ? 1 : 0;
    } else if (v.is_string() && (v.str().size() == 5 || v.str().size() == 6)) {
        const std::string& s = v.str();

        if (s == "_NaN_") {
            d = std::numeric_limits<double>::quiet_NaN();
        } else if (s == "_Inf_" || s == "+_Inf_") {
            d = std::numeric_limits<double>::infinity();
        } else if (s == "-_Inf_") {
            d = -std::numeric_limits<double>::infinity();
        } else {
            return false;
        }
    } else {
        return false;
    }

    return true;
}

/** @brief The bytes that the constant tiles of a chunked payload fill, at least (tiles at the
 *  array's end may be smaller): one value (see constant_value) or null in the list stands for a
 *  whole tile of _ArrayChunks_ elements, whatever its own size */
std::uint64_t constant_bytes(const Value& zd, const Value* chunks, const std::vector<std::uint64_t>& size, std::size_t elem) {
    if (!chunks || !zd.is_array()) {
        return 0;
    }

    std::uint64_t n = 0;
    double d = 0;

    for (const Value& x : zd.array_items()) {
        n += x.is_null() || constant_value(x, d);
    }

    if (n) {
        const std::vector<std::uint64_t> cs = uint_list(chunks, "_ArrayChunks_");
        n = sat_mul(n, elem);

        for (std::uint64_t d : cs) {
            n = sat_mul(n, d);
        }

        // N-D tiles may leave out the last dimensions, which they span; one number is a count of elements
        for (std::size_t k = cs.size(); cs.size() > 1 && k < size.size(); ++k) {
            n = sat_mul(n, size[k]);
        }
    }

    return n;
}

std::uint64_t product(const std::vector<std::uint64_t>& d) {
    std::uint64_t n = 0;

    if (!bits::dims_product(d, n)) {
        bad("array dimensions are too large");
    }

    return n;
}

/** @brief A payload's bytes: a byte array in place, base64 text decoded, or a list of numbers */
struct Payload {
    codec::Bytes own;
    const std::uint8_t* p = nullptr;
    std::size_t n = 0;
    bool text = false;                      ///< JSON's Base64 text, decoded here
};

void payload_of(const Value& z, Payload& out) {
    if (z.is_ndarray() && dtype_size(z.nd().dtype) == 1 && !z.nd().complex) {
        out.p = z.nd().bytes();
        out.n = z.nd().nbytes();
        return;
    }

    if (z.is_string()) {
        out.text = true;
        out.own = codec::base64_decode(reinterpret_cast<const std::uint8_t*>(z.str().data()), z.str().size());
    } else if (z.kind() == Value::BigNum) {
        // a byte stream written as H by earlier JData drafts (now [$B): its bytes as they are
        out.own.assign(z.str().begin(), z.str().end());
    } else if (z.is_null()) {
        out.own.clear();
    } else {
        std::vector<double> d;
        numbers(z, d);
        out.own.resize(d.size());

        for (std::size_t k = 0; k < d.size(); ++k) {
            out.own[k] = static_cast<std::uint8_t>(bits::to_i64(d[k]) & 0xFF);
        }
    }

    out.p = out.own.data();
    out.n = out.own.size();
}

/** @brief Decompress one payload into dst (exactly size bytes), unshuffling elements of shuffle bytes */
void inflate_into(const std::string& method, const Payload& z, std::uint8_t* dst, std::size_t size, std::size_t shuffle,
                  std::size_t expected_total) {
    const bool sh = shuffle > 1 && size % shuffle == 0;

    if (method.find(',') != std::string::npos) {
        // several codecs: decoded from the first (left-most, the last applied) to the last. In
        // JSON, a list starting with base64 stores that codec's text as the string, so the one
        // Base64 decode of the string was that codec's own
        std::vector<std::string> ms = methods_of(method);

        if (z.text && ms.size() > 1 && ms[0] == "base64") {
            ms.erase(ms.begin());
        }

        try {
            codec::Bytes u(z.p, z.p + z.n);

            for (std::size_t k = 0; k < ms.size(); ++k) {
                codec::CodecOptions co;
                co.expected = k + 1 == ms.size() ? expected_total : 0;
                u = codec::decompress(ms[k].c_str(), u.data(), u.size(), co);
            }

            if (u.size() != size) {
                bad("a compressed array has the wrong size");
            }

            if (size) {
                if (sh) {
                    codec::unshuffle_bytes(u.data(), dst, size / shuffle, shuffle);
                } else {
                    std::memcpy(dst, u.data(), size);
                }
            }
        } catch (const codec::BadData& e) {
            bad(std::string("a compressed array is damaged: ") + e.what());
        } catch (const std::invalid_argument& e) {
            bad(e.what());
        }

        return;
    }

    try {
        if (method == "zlib" && size) {
            if (!codec::zlib_decompress_into(z.p, z.n, dst, size, sh ? shuffle : 0)) {
                bad("a compressed array has the wrong size");
            }

            return;
        }

        if (method == "zstd" && size) {
            if (!codec::zstd_decompress_into(z.p, z.n, dst, size, sh ? shuffle : 0)) {
                bad("a compressed array has the wrong size");
            }

            return;
        }

        if ((method == "lz4" || method == "lz4hc") && size) {
            // straight into dst (or into huge-page scratch to unshuffle from): no zero-filled
            // copy of the whole payload first
            if (!sh) {
                if (!codec::lz4_decompress_into(z.p, z.n, dst, size)) {
                    bad("a compressed array has the wrong size or is damaged");
                }

                return;
            }

            const Buffer tmp = allocate_scratch(size);

            if (!codec::lz4_decompress_into(z.p, z.n, tmp.data, size)) {
                bad("a compressed array has the wrong size or is damaged");
            }

            codec::unshuffle_bytes(tmp.data, dst, size / shuffle, shuffle);
            return;
        }

        codec::CodecOptions co;
        co.expected = expected_total;
        codec::Bytes u;

        if (method == "base64") {
            // the codec's Base64 text: in JSON, the string itself (whose Base64 decode has given
            // the array's bytes already); BJData, or a JSON payload encoded twice (by earlier
            // jdai), gives the text, decoded here
            try {
                u = codec::decompress(method.c_str(), z.p, z.n, co);
            } catch (const codec::BadData&) {
                u.clear();
            }

            if (u.size() != size && z.n == size) {
                u.assign(z.p, z.p + z.n);
            }
        } else {
            u = codec::decompress(method.c_str(), z.p, z.n, co);
        }

        if (u.size() != size) {
            bad("a compressed array has the wrong size");
        }

        if (!size) {
            return;
        }

        if (sh) {
            codec::unshuffle_bytes(u.data(), dst, size / shuffle, shuffle);
        } else {
            std::memcpy(dst, u.data(), size);
        }
    } catch (const codec::BadData& e) {
        bad(std::string("a compressed array is damaged: ") + e.what());
    } catch (const std::invalid_argument& e) {
        bad(e.what());
    }
}

/** @brief n bytes of elements of type dt, each equal to v */
void constant_fill(std::uint8_t* dst, std::size_t n, std::size_t es, DType dt, double v) {
    std::uint8_t one[16] = {0};
    nd::convert(reinterpret_cast<const std::uint8_t*>(&v), DType::Double, one, dt, 1);
    bool zero = true;

    for (std::size_t k = 0; k < es; ++k) {
        zero = zero && one[k] == 0;
    }

    if (zero) {
        std::memset(dst, 0, n);
        return;
    }

    for (std::size_t k = 0; k + es <= n; k += es) {
        std::memcpy(dst + k, one, es);
    }
}

/** @brief A buffer that grows and is not cleared */
struct Room {
    std::unique_ptr<std::uint8_t[]> data;
    std::size_t size = 0;

    std::uint8_t* get(std::size_t n) {
        if (n > size || !data) {
            data.reset();
            data.reset(new std::uint8_t[std::max<std::size_t>(n, 1)]);
            size = n;
        }

        return data.get();
    }
};

/** @brief What compressing or decoding one chunk needs besides its result, used again for the next chunk */
struct Scratch {
    Room tile, shuffled, packed;
};

/** @brief The Scratches of an array's chunks: as many as chunks are worked on at a time */
class ScratchPool {
  public:
    /** @brief A Scratch no one else uses, given back at the end of the scope */
    class Lease {
      public:
        explicit Lease(ScratchPool& p) : pool(p) {
            std::lock_guard<std::mutex> lock(pool.m);

            if (pool.idle.empty()) {
                s.reset(new Scratch());
            } else {
                s = std::move(pool.idle.back());
                pool.idle.pop_back();
            }
        }

        ~Lease() {
            std::lock_guard<std::mutex> lock(pool.m);

            try {
                pool.idle.push_back(std::move(s));
            } catch (...) {
                // no memory to keep it: it is freed
            }
        }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        Scratch* get() const {
            return s.get();
        }

      private:
        ScratchPool& pool;
        std::unique_ptr<Scratch> s;
    };

  private:
    std::mutex m;
    std::vector<std::unique_ptr<Scratch>> idle;
};

/** @brief One chunk element of a chunked array into its tile buffer (bytes long, planes planes of
 *  elements of type dt): a compressed byte stream (or base64 text), or a special chunk: one value
 *  (see constant_value: every element is it; imaginary parts 0), null (every element _ArrayFillValue_, else 0), or
 *  a typed array of another type than uint8 (the tile's elements, uncompressed) */
void tile_into(const Value& el, const std::string& method, std::size_t shuffle, std::uint8_t* dst, std::size_t bytes, std::size_t es,
               DType dt, std::size_t planes, const Value* fill) {
    const std::size_t pb = bytes / planes;

    double v = 0;

    if (el.is_null() || constant_value(el, v)) {
        if (el.is_null() && fill) {
            constant_value(*fill, v);
        }

        constant_fill(dst, pb, es, dt, v);

        if (planes > 1) {
            std::memset(dst + pb, 0, bytes - pb);
        }

        return;
    }

    // a byte string (uint8, or BJData's byte type B as pybj writes bytes) is a compressed chunk;
    // a typed array of any other type is the tile's elements, uncompressed (special chunk)
    if (el.is_ndarray() && el.nd().dtype != DType::UInt8 && el.nd().dtype != DType::Byte && !el.nd().complex) {
        const NDArray& r = el.nd();

        if (r.numel() * es != bytes) {
            bad("an uncompressed chunk has the wrong number of elements");
        }

        const NDArray rr = r.order == Order::RowMajor || r.order_free() ? r : r.to_order(Order::RowMajor);
        nd::convert(rr.bytes(), rr.dtype, dst, dt, static_cast<std::size_t>(rr.numel()));
        return;
    }

    Payload z;
    payload_of(el, z);
    inflate_into(method, z, dst, bytes, shuffle, bytes);
}

/** @brief The tile grid of a chunked payload of total bytes: flat chunks of the pre-processed buffer
 *  (a one-element _ArrayChunks_), N-D tiles of a dense array's own dimensions (dense: _ArraySize_, in
 *  its coordinates; planes: 2 for complex), or N-D tiles of _ArrayZipSize_ */
chunks::Grid chunk_grid(std::vector<std::uint64_t> cs, std::size_t total, std::size_t es, const std::vector<std::uint64_t>& zipsize,
                        const std::vector<std::uint64_t>* dense, bool colmajor, std::size_t planes) {
    if (cs.size() == 1) {
        return chunks::Grid(std::vector<std::uint64_t>(1, total / es), cs, es, 1);
    }

    if (dense) {
        std::vector<std::uint64_t> full = *dense;

        if (cs.size() > full.size()) {
            throw std::invalid_argument("_ArrayChunks_ has more dimensions than _ArraySize_");
        }

        for (std::size_t k = cs.size(); k < full.size(); ++k) {
            cs.push_back(full[k]);
        }

        if (colmajor) {
            std::reverse(full.begin(), full.end());
            std::reverse(cs.begin(), cs.end());
        }

        return chunks::Grid(full, cs, es, planes);
    }

    const std::vector<std::uint64_t> full = zipsize.empty() ? std::vector<std::uint64_t>(1, total / es) : zipsize;
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < full.size(); ++k) {
        n *= full[k];
    }

    if (cs.size() != full.size() || n * es != total) {
        throw std::invalid_argument("_ArrayChunks_ does not match _ArrayZipSize_");
    }

    return chunks::Grid(full, cs, es, 1);
}

void swap_elements(std::uint8_t* p, std::size_t count, std::size_t es) {
    if (es <= 1) {
        return;
    }

    for (std::size_t k = 0; k < count; ++k, p += es) {
        std::reverse(p, p + es);
    }
}

/** @brief Whether bytes are valid UTF-8 (RFC 3629: no overlong forms, surrogates, or code points
 *  past U+10FFFF) */
bool valid_utf8(const std::vector<std::uint32_t>& b) {
    const std::size_t n = b.size();

    for (std::size_t k = 0; k < n;) {
        const std::uint32_t c = b[k];

        if (c < 0x80) {
            ++k;
            continue;
        }

        std::size_t m;
        std::uint32_t lo = 0x80, hi = 0xBF;     // the range of the second byte

        if (c >= 0xC2 && c <= 0xDF) {
            m = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            m = 2;
            lo = c == 0xE0 ? 0xA0 : 0x80;
            hi = c == 0xED ? 0x9F : 0xBF;
        } else if (c >= 0xF0 && c <= 0xF4) {
            m = 3;
            lo = c == 0xF0 ? 0x90 : 0x80;
            hi = c == 0xF4 ? 0x8F : 0xBF;
        } else {
            return false;
        }

        if (k + m >= n || b[k + 1] < lo || b[k + 1] > hi) {
            return false;
        }

        for (std::size_t j = 2; j <= m; ++j) {
            if (b[k + j] < 0x80 || b[k + j] > 0xBF) {
                return false;
            }
        }

        k += m + 1;
    }

    return true;
}

/**
 * @brief The text of char data: n elements of u from `from`, `step` apart. The JData spec's char
 * holds the UTF-8 bytes of the text, so elements that are bytes forming valid UTF-8 are that text.
 * Any other data (earlier jsonlab in MATLAB wrote one byte, or one number, per UTF-16 code unit)
 * are read as one code point per element: Latin-1 bytes and UTF-16 units, surrogate pairs joined;
 * an unpaired surrogate or a value that is no code point becomes U+FFFD
 */
std::string text_of_chars(const std::vector<double>& u, std::size_t from, std::size_t n, std::size_t step) {
    std::vector<std::uint32_t> v(n);
    bool bytes = true;

    for (std::size_t k = 0; k < n; ++k) {
        const double d = u[from + k * step];
        const bool whole = d >= 0 && d <= 1114111.0 && d == std::floor(d);
        v[k] = whole ? static_cast<std::uint32_t>(d) : 0xFFFD;
        bytes = bytes && whole && d <= 255;
    }

    if (bytes && valid_utf8(v)) {
        return std::string(v.begin(), v.end());
    }

    std::string out;

    for (std::size_t k = 0; k < n; ++k) {
        std::uint32_t cp = v[k];

        if (cp >= 0xD800 && cp < 0xDC00 && k + 1 < n && v[k + 1] >= 0xDC00 && v[k + 1] < 0xE000) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (v[k + 1] - 0xDC00);
            ++k;
        } else if (cp >= 0xD800 && cp < 0xE000) {
            cp = 0xFFFD;                        // an unpaired surrogate has no UTF-8 form
        }

        const int extra = cp < 0x80 ? 0 : (cp < 0x800 ? 1 : (cp < 0x10000 ? 2 : 3));
        static const unsigned char lead[] = {0x00, 0xC0, 0xE0, 0xF0};
        out.push_back(static_cast<char>(lead[extra] | (cp >> (6 * extra))));

        for (int b = extra - 1; b >= 0; --b) {
            out.push_back(static_cast<char>(0x80 | ((cp >> (6 * b)) & 0x3F)));
        }
    }

    return out;
}

struct Decoder {
    const DecodeOptions& o;
    // arrays decoded ahead, in parallel, in the order any() meets them (nullptr: decode inline)
    mutable const std::vector<std::pair<bool, Value>>* pre = nullptr;
    mutable std::size_t next_pre = 0;

    explicit Decoder(const DecodeOptions& opt) : o(opt) {}

    /** @brief Whether v is a node array() or bytestream() would decode (their entry tests) */
    /** @brief Whether some member could be a JData keyword (at least "_ArrayData_" long, starting
     *  with '_' or jsonlab's 'x' prefixes): a cheap test that rules out most objects */
    static bool keyword_member(const Value& v) {
        const Members& m = v.members();

        for (std::size_t k = 0; k < m.size(); ++k) {
            const std::string& n = m[k].first;

            if (n.size() >= 11 && (n[0] == '_' || n[0] == 'x')) {
                return true;
            }
        }

        return false;
    }

    static bool job_node(const Value& v) {
        if (!v.is_object() || !keyword_member(v)) {
            return false;
        }

        if (v.size() == 1 && jdata_field(v, "_ByteStream_")) {
            return true;
        }

        return (jdata_field(v, "_ArrayType_") || jdata_field(v, "_ArraySize_")) && (jdata_field(v, "_ArrayData_") || jdata_field(v, "_ArrayZipData_"));
    }

    /** @brief The annotated nodes of a tree, in the order any() visits them */
    static void collect(const Value& root, std::vector<const Value*>& jobs) {
        // depth first and in order, on a stack of its own: a tree of any depth, no call per node
        if (job_node(root)) {
            jobs.push_back(&root);
            return;
        }

        std::vector<std::pair<const Value*, std::size_t>> st(1, std::make_pair(&root, std::size_t(0)));

        while (!st.empty()) {
            const Value& v = *st.back().first;
            const std::size_t k = st.back().second++;

            if (k >= (v.is_object() || v.is_array() ? v.size() : 0)) {
                st.pop_back();
                continue;
            }

            const Value& x = v.is_object() ? v.members()[k].second : v.array_items()[k];

            if (job_node(x)) {
                jobs.push_back(&x);
            } else if (x.is_object() || x.is_array()) {
                st.push_back(std::make_pair(&x, std::size_t(0)));
            }
        }
    }

    /** @brief The final array in the requested order, from one in its stored order */
    Value finish(NDArray& a) const {
        if (o.order == DecodeOptions::Keep || a.order_free() || (o.order == DecodeOptions::RowMajor) == (a.order == Order::RowMajor)) {
            if (o.order != DecodeOptions::Keep) {
                a.order = o.order == DecodeOptions::RowMajor ? Order::RowMajor : Order::ColMajor;
            }

            return Value(std::move(a));
        }

        NDArray r = a.to_order(o.order == DecodeOptions::RowMajor ? Order::RowMajor : Order::ColMajor, o.allocator);
        return Value(std::move(r));
    }

    /** @brief Whether the stored order is the final one (so the payload can go straight into the result) */
    bool direct(Order stored, const std::vector<std::uint64_t>& size) const {
        int longer = 0;

        for (std::size_t k = 0; k < size.size(); ++k) {
            longer += size[k] > 1 ? 1 : 0;
        }

        return o.order == DecodeOptions::Keep || longer <= 1 || (o.order == DecodeOptions::RowMajor) == (stored == Order::RowMajor);
    }

    Allocator* alloc_for(bool final) const {
        return final ? o.allocator : nullptr;
    }

    /** @brief _ArrayZipData_ of an array in chunks: a typed array of numbers instead of a list has constant
     *  chunks (as jdai up to 0.3.1 wrote an array of nothing else, without an index); hold: that list */
    const Value* chunk_items(const Value& a, const Value* zd, Value& hold) const {
        const Value* ch = zd && zd->is_ndarray() && !zd->nd().complex && zd->nd().dims.size() == 1 ? jdata_field(a, "_ArrayChunks_") : nullptr;

        // (of flat chunks, bytes may be one payload)
        if (!ch || (zd->nd().dtype == DType::UInt8 && uint_list(ch, "_ArrayChunks_").size() < 2)) {
            return zd;
        }

        hold = Value::array();

        for (std::uint64_t k = 0; k < zd->nd().numel(); ++k) {
            hold.push_back(Value(zd->nd().get(k)));
        }

        return &hold;
    }

    /** @brief The pre-processed array's bytes (row-major), from _ArrayZipData_ (one payload or chunks) */
    void inflated(const Value& a, const Value& zd, const std::string& method, std::uint8_t* dst, std::size_t total, std::size_t es,
                  const std::vector<std::uint64_t>& zipsize, const std::vector<std::uint64_t>* dense = nullptr, bool colmajor = false,
                  std::size_t planes = 1, DType dt = DType::UInt8, bool pairs = false) const {
        const Value* shv = jdata_field(a, "_ArrayShuffle_");
        long shuffle = 0;

        if (shv) {
            std::vector<double> s;
            numbers(*shv, s);
            shuffle = s.empty() ? 0 : static_cast<long>(bits::to_i64(s[0]));

            if (shuffle < 0) {
                bad("bit-wise shuffled payloads (_ArrayShuffle_ < 0) are not supported");
            }
        }

        const Value* ch = jdata_field(a, "_ArrayChunks_");

        if (!ch || !zd.is_array()) {
            Payload z;
            payload_of(zd, z);
            inflate_into(method, z, dst, total, static_cast<std::size_t>(shuffle), total);
            return;
        }

        std::vector<std::uint64_t> cs = uint_list(ch, "_ArrayChunks_");
        std::unique_ptr<chunks::Grid> g;

        try {
            g.reset(new chunks::Grid(chunk_grid(cs, total, es, zipsize, dense, colmajor, planes)));
        } catch (const std::invalid_argument& e) {
            bad(e.what());
        }

        g->pairs = pairs;

        if (zd.size() != g->ntiles) {
            bad("the number of chunks does not match _ArrayChunks_");
        }

        const Value* fill = jdata_field(a, "_ArrayFillValue_");
        const std::size_t sh = static_cast<std::size_t>(shuffle);
        // the tiles, each on its own (on jdai's threads); a tile that is a range of the whole array is
        // decoded in place, any other through a buffer
        ScratchPool pool;
        // neighbours along the last dimension write to the same cache lines: one thread takes them all, as
        // long as there is enough work for every thread
        const std::size_t tiles = static_cast<std::size_t>(g->ntiles);
        std::size_t group = g->contiguous(0) || g->count.empty() ? 1 : static_cast<std::size_t>(std::max<std::uint64_t>(1, g->count.back()));

        if (tiles / group < 2 * static_cast<std::size_t>(threads())) {
            group = 1;
        }

        parallel_jobs((tiles + group - 1) / group, [&](std::size_t j) {
            for (std::size_t c = j * group; c < std::min(tiles, (j + 1) * group); ++c) {
                const std::size_t tb = static_cast<std::size_t>(g->tile_numel(c)) * es * g->planes;

                if (g->planes == 1 && g->contiguous(c)) {
                    tile_into(zd.array_items()[c], method, sh, dst + static_cast<std::size_t>(g->first(c)) * es, tb, es, dt, 1, fill);
                    continue;
                }

                const ScratchPool::Lease lease(pool);
                std::uint8_t* const tile = lease.get()->tile.get(tb);
                tile_into(zd.array_items()[c], method, sh, tile, tb, es, dt, g->planes, fill);
                g->scatter(c, tile, dst);
            }
        });
    }

    /** @brief The pre-processed elements of _ArrayData_ as bytes of type dt (row-major); count elements */
    void raw_data(const Value& data, DType dt, std::uint64_t count, std::uint8_t* dst) const {
        if (data.is_ndarray() && !data.nd().complex) {
            const NDArray& d = data.nd();

            if (d.numel() != count) {
                bad("array data have the wrong number of elements");
            }

            const NDArray r = d.order == Order::RowMajor || d.order_free() ? d : d.to_order(Order::RowMajor);
            nd::convert(r.bytes(), r.dtype, dst, dt, static_cast<std::size_t>(count));
            return;
        }

        if (dt == DType::Int64 || dt == DType::UInt64) {
            // 64-bit integers exactly (a double holds 53 bits)
            std::vector<std::uint64_t> w;
            exact_ints(data, dt == DType::Int64, w);

            if (w.size() != count) {
                bad("array data have the wrong number of elements");
            }

            if (!w.empty()) {
                std::memcpy(dst, w.data(), w.size() * 8);
            }

            return;
        }

        std::vector<double> v;
        numbers(data, v);

        if (v.size() != count) {
            bad("array data have the wrong number of elements");
        }

        NDArray src;
        src.dtype = DType::Double;
        src.dims.assign(1, count);
        src.buf.data = reinterpret_cast<std::uint8_t*>(v.data());
        nd::convert(src.bytes(), DType::Double, dst, dt, static_cast<std::size_t>(count));
    }

    /** @brief The region [lo, hi) (in _ArraySize_ coordinates) of a dense array stored in N-D tiles,
     *  decoding only the tiles it meets; false when a is not one (flat chunks, sparse, shaped, char) */
    bool region(const Value& a, const std::vector<std::uint64_t>& lo0, const std::vector<std::uint64_t>& hi0, Value& out,
                const std::function<Value(std::uint64_t)>& fetch) const {
        const Value* ch = jdata_field(a, "_ArrayChunks_");
        Value hold;
        const Value* zd = chunk_items(a, jdata_field(a, "_ArrayZipData_"), hold);

        if (!ch || (!fetch && (!zd || !zd->is_array())) || jdata_field(a, "_ArrayIsSparse_") || jdata_field(a, "_ArrayShape_")) {
            return false;
        }

        DType dt = DType::Double;

        if (!dtype_from_name(text_of(jdata_field(a, "_ArrayType_")), dt) || dt == DType::Char) {
            return false;
        }

        std::vector<std::uint64_t> cs = uint_list(ch, "_ArrayChunks_");
        const std::vector<std::uint64_t> size = uint_list(jdata_field(a, "_ArraySize_"), "_ArraySize_");

        if (cs.size() < 2 || size.empty() || lo0.size() != size.size() || hi0.size() != size.size()) {
            return false;
        }

        const bool cpx = truthy(jdata_field(a, "_ArrayIsComplex_"));
        const std::string ord = text_of(jdata_field(a, "_ArrayOrder_"));
        const bool colmajor = !ord.empty() && (ord[0] == 'c' || ord[0] == 'C' || ord[0] == 'f' || ord[0] == 'F');
        const std::string method = method_of(jdata_field(a, "_ArrayZipType_"));
        const bool big = text_of(jdata_field(a, "_ArrayZipEndian_")) == "big";
        const std::size_t es = dtype_size(dt);
        const std::size_t planes = cpx ? 2 : 1;
        long shuffle = 0;

        if (const Value* shv = jdata_field(a, "_ArrayShuffle_")) {
            std::vector<double> sv;
            numbers(*shv, sv);
            shuffle = sv.empty() ? 0 : static_cast<long>(bits::to_i64(sv[0]));

            if (shuffle < 0) {
                bad("bit-wise shuffled payloads (_ArrayShuffle_ < 0) are not supported");
            }
        }

        std::unique_ptr<chunks::Grid> g;

        try {
            g.reset(new chunks::Grid(chunk_grid(cs, static_cast<std::size_t>(product(size)) * es * planes, es, std::vector<std::uint64_t>(),
                                                &size, colmajor, planes)));
        } catch (const std::invalid_argument& e) {
            bad(e.what());
        }

        g->pairs = cpx;

        if (!fetch && zd->size() != g->ntiles) {
            bad("the number of chunks does not match _ArrayChunks_");
        }

        std::vector<std::uint64_t> lo = lo0, hi = hi0, rdims(size.size());

        for (std::size_t k = 0; k < size.size(); ++k) {
            if (hi[k] > size[k] || lo[k] > hi[k]) {
                bad("the region is outside the array");
            }

            rdims[k] = hi[k] - lo[k];
        }

        if (colmajor) {
            std::reverse(lo.begin(), lo.end());
            std::reverse(hi.begin(), hi.end());
        }

        const std::uint64_t rn = product(rdims);
        codec::Bytes buf(static_cast<std::size_t>(rn) * es * planes);
        const std::vector<std::uint64_t> need = g->meeting(lo, hi);
        const Value* fill = jdata_field(a, "_ArrayFillValue_");
        ScratchPool pool;
        parallel_jobs(need.size(), [&](std::size_t j) {
            const std::uint64_t c = need[j];
            const std::size_t tb = static_cast<std::size_t>(g->tile_numel(c)) * es * planes;
            const ScratchPool::Lease lease(pool);
            std::uint8_t* const tile = lease.get()->tile.get(tb);
            const Value el = fetch ? fetch(c) : zd->array_items()[static_cast<std::size_t>(c)];
            tile_into(el, method, static_cast<std::size_t>(shuffle), tile, tb, es, dt, planes, fill);
            g->to_region(c, tile, lo, hi, buf.data());
        });

        if (big) {
            swap_elements(buf.data(), static_cast<std::size_t>(rn * planes), es);
        }

        const Order order = colmajor ? Order::ColMajor : Order::RowMajor;
        NDArray r = NDArray::make(dt, rdims, order, cpx, o.allocator);

        if (!buf.empty()) {
            std::memcpy(r.buf.data, buf.data(), buf.size());
        }

        if (dt == DType::Bool && !cpx) {
            for (std::size_t k = 0; k < buf.size(); ++k) {
                r.buf.data[k] = r.buf.data[k] != 0;
            }
        }

        out = finish(r);
        return true;
    }

    bool array(const Value& a, Value& out) const {
        const Value* ty = jdata_field(a, "_ArrayType_");
        const Value* sz = jdata_field(a, "_ArraySize_");
        const Value* data = jdata_field(a, "_ArrayData_");
        Value hold;
        const Value* zd = chunk_items(a, jdata_field(a, "_ArrayZipData_"), hold);

        if ((!ty && !sz) || (!data && !zd)) {
            return false;
        }

        DType dt = DType::Double;
        const std::string tname = text_of(ty);

        if (ty && !dtype_from_name(tname, dt)) {
            bad("an unknown _ArrayType_ '" + tname + "'");
        }

        const bool cpx = truthy(jdata_field(a, "_ArrayIsComplex_"));
        const bool sparse = truthy(jdata_field(a, "_ArrayIsSparse_"));
        const std::string ord = text_of(jdata_field(a, "_ArrayOrder_"));
        const Order order = !ord.empty() && (ord[0] == 'c' || ord[0] == 'C' || ord[0] == 'f' || ord[0] == 'F') ? Order::ColMajor : Order::RowMajor;
        std::vector<std::uint64_t> size = uint_list(sz, "_ArraySize_");
        const Value* shape = jdata_field(a, "_ArrayShape_");

        if (shape) {
            return shaped(a, *shape, dt, size, data, out);
        }

        if (size.empty()) {
            // no size: the data's own shape
            if (data && data->is_ndarray()) {
                size = data->nd().dims;
            } else if (data) {
                std::vector<double> v;
                numbers(*data, v);
                size.assign(1, v.size());
            }
        }

        const std::uint64_t numel = product(size);
        const std::vector<std::uint64_t> zipsize = uint_list(jdata_field(a, "_ArrayZipSize_"), "_ArrayZipSize_");
        const std::string method = method_of(jdata_field(a, "_ArrayZipType_"));
        const bool big = text_of(jdata_field(a, "_ArrayZipEndian_")) == "big";

        if (zd && method.empty()) {
            bad("_ArrayZipData_ without _ArrayZipType_");
        }

        if (sparse) {
            return sparse_array(a, dt, size, cpx, data, zd, method, zipsize, big, out);
        }

        // the stored element type: logical and char payloads are bytes and code units
        const DType st = dt;
        const std::size_t es = dtype_size(st);
        const std::uint64_t count = numel * (cpx ? 2 : 1);
        const std::size_t total = static_cast<std::size_t>(count) * es;
        plausible_size(total, count, dt, data, zd, method,
                       zd ? constant_bytes(*zd, jdata_field(a, "_ArrayChunks_"), size, es * (cpx ? 2 : 1)) : 0);
        const bool loose = !o.allocator && loose_size(total, zd, method);
        UntouchedAllocator untouched;

        if (dt == DType::Char) {
            return chars(a, size, order, data, zd, method, zipsize, big, out);
        }

        if (!cpx && direct(order, size)) {
            // straight into the result's memory; faulted in as it is written when the payload
            // might not fill it (see loose_size)
            ChunkAllocator chunked;
            Allocator* const own = zd && zd->is_array() && !o.allocator ? &chunked : o.allocator;
            NDArray r = NDArray::make(dt, size, order, false, loose ? &untouched : own);

            if (zd) {
                inflated(a, *zd, method, r.buf.data, total, es, zipsize, &size, order == Order::ColMajor, 1, st);

                if (big) {
                    swap_elements(r.buf.data, static_cast<std::size_t>(count), es);
                }
            } else if (data->is_ndarray() && data->nd().dtype == dt && data->nd().numel() == numel && !o.allocator &&
                       (data->nd().dims == size ? (data->nd().order == order || data->nd().order_free()) : (data->nd().order == Order::RowMajor || data->nd().order_free()))) {
                // the data are the array already: share them
                r.buf = data->nd().buf;

                if (data->nd().dims == size) {
                    r.order = data->nd().order_free() ? order : data->nd().order;
                }
            } else if (data->is_ndarray() && data->nd().dims == size && data->nd().numel() == numel && !data->nd().order_free() && data->nd().order != order) {
                // an N-D container in the other order: its logical layout counts
                const NDArray c = nd::cast(data->nd(), dt);
                r.order = c.order;
                std::memcpy(r.buf.data, c.bytes(), total);
            } else {
                raw_data(*data, dt, numel, r.buf.data);
            }

            if (dt == DType::Bool) {
                for (std::size_t k = 0; k < total; ++k) {
                    r.buf.data[k] = r.buf.data[k] != 0;
                }
            }

            out = finish(r);
            return true;
        }

        // a complex array in N-D tiles: each tile's planes go straight into the result
        if (cpx && zd && zd->is_array() && jdata_field(a, "_ArrayChunks_") && uint_list(jdata_field(a, "_ArrayChunks_"), "_ArrayChunks_").size() > 1) {
            ChunkAllocator chunked;
            NDArray r = NDArray::make(dt, size, order, true, loose ? static_cast<Allocator*>(&untouched) : &chunked);
            inflated(a, *zd, method, r.buf.data, total, es, zipsize, &size, order == Order::ColMajor, 2, st, true);

            if (big) {
                swap_elements(r.buf.data, static_cast<std::size_t>(count), es);
            }

            out = finish(r);
            return true;
        }

        // through a buffer: complex planes, or a transpose to come (untouched as above)
        const Buffer pre = loose ? untouched.allocate(st, size, order, cpx, total) : allocate_bytes(total);

        if (!loose && total) {
            std::memset(pre.data, 0, total);
        }

        if (zd) {
            inflated(a, *zd, method, pre.data, total, es, zipsize, &size, order == Order::ColMajor, cpx ? 2 : 1, st);

            if (big) {
                swap_elements(pre.data, static_cast<std::size_t>(count), es);
            }
        } else {
            raw_data(*data, st, count, pre.data);
        }

        NDArray r = NDArray::make(dt, size, order, cpx, nullptr);

        if (cpx) {
            // row-major [2, N]: all real parts, then all imaginary parts
            nd::join_complex(pre.data, pre.data + total / 2, r.buf.data, static_cast<std::size_t>(numel), es);
        } else {
            std::memcpy(r.buf.data, pre.data, total);

            if (dt == DType::Bool) {
                for (std::size_t k = 0; k < total; ++k) {
                    r.buf.data[k] = r.buf.data[k] != 0;
                }
            }
        }

        out = finish(r);
        return true;
    }

    /** @brief Char arrays (the UTF-8 bytes of the text; see text_of_chars): a row becomes text, a
     *  matrix a list of row texts */
    bool chars(const Value& a, const std::vector<std::uint64_t>& size, Order order, const Value* data, const Value* zd, const std::string& method,
               const std::vector<std::uint64_t>& zipsize, bool big, Value& out) const {
        const std::uint64_t numel = product(size);
        std::vector<double> u;

        if (zd) {
            // compressed char data: one byte per element (8-bit, as the spec has it)
            (void)big;                          // (bytes have no byte order)
            codec::Bytes pre(static_cast<std::size_t>(numel));
            inflated(a, *zd, method, pre.data(), pre.size(), 1, zipsize);
            u.assign(pre.begin(), pre.end());
        } else {
            numbers(*data, u);
        }

        if (u.size() != numel) {
            bad("char data have the wrong number of elements");
        }

        int longer = 0;

        for (std::size_t k = 0; k < size.size(); ++k) {
            longer += size[k] > 1 ? 1 : 0;
        }

        if (longer <= 1 && (size.size() <= 1 || size[0] <= 1)) {
            out = Value(text_of_chars(u, 0, u.size(), 1));
            return true;
        }

        if (size.size() != 2) {
            bad("char arrays of more than two dimensions are not supported");
        }

        // rows of a 2-D char matrix
        const std::size_t m = static_cast<std::size_t>(size[0]), n = static_cast<std::size_t>(size[1]);
        Value rows = Value::array();

        for (std::size_t i = 0; i < m; ++i) {
            rows.push_back(order == Order::RowMajor ? text_of_chars(u, i * n, n, 1) : text_of_chars(u, i, n, m));
        }

        out = rows;
        return true;
    }

    /** @brief A sparse array in its normal form: _ArrayData_ an R x nnz row-major double NDArray */
    bool sparse_array(const Value& a, DType dt, const std::vector<std::uint64_t>& size, bool cpx, const Value* data, const Value* zd,
                      const std::string& method, const std::vector<std::uint64_t>& zipsize, bool big, Value& out) const {
        if (size.size() != 2) {
            bad("a sparse array must be 2-D");
        }

        const bool colvec = size[1] == 1, rowvec = size[0] == 1 && size[1] != 1;
        const std::uint64_t R = (colvec || rowvec ? 1 : 2) + (cpx ? 2 : 1);
        std::vector<double> v;

        if (zd) {
            if (zipsize.size() != 2) {
                bad("a compressed sparse array needs a 2-element _ArrayZipSize_");
            }

            const std::size_t total = static_cast<std::size_t>(product(zipsize)) * 8;
            v.resize(total / 8);
            inflated(a, *zd, method, reinterpret_cast<std::uint8_t*>(v.data()), total, 8, zipsize);

            if (big) {
                swap_elements(reinterpret_cast<std::uint8_t*>(v.data()), v.size(), 8);
            }
        } else if (data) {
            numbers(*data, v);
        }

        if (v.size() % R) {
            bad("sparse array data do not have " + std::to_string(R) + " rows");
        }

        const std::uint64_t nnz = v.size() / R;
        // an R x nnz matrix stored column by column (MATLAB's [i; j; v] with nnz columns written
        // without _ArrayZipSize_ by old encoders) reads as nnz x R row-major: detect by the shape
        bool transposed = false;

        if (data && data->is_ndarray() && data->nd().dims.size() == 2 && data->nd().dims[0] == nnz && data->nd().dims[1] == R && R != nnz) {
            transposed = true;
        } else if (data && data->is_array() && data->size() == nnz && nnz != R && nnz > 0 && data->array_items()[0].size() == R) {
            transposed = true;
        }

        // the index rows must hold valid 1-based subscripts; some writers (jsonlab's savebj with
        // compression) stored the R x nnz block interleaved, one nonzero after another: when the
        // row-major reading is not valid but that one is, take it
        const std::uint64_t nidx = colvec || rowvec ? 1 : 2;
        auto valid = [&](bool inter) {
            for (std::uint64_t r = 0; r < nidx; ++r) {
                const double lim = static_cast<double>(nidx == 2 ? size[r] : std::max(size[0], size[1]));

                for (std::uint64_t k = 0; k < nnz; ++k) {
                    const double x = inter ? v[static_cast<std::size_t>(k * R + r)] : v[static_cast<std::size_t>(r * nnz + k)];

                    if (!(x >= 1 && x <= lim) || x != std::floor(x)) {
                        return false;
                    }
                }
            }

            return true;
        };

        if (!transposed && nnz > 1 && !valid(false) && valid(true)) {
            transposed = true;
        }

        NDArray d = NDArray::make(DType::Double, {R, nnz}, Order::RowMajor, false, o.allocator);
        double* p = d.mutable_data<double>();

        for (std::uint64_t r = 0; r < R; ++r) {
            for (std::uint64_t k = 0; k < nnz; ++k) {
                p[r * nnz + k] = transposed ? v[static_cast<std::size_t>(k * R + r)] : v[static_cast<std::size_t>(r * nnz + k)];
            }
        }

        // vectors carry one index row: make both explicit
        if (R == 1 + (cpx ? 2 : 1) && nnz) {
            NDArray f = NDArray::make(DType::Double, {R + 1, nnz}, Order::RowMajor, false, o.allocator);
            double* q = f.mutable_data<double>();

            for (std::uint64_t k = 0; k < nnz; ++k) {
                q[k] = colvec ? p[k] : 1;
                q[nnz + k] = colvec ? 1 : p[k];
            }

            std::memcpy(q + 2 * nnz, p + nnz, static_cast<std::size_t>((R - 1) * nnz) * 8);
            d = f;
        }

        Members m;
        m.push_back(std::make_pair(std::string("_ArrayType_"), Value(std::string(dtype_name(dt)))));
        NDArray sz = NDArray::make(DType::UInt64, {2});
        sz.mutable_data<std::uint64_t>()[0] = size[0];
        sz.mutable_data<std::uint64_t>()[1] = size[1];
        m.push_back(std::make_pair(std::string("_ArraySize_"), Value(sz)));

        if (cpx) {
            m.push_back(std::make_pair(std::string("_ArrayIsComplex_"), Value(true)));
        }

        m.push_back(std::make_pair(std::string("_ArrayIsSparse_"), Value(true)));
        m.push_back(std::make_pair(std::string("_ArrayData_"), Value(d)));
        out = Value::object(std::move(m));
        return true;
    }

    /** @brief _ArrayShape_: "range" is decoded; the other shapes stay annotated */
    bool shaped(const Value&, const Value& shape, DType dt, const std::vector<std::uint64_t>& size, const Value* data, Value& out) const {
        const std::string kind = shape.is_string() ? shape.str() : std::string();

        if (kind != "range" || !data) {
            return false;
        }

        std::vector<double> ends;
        numbers(*data, ends);

        if (ends.size() != 2) {
            bad("a range needs a start and an end");
        }

        const std::uint64_t n = product(size);
        std::vector<double> x(static_cast<std::size_t>(n));

        for (std::uint64_t k = 0; k < n; ++k) {
            x[static_cast<std::size_t>(k)] = n == 1 ? ends[0] : ends[0] + (ends[1] - ends[0]) * static_cast<double>(k) / static_cast<double>(n - 1);
        }

        if (n) {
            x.back() = n == 1 ? ends[0] : ends[1];
        }

        NDArray r = NDArray::make(dt, size, Order::RowMajor, false, o.allocator);
        nd::convert(reinterpret_cast<const std::uint8_t*>(x.data()), DType::Double, r.buf.data, dt, static_cast<std::size_t>(n));
        out = Value(std::move(r));
        return true;
    }

    bool bytestream(const Value& v, Value& out) const {
        const Value* b = jdata_field(v, "_ByteStream_");

        if (!b || v.size() != 1) {
            return false;
        }

        // the payload as an annotated array (as jdai 0.2.0 wrote it in JSON, YAML, UBJSON and
        // MessagePack): decoded first
        bool inner = false;
        const Value dec = b->is_object() ? any(*b, inner) : Value();
        Payload z;
        payload_of(inner ? dec : *b, z);
        NDArray r = NDArray::make(DType::Byte, std::vector<std::uint64_t>(1, z.n), Order::RowMajor, false, o.allocator);

        if (z.n) {
            std::memcpy(r.buf.data, z.p, z.n);
        }

        out = Value(std::move(r));
        return true;
    }

    /** @brief Decode v; changed tells whether the result differs from v */
    Value any(const Value& v, bool& changed) const {
        if (JDAI_UNLIKELY(stack_low())) {   // on a new stack when this one runs low
            return stack_hop([&]() {
                return any(v, changed);
            });
        }

        changed = false;

        if (v.is_string()) {
            if (o.special_strings) {
                const std::string& s = v.str();

                if ((s.size() == 5 || s.size() == 6) && (s == "_NaN_" || s == "_Inf_" || s == "-_Inf_" || s == "+_Inf_")) {
                    changed = true;
                    return Value(s == "_NaN_" ? std::numeric_limits<double>::quiet_NaN() : s != "-_Inf_" ? std::numeric_limits<double>::infinity()
                                 : -std::numeric_limits<double>::infinity());
                }
            }

            return v;
        }

        if (v.is_array()) {
            const std::vector<Value>& items = v.array_items();
            std::vector<Value> out;

            for (std::size_t k = 0; k < items.size(); ++k) {
                bool c;
                Value d = any(items[k], c);

                if (c && !changed) {
                    changed = true;
                    out.assign(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(k));
                }

                if (changed) {
                    out.push_back(d);
                }
            }

            return changed ? Value::array(std::move(out)) : v;
        }

        if (v.is_object()) {
            Value r;

            if (pre && job_node(v)) {
                const std::pair<bool, Value>& done = (*pre)[next_pre++];

                if (done.first) {
                    changed = true;
                    return done.second;
                }

                // not an array after all (a shape kept annotated): its members, decoded here
                const std::vector<std::pair<bool, Value>>* saved = pre;
                pre = nullptr;
                Value d = any_members(v, changed);
                pre = saved;
                return d;
            }

            if (keyword_member(v) && o.enums && enumeration(v, r)) {
                changed = true;
                return r;
            }

            if (keyword_member(v) && (array(v, r) || bytestream(v, r))) {
                changed = true;
                return r;
            }

            return any_members(v, changed);
        }

        if (v.is_ndarray() && o.order != DecodeOptions::Keep) {
            NDArray a = v.nd();
            const Value r = finish(a);
            changed = true;
            return r;
        }

        return v;
    }

    /** @brief The codes of an enumeration stored as integers T, appended to c; false when one is negative */
    template <class T>
    static bool enum_codes(const NDArray& a, std::vector<std::uint64_t>& c) {
        const std::size_t n = static_cast<std::size_t>(a.numel());
        const std::uint8_t* const p = a.bytes();
        c.resize(n);

        for (std::size_t k = 0; k < n; ++k) {
            T x;
            std::memcpy(&x, p + k * sizeof(T), sizeof(T));

            if (x < T(0)) {
                return false;
            }

            c[k] = static_cast<std::uint64_t>(x);
        }

        return true;
    }

    /** @brief The codes of an enumeration, from an array of any real type; false when one is no code */
    static bool enum_codes(const NDArray& a, std::vector<std::uint64_t>& c) {
        if (!a.complex) {
            switch (a.dtype) {
                case DType::UInt8:
                    return enum_codes<std::uint8_t>(a, c);

                case DType::Int8:
                    return enum_codes<std::int8_t>(a, c);

                case DType::UInt16:
                    return enum_codes<std::uint16_t>(a, c);

                case DType::Int16:
                    return enum_codes<std::int16_t>(a, c);

                case DType::UInt32:
                    return enum_codes<std::uint32_t>(a, c);

                case DType::Int32:
                    return enum_codes<std::int32_t>(a, c);

                case DType::UInt64:
                    return enum_codes<std::uint64_t>(a, c);

                case DType::Int64:
                    return enum_codes<std::int64_t>(a, c);

                default:
                    break;
            }
        }

        for (std::uint64_t k = 0; k < a.numel(); ++k) {
            const double d = a.get(k);

            if (!(d >= 0) || d != std::floor(d)) {
                return false;
            }

            c.push_back(bits::to_u64(d));
        }

        return true;
    }

    /** @brief An enumeration (_EnumKey_, _EnumValue_) as the list it encodes; false when v is not one */
    bool enumeration(const Value& v, Value& out) const {
        const Value* k0 = jdata_field(v, "_EnumKey_");
        const Value* c0 = jdata_field(v, "_EnumValue_");

        if (!k0 || !c0) {
            return false;
        }

        // the members decoded first: the codes may be an annotated (compressed) array
        bool ch;
        const Value dv = any_members(v, ch);
        const Value& keys = *jdata_field(dv, "_EnumKey_");
        const Value& codes = *jdata_field(dv, "_EnumValue_");
        std::vector<Value> kv;

        if (keys.is_array()) {
            kv = keys.array_items();
        } else if (keys.is_ndarray()) {
            const NDArray& a = keys.nd();

            for (std::uint64_t k = 0; k < a.numel(); ++k) {
                kv.push_back(a.dtype == DType::Char || a.dtype == DType::Byte ? Value(std::string(1, static_cast<char>(a.bytes()[k])))
                             : Value(a.get(k)));
            }
        } else {
            kv.push_back(keys);                 // a single key
        }

        // the codes in row-major order, and the shape to nest them in
        std::vector<std::uint64_t> c, dims;

        if (codes.is_ndarray()) {
            const NDArray a = codes.nd().order_free() ? codes.nd() : codes.nd().to_order(Order::RowMajor);
            dims = a.dims;

            if (!enum_codes(a, c)) {
                bad("_EnumValue_ holds a value that is not a code");
            }
        } else if (codes.is_array()) {
            for (std::size_t k = 0; k < codes.size(); ++k) {
                const Value& x = codes.array_items()[k];

                if (!x.is_number() || !(x.as_double() >= 0)) {
                    bad("_EnumValue_ holds a value that is not a code");
                }

                c.push_back(bits::to_u64(x.as_double()));
            }

            dims.assign(1, c.size());
        } else if (codes.is_number()) {
            c.push_back(bits::to_u64(codes.as_double()));
            dims.assign(1, 1);
        } else {
            return false;
        }

        std::vector<Value> flat;
        flat.reserve(c.size());

        for (std::size_t k = 0; k < c.size(); ++k) {
            if (c[k] > kv.size()) {
                bad("an _EnumValue_ code beyond _EnumKey_");
            }

            flat.push_back(c[k] ? kv[static_cast<std::size_t>(c[k] - 1)] : Value());
        }

        // nested as the codes are (a vector: one list)
        std::size_t big = 0;

        for (std::size_t k = 0; k < dims.size(); ++k) {
            big += dims[k] > 1;
        }

        if (dims.size() <= 1 || big <= 1) {
            out = Value::array(std::move(flat));
            return true;
        }

        std::size_t at = 0;
        out = nest(flat, dims, 0, at);
        return true;
    }

    static Value nest(const std::vector<Value>& flat, const std::vector<std::uint64_t>& dims, std::size_t d, std::size_t& at) {
        if (JDAI_UNLIKELY(stack_low())) {   // on a new stack when this one runs low
            return stack_hop([&]() {
                return nest(flat, dims, d, at);
            });
        }

        std::vector<Value> items;

        for (std::uint64_t i = 0; i < dims[d]; ++i) {
            items.push_back(d + 1 == dims.size() ? flat[at++] : nest(flat, dims, d + 1, at));
        }

        return Value::array(std::move(items));
    }

    Value any_members(const Value& v, bool& changed) const {
        changed = false;
        const Members& m = v.members();
        Members out;

        for (std::size_t k = 0; k < m.size(); ++k) {
            bool c;
            Value d = any(m[k].second, c);

            if (c && !changed) {
                changed = true;
                out.assign(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(k));
            }

            if (changed) {
                out.push_back(std::make_pair(m[k].first, d));
            }
        }

        return changed ? Value::object(std::move(out)) : v;
    }
};

// ----------------------------------------------------------------------
// Encoding
// ----------------------------------------------------------------------

/** @brief Sizes as the smallest unsigned type holding them (what jsonlab writes) */
Value uint_row(const std::vector<std::uint64_t>& d) {
    std::uint64_t mx = 0;

    for (std::size_t k = 0; k < d.size(); ++k) {
        mx = std::max(mx, d[k]);
    }

    const DType t = mx <= 255 ? DType::UInt8 : mx <= 65535 ? DType::UInt16 : mx <= 4294967295ULL ? DType::UInt32 : DType::UInt64;
    NDArray a = NDArray::make(t, std::vector<std::uint64_t>(1, d.size()));

    for (std::size_t k = 0; k < d.size(); ++k) {
        const std::uint64_t x = d[k];
        std::memcpy(a.buf.data + k * dtype_size(t), &x, dtype_size(t));   // little-endian hosts
    }

    return Value(std::move(a));
}

struct Encoder {
    const EncodeOptions& o;

    explicit Encoder(const EncodeOptions& opt) : o(opt) {}

    bool needs(const NDArray& a) const {
        if (a.dtype == DType::Char) {
            return a.complex;
        }

        if (a.numel() == 0) {
            // nothing to compress; annotated when asked, so the type and shape survive
            return a.complex || o.annotate || (o.annotate_nd && a.dims.size() > 2) || (o.annotate_bool && a.dtype == DType::Bool);
        }

        return a.complex || o.annotate || (o.annotate_nd && a.dims.size() > 2) || (o.annotate_bool && a.dtype == DType::Bool) ||
               (!o.compression.empty() && a.numel() > o.compress_min);
    }

    /** @brief Whether member k of an object is a _ByteStream_ of bytes: its payload is written as
     *  it is (Base64 text for JSON and YAML), never annotated */
    static bool byte_stream(const Members& m, std::size_t k) {
        const std::string& key = m[k].first;
        const Value& x = m[k].second;
        return (key == "_ByteStream_" || key == "x0x5F_ByteStream_" || key == "x_ByteStream_") && x.is_ndarray() && !x.nd().complex &&
               dtype_size(x.nd().dtype) == 1 && x.nd().dtype != DType::Char;
    }

    /** @brief The payload of a _ByteStream_ (see byte_stream) */
    Value byte_payload(const Value& x) const {
        if (!o.base64) {
            return x;
        }

        const NDArray& a = x.nd();
        const codec::Bytes t = codec::base64_encode(a.bytes(), static_cast<std::size_t>(a.nbytes()), 1);
        return Value(std::string(t.begin(), t.end()));
    }

    /** @brief Whether the codec codes labels with their neighbours (labelac): it takes the shape,
     *  and no byte shuffle */
    bool label_codec() const {
        const std::string m = first_applied();
        return m == "labelac" || m == "slabelac";
    }

    /** @brief The codec applied first: the last of several (comma-separated, as _ArrayZipType_
     *  lists them), else the only one */
    std::string first_applied() const {
        const std::size_t c = o.compression.rfind(',');
        return c == std::string::npos ? o.compression : o.compression.substr(c + 1);
    }

    /** @brief _ArrayZipType_: the codec's name, or the list of several */
    Value zip_type() const {
        if (o.compression.find(',') == std::string::npos) {
            return Value(o.compression);
        }

        std::vector<Value> names;
        const std::vector<std::string> ms = methods_of(o.compression);

        for (std::size_t k = 0; k < ms.size(); ++k) {
            names.push_back(Value(ms[k]));
        }

        return Value::array(std::move(names));
    }

    static Value bytes_value(const std::uint8_t* p, std::size_t n) {
        NDArray b = NDArray::make(DType::UInt8, std::vector<std::uint64_t>(1, n));

        if (n) {
            std::memcpy(b.buf.data, p, n);
        }

        return Value(std::move(b));
    }

    /** @brief Compressed bytes of n bytes of es-byte elements; nx, ny the two fastest dimensions
     *  (for labelac; 0: one row); scratch: buffers to work in (nullptr: its own) */
    Value payload(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx = 0, std::uint64_t ny = 1,
                  Scratch* scratch = nullptr) const {
        Scratch own;
        Scratch& s = scratch ? *scratch : own;
        std::size_t shuffle = label_codec() ? 0 : o.shuffle < 0 ? es : static_cast<std::size_t>(o.shuffle);
        codec::CodecOptions co;
        co.nthread = o.threads;

        if (shuffle > 1 && n % shuffle == 0) {
            co.plane = n / shuffle;
            std::uint8_t* shuffled = s.shuffled.get(n);
            codec::shuffle_bytes(p, shuffled, n / shuffle, shuffle);
            p = shuffled;
        }

        try {
            // several codecs: applied from the last in the list to the first (a label codec, which
            // takes the shape, only as the first applied)
            const std::vector<std::string> ms = methods_of(o.compression);
            const std::string m0 = ms.back();

            for (std::size_t k = 0; k + 1 < ms.size(); ++k) {
                if (ms[k] == "labelac" || ms[k] == "slabelac") {
                    bad("labelac and slabelac can only be the first codec applied (the last in the list)");
                }
            }

            if (ms.size() == 1 && !o.base64 && (m0 == "lz4" || m0 == "lz4hc") && codec::has_method(m0.c_str())) {
                // straight into the scratch buffer: no block of the worst size made, cleared and freed
                const std::size_t room = codec::lz4_bound(n);
                std::uint8_t* z = s.packed.get(room);
                return bytes_value(z, codec::lz4_compress_into(p, n, z, room, codec::lz4_level(m0, o.level)));
            }

            codec::Bytes z = m0 == "slabelac" ? codec::slabelac_compress(p, n, es, nx ? nx : n / std::max<std::size_t>(es, 1), ny)
                             : label_codec() ? codec::labelac_compress(p, n, es, nx ? nx : n / std::max<std::size_t>(es, 1), ny)
                             : codec::compress(m0.c_str(), p, n, o.level, co);

            co.plane = 0;

            for (std::size_t k = ms.size() - 1; k-- > 0;) {
                z = codec::compress(ms[k].c_str(), z.data(), z.size(), o.level, co);
            }

            if (o.base64) {
                // JSON: the payload's Base64 text, unless the codec's output is text already (the
                // base64 codec's, applied last: stored as the string)
                if (ms.front() == "base64") {
                    return Value(std::string(z.begin(), z.end()));
                }

                const codec::Bytes t = codec::base64_encode(z.data(), z.size(), 1);
                return Value(std::string(t.begin(), t.end()));
            }

            return bytes_value(z.data(), z.size());
        } catch (const std::invalid_argument& e) {
            bad(e.what());
        }
    }

    /** @brief The annotation m of array a, finished with its chunks: flat chunks of the pre-processed
     *  buffer pre (one-element cs), else N-D tiles of a's own dimensions (in _ArraySize_
     *  coordinates; missing trailing entries the full extent), each tile compressed on its own, on
     *  jdai's threads. With o.chunk_constants a tile of one value is that number; with o.chunk_index
     *  an _ArrayChunkIndex_ (filled in by the BJData writer) comes before _ArrayZipData_. pre has no data
     *  for N-D tiles of a complex array */
    Value chunked(const NDArray& a, const NDArray& pre, bool colmajor, std::size_t es, const std::vector<std::uint64_t>& zs, Members m,
                  std::vector<std::uint64_t> cs) const {
        const bool flat = cs.size() == 1;

        if (!flat) {
            if (cs.size() > a.dims.size()) {
                bad("chunks have more dimensions than the array");
            }

            for (std::size_t k = cs.size(); k < a.dims.size(); ++k) {
                cs.push_back(a.dims[k]);
            }

            for (std::size_t k = 0; k < cs.size(); ++k) {
                if (cs[k] == 0) {
                    bad("chunks hold a zero");
                }

                cs[k] = std::max<std::uint64_t>(1, std::min(cs[k], a.dims[k]));
            }
        } else if (cs[0] == 0) {
            bad("chunks hold a zero");
        }

        std::unique_ptr<chunks::Grid> g;

        try {
            g.reset(new chunks::Grid(chunk_grid(cs, a.nbytes(), es, zs, flat ? nullptr : &a.dims, colmajor, a.complex ? 2 : 1)));
        } catch (const std::invalid_argument& e) {
            bad(e.what());
        }

        // N-D tiles of a complex array are split into their planes one by one, from the array itself
        g->pairs = a.complex && !flat;
        const std::uint8_t* const all = g->pairs ? a.bytes() : pre.bytes();

        std::vector<Value> parts(static_cast<std::size_t>(g->ntiles));
        const DType dt = pre.dtype;
        ScratchPool pool;
        parallel_jobs(parts.size(), [&](std::size_t c) {
            const std::size_t tb = static_cast<std::size_t>(g->tile_numel(c)) * es * g->planes;
            const ScratchPool::Lease lease(pool);
            const std::uint8_t* src;

            if (g->planes == 1 && g->contiguous(c)) {
                src = all + static_cast<std::size_t>(g->first(c)) * es;
            } else {
                std::uint8_t* tile = lease.get()->tile.get(tb);
                g->gather(c, all, tile);
                src = tile;
            }

            if (o.chunk_constants && constant_tile(src, tb, es, g->planes, dt, parts[c])) {
                return;
            }

            std::uint64_t nx = 0, ny = 1;

            if (!flat && g->planes == 1 && label_codec()) {
                // the tile's own two fastest extents (its data are row-major within it, or
                // column-major for an array kept so)
                std::vector<std::uint64_t> origin, ext;
                g->tile(c, origin, ext);

                if (!ext.empty()) {
                    nx = colmajor ? ext.front() : ext.back();
                    ny = ext.size() > 1 ? (colmajor ? ext[1] : ext[ext.size() - 2]) : 1;
                }
            }

            parts[c] = payload(src, tb, es, nx, ny, lease.get());
        });
        m.push_back(std::make_pair(std::string("_ArrayChunks_"), uint_row(cs)));

        if (o.chunk_index && !o.base64) {
            NDArray ix = NDArray::make(DType::UInt64, std::vector<std::uint64_t>(1, g->ntiles + 1));
            std::memset(ix.buf.data, 0, ix.nbytes());
            m.push_back(std::make_pair(std::string("_ArrayChunkIndex_"), Value(std::move(ix))));
        }

        Value list = Value::array();

        for (std::size_t c = 0; c < parts.size(); ++c) {
            list.push_back(std::move(parts[c]));
        }

        m.push_back(std::make_pair(std::string("_ArrayZipData_"), std::move(list)));
        return Value::object(std::move(m));
    }

    /** @brief Whether a tile's elements are all one value (imaginary parts 0) that a number keeps
     *  exactly; out: that number */
    static bool constant_tile(const std::uint8_t* p, std::size_t n, std::size_t es, std::size_t planes, DType dt, Value& out) {
        const std::size_t pb = n / planes;

        if (pb < es) {
            return false;
        }

        for (std::size_t k = es; k < pb; k += es) {
            if (std::memcmp(p + k, p, es) != 0) {
                return false;
            }
        }

        for (std::size_t k = pb; k < n; ++k) {
            if (p[k] != 0) {
                return false;
            }
        }

        double d = 0;
        nd::convert(p, dt, reinterpret_cast<std::uint8_t*>(&d), DType::Double, 1);
        std::uint8_t back[16] = {0};
        nd::convert(reinterpret_cast<const std::uint8_t*>(&d), DType::Double, back, dt, 1);

        if (std::memcmp(back, p, es) != 0 && d == d) {
            return false;               // a 64-bit integer a double cannot hold
        }

        // (-0.0 stays a double: the integer 0 has no sign)
        if (d == d && d == std::floor(d) && std::fabs(d) < 2147483647.0 && !(d == 0 && std::signbit(d))) {
            out = Value(static_cast<int>(d));
        } else {
            out = Value(d);
        }

        return true;
    }

    /** @brief Whether an array of n bytes (one plane of a complex one) without a chunk shape is
     *  stored in blocks */
    bool in_blocks(std::size_t n) const {
        if (!o.block_bytes || o.shuffle == 0 || o.base64 || n / 4 < o.block_bytes) {
            return false;
        }

        const std::string& c = o.compression;
        return (c == "zstd" && o.level <= 9) || c == "lz4" || c == "lz4hc" || c == "zlib" || c == "gzip";
    }

    Value annotate(const NDArray& a0) const {
        const bool keep = o.keep_order && a0.order == Order::ColMajor && !a0.order_free();
        const NDArray a = keep || a0.order == Order::RowMajor || a0.order_free() ? a0 : a0.to_order(Order::RowMajor);
        const std::uint64_t numel = a.numel();
        const std::size_t es = dtype_size(a.dtype);
        Members m;
        m.push_back(std::make_pair(std::string("_ArrayType_"), Value(std::string(a.dtype == DType::Byte ? "byte" : dtype_name(a.dtype)))));
        m.push_back(std::make_pair(std::string("_ArraySize_"), uint_row(a.dims)));

        if (keep) {
            m.push_back(std::make_pair(std::string("_ArrayOrder_"), Value("c")));
        }

        if (a.complex) {
            m.push_back(std::make_pair(std::string("_ArrayIsComplex_"), Value(true)));
        }

        // the pre-processed array: the flat data, or [real parts; imaginary parts]
        const DType dt = a.dtype == DType::Bool || a.dtype == DType::Byte ? DType::UInt8 : a.dtype;
        const bool zip = !o.compression.empty() && numel > o.compress_min;
        const std::size_t eb = es * (a.complex ? 2 : 1);
        const std::vector<std::uint64_t> cs = !zip ? std::vector<std::uint64_t>()
                                              : o.chunk_auto ? auto_chunks(a.dims, eb)
                                              : o.chunks.empty() && in_blocks(static_cast<std::size_t>(numel) * es) ? block_chunks(a.dims, es, o.block_bytes, keep)
                                              : o.chunks;
        NDArray pre;

        if (a.complex && cs.size() > 1) {
            pre.dtype = dt;                 // (the tiles are made from a: see chunked)
        } else if (a.complex) {
            pre = NDArray::make(dt, {2, numel});
            nd::split_complex(a.bytes(), pre.buf.data, pre.buf.data + static_cast<std::size_t>(numel) * es, static_cast<std::size_t>(numel), es);
        } else {
            pre = a;
            pre.dtype = dt;
            pre.dims.assign(1, numel);
            pre.order = Order::RowMajor;
        }

        if (!zip) {
            m.push_back(std::make_pair(std::string("_ArrayData_"), Value(pre)));
            return Value::object(std::move(m));
        }

        if (o.shuffle != 0 && !label_codec()) {
            m.push_back(std::make_pair(std::string("_ArrayShuffle_"), Value(static_cast<int>(o.shuffle < 0 ? es : static_cast<std::size_t>(o.shuffle)))));
        }

        std::vector<std::uint64_t> zs;
        zs.push_back(a.complex ? 2 : 1);
        zs.push_back(numel);
        m.push_back(std::make_pair(std::string("_ArrayZipSize_"), uint_row(zs)));
        m.push_back(std::make_pair(std::string("_ArrayZipType_"), zip_type()));

        if (!cs.empty()) {
            return chunked(a, pre, keep, es, zs, std::move(m), cs);
        }

        // (labelac: the array's two fastest dimensions, the last ones, or the first ones when it is
        // kept column-major; a complex array's planes as rows)
        std::uint64_t nx = 0, ny = 1;

        if (!a.complex && !a.dims.empty()) {
            nx = keep ? a.dims.front() : a.dims.back();
            ny = a.dims.size() > 1 ? (keep ? a.dims[1] : a.dims[a.dims.size() - 2]) : 1;
        }

        m.push_back(std::make_pair(std::string("_ArrayZipData_"), payload(pre.bytes(), pre.nbytes(), es, nx, ny)));
        return Value::object(std::move(m));
    }

    // annotations made ahead, in parallel, in the order any() meets the arrays (nullptr: inline)
    mutable const std::vector<Value>* pre = nullptr;
    mutable std::size_t next_pre = 0;

    /** @brief The arrays of a tree that need an annotation, in the order any() visits them */
    void collect(const Value& root, std::vector<const NDArray*>& jobs) const {
        // depth first and in order, on a stack of its own: a tree of any depth, no call per node
        std::vector<std::pair<const Value*, std::size_t>> st(1, std::make_pair(&root, std::size_t(0)));

        while (!st.empty()) {
            const Value& v = *st.back().first;

            if (v.is_ndarray()) {
                if (needs(v.nd())) {
                    jobs.push_back(&v.nd());
                }

                st.pop_back();
                continue;
            }

            const std::size_t k = st.back().second++;

            if (k >= (v.is_object() || v.is_array() ? v.size() : 0)) {
                st.pop_back();
            } else if (v.is_array()) {
                st.push_back(std::make_pair(&v.array_items()[k], std::size_t(0)));
            } else if (!byte_stream(v.members(), k)) {
                st.push_back(std::make_pair(&v.members()[k].second, std::size_t(0)));
            }
        }
    }

    /** @brief A list of strings (and nulls) with few distinct ones as an enumeration; false if not */
    bool enumerate(const Value& v, Value& out) const {
        const std::vector<Value>& items = v.array_items();
        const std::size_t n = items.size();

        if (!o.enums || n < o.enum_min || n == 0) {
            return false;
        }

        const std::size_t limit = static_cast<std::size_t>(static_cast<double>(n) * o.enum_ratio);
        std::unordered_map<std::string, std::uint32_t> index;
        std::vector<const Value*> keys;
        std::vector<std::uint32_t> codes(n);

        for (std::size_t k = 0; k < n; ++k) {
            const Value& x = items[k];

            if (x.is_null()) {
                codes[k] = 0;
                continue;
            }

            if (!x.is_string()) {
                return false;
            }

            std::unordered_map<std::string, std::uint32_t>::iterator it = index.find(x.str());

            if (it == index.end()) {
                if (keys.size() >= limit) {
                    return false;           // too many distinct strings
                }

                keys.push_back(&x);
                it = index.insert(std::make_pair(x.str(), static_cast<std::uint32_t>(keys.size()))).first;
            }

            codes[k] = it->second;
        }

        if (keys.empty()) {
            return false;
        }

        const DType t = keys.size() < 256 ? DType::UInt8 : keys.size() < 65536 ? DType::UInt16 : DType::UInt32;
        NDArray c = NDArray::make(t, std::vector<std::uint64_t>(1, n));

        for (std::size_t k = 0; k < n; ++k) {
            if (t == DType::UInt8) {
                c.mutable_data<std::uint8_t>()[k] = static_cast<std::uint8_t>(codes[k]);
            } else if (t == DType::UInt16) {
                c.mutable_data<std::uint16_t>()[k] = static_cast<std::uint16_t>(codes[k]);
            } else {
                c.mutable_data<std::uint32_t>()[k] = codes[k];
            }
        }

        std::vector<Value> kv;
        kv.reserve(keys.size());

        for (std::size_t k = 0; k < keys.size(); ++k) {
            kv.push_back(*keys[k]);
        }

        Members m;
        m.push_back(std::make_pair(std::string("_EnumKey_"), Value::array(std::move(kv))));
        // the codes are not among the collected jobs: annotated here when they are compressed; else a
        // plain integer list (their type does not matter, and readers such as jsonlab's take that best)
        const bool zip = !o.compression.empty() && c.numel() > o.compress_min;
        m.push_back(std::make_pair(std::string("_EnumValue_"), zip ? annotate(c) : Value(std::move(c))));
        out = Value::object(std::move(m));
        return true;
    }

    /** @brief Whether encoding leaves v as it is: no array to annotate, no list of strings long
     *  enough to be an enumeration (a walk without copies) */
    bool plain(const Value& v) const {
        if (JDAI_UNLIKELY(stack_low())) {   // on a new stack when this one runs low
            return stack_hop([&]() {
                return plain(v);
            });
        }

        if (v.is_ndarray()) {
            return !needs(v.nd());
        }

        if (v.is_array()) {
            const std::vector<Value>& in = v.array_items();

            if (o.enums && in.size() >= o.enum_min) {
                for (std::size_t k = 0; k < in.size(); ++k) {
                    if (in[k].is_string()) {
                        return false;       // may be an enumeration: the full pass decides
                    }

                    if (!in[k].is_null()) {
                        break;
                    }
                }
            }

            for (std::size_t k = 0; k < in.size(); ++k) {
                if (!plain(in[k])) {
                    return false;
                }
            }

            return true;
        }

        if (v.is_object()) {
            const Members& m = v.members();

            for (std::size_t k = 0; k < m.size(); ++k) {
                if (!plain(m[k].second)) {
                    return false;
                }
            }
        }

        return true;
    }

    Value any(const Value& v) const {
        if (JDAI_UNLIKELY(stack_low())) {   // on a new stack when this one runs low
            return stack_hop([&]() {
                return any(v);
            });
        }

        if (v.is_ndarray()) {
            if (!needs(v.nd())) {
                return v;
            }

            return pre ? (*pre)[next_pre++] : annotate(v.nd());
        }

        Value en;

        if (v.is_array() && enumerate(v, en)) {
            return en;
        }

        // a list or object is built again only from its first changed item: else it is shared as it is
        if (v.is_array()) {
            const std::vector<Value>& in = v.array_items();
            std::vector<Value> items;

            bool changed = false;

            for (std::size_t k = 0; k < in.size(); ++k) {
                Value x = any(in[k]);

                if (!changed && !x.same(in[k])) {
                    changed = true;
                    items.reserve(in.size());
                    items.assign(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(k));
                }

                if (changed) {
                    items.push_back(std::move(x));
                }
            }

            if (!changed) {
                return v;
            }

            Value out = Value::array(std::move(items));
            out.set_records(v.records());   // a struct array's mark kept
            return out;
        }

        if (v.is_object()) {
            const Members& in = v.members();
            Members m;
            bool changed = false;

            for (std::size_t k = 0; k < in.size(); ++k) {
                Value x = byte_stream(in, k) ? byte_payload(in[k].second) : any(in[k].second);

                if (!changed && !x.same(in[k].second)) {
                    changed = true;
                    m.reserve(in.size());
                    m.assign(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(k));
                }

                if (changed) {
                    m.push_back(std::make_pair(in[k].first, std::move(x)));
                }
            }

            return changed ? Value::object(std::move(m)) : v;
        }

        return v;
    }
};

} // namespace

Value jdata_decode(const Value& v, const DecodeOptions& o) {
    Decoder d(o);
    bool changed;
    std::vector<const Value*> jobs;
    Decoder::collect(v, jobs);

    if (jobs.size() < 2 || threads() < 2) {
        return d.any(v, changed);
    }

    // several arrays: decoded side by side, each with its share of the threads
    std::vector<std::pair<bool, Value>> done(jobs.size());
    parallel_jobs(jobs.size(), [&](std::size_t k) {
        Decoder dk(o);
        done[k].first = dk.array(*jobs[k], done[k].second) || dk.bytestream(*jobs[k], done[k].second);
    });
    d.pre = &done;
    return d.any(v, changed);
}

bool jdata_is_annotated(const Value& v) {
    return Decoder::job_node(v);
}

void jdata_decode_many(const std::vector<const Value*>& nodes, std::vector<Value>& out, std::vector<bool>& ok, const DecodeOptions& o) {
    out.resize(nodes.size());
    std::vector<char> done(nodes.size(), 0);
    parallel_jobs(nodes.size(), [&](std::size_t k) {
        Decoder d(o);
        done[k] = (d.array(*nodes[k], out[k]) || d.bytestream(*nodes[k], out[k])) ? 1 : 0;
    });
    ok.assign(done.begin(), done.end());
}

bool jdata_decode_array(const Value& v, Value& out, const DecodeOptions& o) {
    Decoder d(o);
    return v.is_object() && d.array(v, out);
}

bool jdata_decode_region(const Value& v, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi, Value& out,
                         const DecodeOptions& o, const std::function<Value(std::uint64_t)>& fetch) {
    Decoder d(o);
    return v.is_object() && d.region(v, lo, hi, out, fetch);
}

std::vector<std::uint64_t> block_chunks(const std::vector<std::uint64_t>& dims, std::size_t elem_bytes, std::size_t block_bytes, bool colmajor) {
    std::vector<std::uint64_t> cs(dims.size(), 1);
    std::uint64_t room = std::max<std::uint64_t>(1, block_bytes / std::max<std::size_t>(1, elem_bytes));   // elements

    for (std::size_t j = 0; j < dims.size(); ++j) {
        const std::size_t k = colmajor ? j : dims.size() - 1 - j;
        const std::uint64_t d = dims[k];

        if (d <= room) {
            cs[k] = std::max<std::uint64_t>(1, d);
            room /= cs[k];
            continue;
        }

        const std::uint64_t pieces = (d + room - 1) / room;
        cs[k] = (d + pieces - 1) / pieces;
        break;
    }

    return cs;
}

std::vector<std::uint64_t> auto_chunks(const std::vector<std::uint64_t>& dims, std::size_t elem_bytes) {
    const std::size_t nd = dims.size();
    const double es = static_cast<double>(std::max<std::size_t>(1, elem_bytes));
    double bytes = es;

    for (std::size_t k = 0; k < nd; ++k) {
        bytes *= static_cast<double>(dims[k]);
    }

    if (nd < 2 || bytes < 2.0 * 1048576) {
        return std::vector<std::uint64_t>();    // one payload (zstd and zlib still split large ones)
    }

    // the elements of a tile, then the dimensions shorter than an even share of them taken whole
    double left = (bytes <= 64.0 * 1048576 ? 262144.0 : 1048576.0) / es;
    std::vector<std::uint64_t> cs(nd, 0);
    std::size_t open = nd;
    double edge = 1;

    for (bool again = true; again && open > 0;) {
        again = false;
        edge = std::pow(std::max(left, 1.0), 1.0 / static_cast<double>(open));

        for (std::size_t k = 0; k < nd; ++k) {
            if (cs[k] == 0 && static_cast<double>(dims[k]) <= edge) {
                cs[k] = std::max<std::uint64_t>(1, dims[k]);
                left /= static_cast<double>(cs[k]);
                --open;
                again = true;
            }
        }
    }

    // the others share the rest evenly, as powers of two
    const std::uint64_t e = std::uint64_t(1) << static_cast<int>(std::min(62.0, std::max(0.0, std::floor(std::log2(edge) + 0.5))));

    for (std::size_t k = 0; k < nd; ++k) {
        if (cs[k] == 0) {
            cs[k] = std::min(e, dims[k]);
        }
    }

    return cs;
}

Value jdata_encode(const Value& v, const EncodeOptions& o) {
    Encoder e(o);

    if (e.plain(v)) {
        return v;                           // nothing to encode (a document of plain values)
    }

    std::vector<const NDArray*> jobs;
    e.collect(v, jobs);

    if (jobs.size() < 2 || threads() < 2) {
        return e.any(v);
    }

    // several arrays: annotated (and compressed) side by side, each with its share of the threads
    std::vector<Value> done(jobs.size());
    parallel_jobs(jobs.size(), [&](std::size_t k) {
        done[k] = e.annotate(*jobs[k]);
    });
    e.pre = &done;
    return e.any(v);
}

bool sparse_view(const Value& v, SparseView& s) {
    if (!truthy(jdata_field(v, "_ArrayIsSparse_"))) {
        return false;
    }

    const Value* d = jdata_field(v, "_ArrayData_");
    const std::vector<std::uint64_t> size = uint_list(jdata_field(v, "_ArraySize_"), "_ArraySize_");

    if (!d || !d->is_ndarray() || d->nd().dtype != DType::Double || d->nd().dims.size() != 2 || size.size() != 2) {
        return false;
    }

    s = SparseView();
    s.rows = size[0];
    s.cols = size[1];
    dtype_from_name(text_of(jdata_field(v, "_ArrayType_")), s.dtype);
    s.complex = truthy(jdata_field(v, "_ArrayIsComplex_"));
    const NDArray a = d->nd().to_order(Order::RowMajor);
    const std::uint64_t R = a.dims[0], nnz = a.dims[1];

    if (R != (s.complex ? 4u : 3u)) {
        return false;
    }

    const double* p = a.data<double>();

    for (std::uint64_t k = 0; k < nnz; ++k) {
        if (p[k] < 1 || p[nnz + k] < 1 || p[k] > static_cast<double>(s.rows) || p[nnz + k] > static_cast<double>(s.cols)) {
            throw Error("jdata: a sparse index out of range");
        }

        s.i.push_back(static_cast<std::uint64_t>(p[k]) - 1);
        s.j.push_back(static_cast<std::uint64_t>(p[nnz + k]) - 1);
        s.re.push_back(p[2 * nnz + k]);

        if (s.complex) {
            s.im.push_back(p[3 * nnz + k]);
        }
    }

    return true;
}

} // namespace jdai

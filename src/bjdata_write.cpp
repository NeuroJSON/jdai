// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bjdata_write.cpp
 * @brief   The BJData (Draft 4) and UBJSON (Draft 12) writer
 *
 * The output is built as pieces, as the writer of mimagen's native files does: bytes of its own,
 * and large array payloads referenced where they lie, so a file is written without an encode
 * buffer. Lengths and counts take the smallest integer type (U i u I m l M L, as jsonlab's
 * savebj picks them), one-character ASCII strings are written as C, and N-D arrays carry an
 * optimized dimension list ([[...]] when column-major).
 */

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "bits.hpp"
#include "fileio.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/mmap.hpp"
#include "jdai/jdai.hpp"
#include "jdai/stream.hpp"
#include "mmap_internal.hpp"
#include "ndops.hpp"
#include "threads.hpp"

namespace jdai {

namespace internal {

/** @brief A piece of a BjdataStream's output: its own bytes or a referenced payload (outside the unnamed
 *         namespace, as BjdataStream::Impl holds them) */
struct Chunk {
    std::string own;
    const std::uint8_t* ext = nullptr;
    std::size_t n = 0;
    std::shared_ptr<void> keep;
};

} // namespace internal

namespace {

using internal::Chunk;

const std::size_t kPieceBytes = std::size_t(1) << 20;      // a stream's document is kept in pieces of about this size
const std::size_t kExternalMin = std::size_t(64) << 10;   // payloads at least this large are referenced

struct BjWriter {
    const WriteOptions& o;
    std::string& cur;                       ///< bytes not yet in a chunk
    std::vector<Chunk>* chunks;             ///< nullptr: everything goes into cur
    const bool big;
    const bool swap;
    std::size_t flushed = 0;                ///< bytes already moved into chunks
    std::size_t origin = 0;                 ///< where the written value starts (o.locate)
    int level = 0;                          ///< container nesting (o.locate)
    std::string member;                     ///< the path of the top-level member being written

    /** @brief Bytes written so far, from the start of the output */
    std::size_t pos() const {
        return flushed + cur.size();
    }

    void locate(const std::string& path, std::size_t a, std::size_t b) {
        MmapEntry e;
        e.path = path;
        e.start = a - origin + 1;
        e.length = b - a;
        e.fields = 4;
        o.locate->entries.push_back(e);
    }

    BjWriter(const WriteOptions& opt, std::string& out, std::vector<Chunk>* ch)
        : o(opt), cur(out), chunks(ch), big(opt.ubjson), swap(opt.ubjson == [] {
        const std::uint16_t one = 1;
        unsigned char b;
        std::memcpy(&b, &one, 1);
        return b == 1;
    }()) {}

    void put(char c) {
        cur.push_back(c);
    }

    void put(const void* p, std::size_t n) {
        cur.append(static_cast<const char*>(p), n);
    }

    /** @brief Array memory: referenced when large and the output is in pieces, else copied */
    void payload(const std::uint8_t* p, std::size_t n, const std::shared_ptr<void>& keep, std::size_t es) {
        if (swap && es > 1) {
            const std::size_t at = cur.size();
            cur.append(reinterpret_cast<const char*>(p), n);

            for (std::size_t k = at; k < cur.size(); k += es) {
                std::reverse(&cur[k], &cur[k] + es);
            }

            return;
        }

        if (chunks && n >= kExternalMin) {
            Chunk c;
            c.own.swap(cur);
            flushed += c.own.size() + n;
            chunks->push_back(std::move(c));
            Chunk e;
            e.ext = p;
            e.n = n;
            e.keep = keep;
            chunks->push_back(e);
            cur.clear();
            return;
        }

        put(p, n);
    }

    /** @brief nb bytes of bits in the output byte order */
    void word(std::uint64_t bits, int nb) {
        char b[8];

        for (int k = 0; k < nb; ++k) {
            b[big ? nb - 1 - k : k] = static_cast<char>((bits >> (8 * k)) & 0xFF);
        }

        put(b, static_cast<std::size_t>(nb));
    }

    /** @brief A nonnegative integer in the smallest type (BJData: U u m M; UBJSON: U I l L) */
    char count_marker(std::uint64_t c) const {
        if (c <= 255) {
            return 'U';
        }

        if (big) {
            return c <= 32767 ? 'I' : c <= 2147483647ULL ? 'l' : 'L';
        }

        return c <= 65535 ? 'u' : c <= 4294967295ULL ? 'm' : 'M';
    }

    static int marker_bytes(char m) {
        return m == 'U' || m == 'i' ? 1 : m == 'u' || m == 'I' ? 2 : m == 'm' || m == 'l' ? 4 : 8;
    }

    void count(std::uint64_t c) {
        const char m = count_marker(c);
        put(m);
        word(c, marker_bytes(m));
    }

    // ---- alignment (o.align) ----

    /** @brief The bytes count(c) writes */
    std::size_t count_bytes(std::uint64_t c) const {
        return 1 + static_cast<std::size_t>(marker_bytes(count_marker(c)));
    }

    /** @brief The bytes of the header ndarray() writes before an uncompressed payload of v's
     *  elements; 0 when it writes none (no N-D array, booleans, UBJSON, compact, empty) */
    std::size_t payload_header(const Value& v) const {
        if (o.align < 2 || !v.is_ndarray() || o.compact || big) {
            return 0;
        }

        const NDArray& a = v.nd();

        if (a.complex || a.dtype == DType::Bool || a.numel() == 0) {
            return 0;
        }

        if (a.dims.size() == 1) {
            return 4 + count_bytes(a.dims[0]);   // [ $ t # count
        }

        const bool write_cm = a.order == Order::ColMajor && !a.order_free() && o.keep_order;
        const std::uint64_t mx = *std::max_element(a.dims.begin(), a.dims.end());
        // [ $ t # ([) [ $ m # count dims... (])
        return 4 + (write_cm ? 2 : 0) + 4 + count_bytes(a.dims.size()) +
               a.dims.size() * static_cast<std::size_t>(marker_bytes(count_marker(mx)));
    }

    /** @brief Whether a member's array is aligned: not those of JData annotations (sizes, compressed
     *  bytes, indices: small or of no use aligned), except the plain data of _ArrayData_ */
    static bool aligned_member(const std::string& key) {
        return key.size() < 3 || key.front() != '_' || key.back() != '_' || key == "_ArrayData_";
    }

    /** @brief No-op bytes so that a payload `ahead` bytes from here starts at a multiple of
     *  o.align (written where a no-op may stand: before an item, a key or a root) */
    void pad(std::size_t ahead) {
        if (o.align < 2 || ahead == 0) {
            return;
        }

        const std::size_t r = (pos() + ahead) % o.align;

        if (r) {
            cur.append(o.align - r, 'N');
        }
    }

    void key(const std::string& s) {
        count(s.size());
        put(s.data(), s.size());
    }

    void string(const std::string& s) {
        if (s.size() == 1 && static_cast<unsigned char>(s[0]) < 128) {
            put('C');
            put(s[0]);
            return;
        }

        put('S');
        key(s);
    }

    // ---- numbers ----

    /** @brief The marker a number of type t is written with (UBJSON lacks u, m, M, h, B) */
    char marker_of(DType t) const {
        if (!big) {
            return dtype_marker(t);
        }

        switch (t) {
            case DType::UInt16:
                return 'l';

            case DType::UInt32:
            case DType::UInt64:
                return 'L';

            case DType::Half:
                return 'd';

            case DType::Byte:
            case DType::Bool:
                return 'U';

            default:
                return dtype_marker(t);
        }
    }

    /** @brief The payload of one number of type t, written as marker m */
    void number_bits(const Value& v, char m) {
        switch (m) {
            case 'i':
            case 'U':
            case 'B':
            case 'C':
                word(v.as_uint64(), 1);
                return;

            case 'I':
            case 'u':
                word(v.as_uint64(), 2);
                return;

            case 'l':
            case 'm':
                word(v.as_uint64(), 4);
                return;

            case 'L':
            case 'M':
                word(v.as_uint64(), 8);
                return;

            case 'h':
                word(float_to_half(static_cast<float>(v.as_double())), 2);
                return;

            case 'd': {
                const float f = static_cast<float>(v.as_double());
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                word(u, 4);
                return;
            }

            default: {
                const double d = v.as_double();
                std::uint64_t u;
                std::memcpy(&u, &d, 8);
                word(u, 8);
            }
        }
    }

    /** @brief The smallest integer marker holding the range [lo, hi] (jsonlab's order: U i u I m l M L;
     *  UBJSON: U i I l L); 0 when none does */
    char smallest(bool lo_neg, std::uint64_t lo_mag, bool hi_neg, std::uint64_t hi_mag) const {
        static const char kB[] = {'U', 'i', 'u', 'I', 'm', 'l', 'M', 'L'};
        static const char kU[] = {'U', 'i', 'I', 'l', 'L'};
        const char* t = big ? kU : kB;
        const int nt = big ? 5 : 8;

        for (int k = 0; k < nt; ++k) {
            const char m = t[k];
            const int bits = marker_bytes(m) * 8;
            const bool sign = m == 'i' || m == 'I' || m == 'l' || m == 'L';
            bool ok = true;

            for (int e = 0; e < 2 && ok; ++e) {
                const bool neg = e ? hi_neg : lo_neg;
                const std::uint64_t mag = e ? hi_mag : lo_mag;

                if (!sign) {
                    ok = (!neg || mag == 0) && (bits == 64 || mag <= (std::uint64_t(1) << bits) - 1);
                } else {
                    const std::uint64_t lim = std::uint64_t(1) << (bits - 1);
                    ok = neg ? mag <= lim : mag <= lim - 1;
                }
            }

            if (ok) {
                return m;
            }
        }

        return 0;
    }

    /** @brief Sign and magnitude of an integral number; false when it is not one */
    static bool integral(const Value& v, bool& neg, std::uint64_t& mag) {
        const DType t = v.dtype();

        if (dtype_is_signed(t)) {
            const std::int64_t i = v.as_int64();
            neg = i < 0;
            mag = neg ? std::uint64_t(0) - static_cast<std::uint64_t>(i) : static_cast<std::uint64_t>(i);
            return true;
        }

        if (dtype_is_integer(t)) {
            neg = false;
            mag = v.as_uint64();
            return true;
        }

        if (t == DType::Single || t == DType::Double) {
            const double d = v.as_double();

            if (!(d == std::floor(d)) || std::isinf(d)) {
                return false;
            }

            neg = d < 0;
            const double a = std::fabs(d);
            mag = a >= 18446744073709551616.0 ? std::numeric_limits<std::uint64_t>::max() : static_cast<std::uint64_t>(a);
            return true;
        }

        return false;
    }

    void compact_number(const Value& v, bool neg, std::uint64_t mag) {
        const char m = smallest(neg, mag, neg, mag);

        if (!m || (v.is_number() && !dtype_is_integer(v.dtype()) && std::fabs(v.as_double()) >= 18446744073709551616.0)) {
            // too large for any integer type: a high-precision number (its decimal text)
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.0f", v.as_double());
            put('H');
            key(buf);
            return;
        }

        put(m);
        word(neg ? std::uint64_t(0) - mag : mag, marker_bytes(m));
    }

    void number(const Value& v) {
        bool neg;
        std::uint64_t mag;

        if (o.compact && integral(v, neg, mag)) {
            compact_number(v, neg, mag);
            return;
        }

        // UBJSON: unsigned values beyond int64 have no type; write their decimal text
        if (big && v.dtype() == DType::UInt64 && v.as_uint64() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            const std::string t = std::to_string(v.as_uint64());
            put('H');
            key(t);
            return;
        }

        const char m = marker_of(v.dtype());
        put(m);
        number_bits(v, m);
    }

    // ---- N-D arrays ----

    void dims_list(const std::vector<std::uint64_t>& dims) {
        const std::uint64_t mx = *std::max_element(dims.begin(), dims.end());
        const char m = count_marker(mx);
        put('[');
        put('$');
        put(m);
        put('#');
        count(dims.size());

        for (std::size_t k = 0; k < dims.size(); ++k) {
            word(dims[k], marker_bytes(m));
        }
    }

    /** @brief Booleans (no typed form) and UBJSON N-D arrays: nested lists in row-major order */
    void nested(const NDArray& a0) {
        const NDArray a = a0.order == Order::RowMajor || a0.order_free() ? a0 : a0.to_order(Order::RowMajor);
        std::vector<std::uint64_t> dims = a.dims;

        if (bits::too_many_empty_rows(a.dims)) {
            throw Error("bjdata: an array without elements has too many empty rows for lists");
        }

        std::uint64_t k = 0;
        nested_level(a, dims, 0, k);
    }

    void nested_level(const NDArray& a, const std::vector<std::uint64_t>& dims, std::size_t level, std::uint64_t& k) {
        const std::uint64_t len = dims[level];

        if (level + 1 == dims.size() && a.dtype != DType::Bool && len > 1) {
            // the innermost rows typed
            typed_payload(a, k, len);
            k += len;
            return;
        }

        put('[');

        for (std::uint64_t i = 0; i < len; ++i) {
            if (level + 1 < dims.size()) {
                nested_level(a, dims, level + 1, k);
            } else if (a.dtype == DType::Bool) {
                put(a.bytes()[k++] ? 'T' : 'F');
            } else {
                scalar_element(a, k++);
            }
        }

        put(']');
    }

    Value element(const NDArray& a, std::uint64_t k) const {
        const std::uint8_t* q = a.bytes() + static_cast<std::size_t>(k) * a.elem_size();
        std::uint64_t u = 0;
        std::memcpy(&u, q, dtype_size(a.dtype));

        if (dtype_is_signed(a.dtype)) {
            const int bits = static_cast<int>(dtype_size(a.dtype)) * 8;
            std::int64_t s = static_cast<std::int64_t>(u);

            if (bits < 64 && ((u >> (bits - 1)) & 1)) {
                s = static_cast<std::int64_t>(u | (~std::uint64_t(0) << bits));
            }

            return Value::integer(s, a.dtype);
        }

        if (dtype_is_integer(a.dtype) || a.dtype == DType::Byte) {
            return Value::uinteger(u, a.dtype);
        }

        return Value::number(a.dtype, a.get(k));
    }

    void scalar_element(const NDArray& a, std::uint64_t k) {
        if (a.dtype == DType::Char) {
            put('C');
            put(static_cast<char>(a.bytes()[k]));
            return;
        }

        number(element(a, k));
    }

    /** @brief [$t#len and len elements from element k (converted when the marker's width differs) */
    void typed_payload(const NDArray& a, std::uint64_t k, std::uint64_t len) {
        const char m = marker_of(a.dtype);
        put('[');
        put('$');
        put(m);
        put('#');
        count(len);

        if (dtype_marker(a.dtype) == m) {
            const std::size_t es = dtype_size(a.dtype);
            payload(a.bytes() + static_cast<std::size_t>(k) * es, static_cast<std::size_t>(len) * es, a.buf.owner, es);
            return;
        }

        for (std::uint64_t i = 0; i < len; ++i) {
            number_bits(element(a, k + i), m);
        }
    }

    /** @brief The array converted to the smallest integer type holding its values (compact); false
     *  when they are not all whole numbers */
    bool compacted(const NDArray& a, NDArray& out) const {
        if (a.complex || a.numel() == 0 || !(dtype_is_integer(a.dtype) || a.dtype == DType::Single || a.dtype == DType::Double || a.dtype == DType::Bool)) {
            return false;
        }

        if (a.dtype == DType::Bool) {
            out = a;
            out.dtype = DType::UInt8;
            return true;
        }

        if (a.dtype == DType::UInt8) {
            // already the smallest type: no scan (it took 10 ns an element, 0.3 s for the 32 MB
            // of compressed bytes in an _ArrayZipData_)
            out = a;
            return true;
        }

        bool lo_neg = false, hi_neg = false;
        std::uint64_t lo_mag = 0, hi_mag = 0;
        bool first = true;
        const std::uint64_t n = a.numel();

        for (std::uint64_t k = 0; k < n; ++k) {
            bool neg;
            std::uint64_t mag;
            const Value e = element(a, k);

            if (!integral(e, neg, mag) || (!dtype_is_integer(a.dtype) && std::fabs(e.as_double()) >= 9.2233720368547758e18)) {
                return false;
            }

            // track the extremes as signed magnitudes
            const bool below = first || (neg && (!lo_neg || mag > lo_mag)) || (!neg && !lo_neg && mag < lo_mag);
            const bool above = first || (!neg && (hi_neg || mag > hi_mag)) || (neg && hi_neg && mag < hi_mag);

            if (below) {
                lo_neg = neg;
                lo_mag = mag;
            }

            if (above) {
                hi_neg = neg;
                hi_mag = mag;
            }

            first = false;
        }

        const char m = smallest(lo_neg, lo_mag, hi_neg, hi_mag);
        DType t;

        if (!m || !dtype_from_marker(m, t)) {
            return false;
        }

        if (t == a.dtype) {
            out = a;
            return true;
        }

        out = NDArray::make(t, a.dims, a.order);
        nd::convert(a.bytes(), a.dtype, out.buf.data, t, static_cast<std::size_t>(n));
        return true;
    }

    void ndarray(const NDArray& a0) {
        NDArray compacted_copy;
        const NDArray& a = o.compact && compacted(a0, compacted_copy) ? compacted_copy : a0;

        if (o.compact && a.numel() == 1 && a.dims.size() == 1) {
            scalar_element(a, 0);           // jsonlab writes a one-element vector as a scalar
            return;
        }

        if (a.complex) {
            throw Error("bjdata: complex arrays have no plain BJData form; encode them as JData first");
        }

        if (a.dtype == DType::Bool) {
            if (a.dims.size() == 1) {
                put('[');

                for (std::uint64_t k = 0; k < a.numel(); ++k) {
                    put(a.bytes()[k] ? 'T' : 'F');
                }

                put(']');
                return;
            }

            nested(a);
            return;
        }

        if (big) {
            if (a.dims.size() == 1) {
                typed_payload(a, 0, a.numel());
            } else {
                nested(a);
            }

            return;
        }

        const bool colmajor = a.order == Order::ColMajor && !a.order_free();
        const NDArray w = colmajor && !o.keep_order ? a.to_order(Order::RowMajor) : a;
        const bool write_cm = colmajor && o.keep_order;
        put('[');
        put('$');
        put(dtype_marker(w.dtype));
        put('#');

        if (w.dims.size() == 1) {
            count(w.dims[0]);
        } else if (write_cm) {
            put('[');
            dims_list(w.dims);
            put(']');
        } else {
            dims_list(w.dims);
        }

        payload(w.bytes(), w.nbytes(), w.buf.owner, dtype_size(w.dtype));
    }


    // ---- structure-of-arrays (ported from mimagen's mima_bjdata.cpp) ----

    struct SoaField {
        std::string name;
        enum Kind { Num, Logical, FixedArray, FixedString, DictString, OffsetString, Sub } kind = Num;
        DType dt = DType::Double;           ///< Num and FixedArray element type
        bool bools = false;                 ///< FixedArray of booleans
        std::uint64_t arrsize = 0, fixedlen = 0;
        std::vector<std::string> dict;
        char idxtype = 'U';
        std::vector<SoaField> sub;

        SoaField() {}
        SoaField(const SoaField&) = default;
        SoaField(SoaField&&) = default;
        SoaField& operator=(const SoaField&) = default;
        SoaField& operator=(SoaField&&) = default;

        /** @brief A nested schema freed on a new stack when this one runs low */
        ~SoaField() {
            if (JDAI_UNLIKELY(!sub.empty() && stack_low())) {
                stack_hop([&]() {
                    std::vector<SoaField>().swap(sub);
                });
            }
        }
    };

    /**
     * An integer column whose values have different integer types (a Python int, or an integer
     * parsed from JSON, takes the smallest type that holds it) gets the smallest type that holds
     * them all, in the order a single value would pick it; false when they do not fit one type
     * (negative values beside ones above INT64_MAX) or a value is not an integer.
     */
    static bool int_column(const std::vector<const Value*>& col, DType& dt) {
        bool mixed = false, neg = false;
        std::int64_t lo = 0;
        std::uint64_t hi = 0;

        for (std::size_t r = 0; r < col.size(); ++r) {
            const Value& x = *col[r];

            if (x.is_null()) {
                continue;
            }

            if (!x.is_number() || !dtype_is_integer(x.dtype())) {
                return x.is_ndarray();      // a one-element array: left to the checks below
            }

            mixed = mixed || x.dtype() != dt;

            if (dtype_is_signed(x.dtype()) && x.as_int64() < 0) {
                neg = true;
                lo = std::min(lo, x.as_int64());
            } else {
                hi = std::max(hi, dtype_is_signed(x.dtype()) ? static_cast<std::uint64_t>(x.as_int64()) : x.as_uint64());
            }
        }

        if (!mixed) {
            return true;
        }

        const std::uint64_t i64max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

        if (neg) {
            if (hi > i64max) {
                return false;
            }

            const std::int64_t h = static_cast<std::int64_t>(hi);
            dt = lo >= -128 && h <= 127 ? DType::Int8 : lo >= -32768 && h <= 32767 ? DType::Int16
                 : lo >= std::numeric_limits<std::int32_t>::min() && h <= std::numeric_limits<std::int32_t>::max() ? DType::Int32 : DType::Int64;
        } else {
            dt = hi < 256 ? DType::UInt8 : hi < 32768 ? DType::Int16 : hi < 65536 ? DType::UInt16
                 : hi <= 2147483647ULL ? DType::Int32 : hi <= 4294967295ULL ? DType::UInt32 : hi <= i64max ? DType::Int64 : DType::UInt64;
        }

        return true;
    }

    static char min_uint(std::uint64_t maxval) {
        return maxval <= 255 ? 'U' : maxval <= 65535 ? 'u' : maxval <= 4294967295ULL ? 'm' : 'M';
    }

    static std::size_t field_bytes(const SoaField& f) {
        return stack_guard([&]() {
            return field_bytes_here(f);
        });
    }

    static std::size_t field_bytes_here(const SoaField& f) {
        switch (f.kind) {
            case SoaField::Logical:
                return 1;

            case SoaField::Num:
                return dtype_size(f.dt);

            case SoaField::FixedArray:
                return static_cast<std::size_t>(f.arrsize) * (f.bools ? 1 : dtype_size(f.dt));

            case SoaField::FixedString:
                return static_cast<std::size_t>(f.fixedlen);

            case SoaField::DictString:
            case SoaField::OffsetString:
                return static_cast<std::size_t>(marker_bytes(f.idxtype));

            case SoaField::Sub: {
                std::size_t n = 0;

                for (std::size_t k = 0; k < f.sub.size(); ++k) {
                    n += field_bytes(f.sub[k]);
                }

                return n;
            }
        }

        return 0;
    }

    /** @brief The members' keys when v is an object of at least one member */
    static bool keys_of(const Value& v, std::vector<std::string>& keys) {
        if (!v.is_object() || v.members().empty()) {
            return false;
        }

        keys.clear();

        for (std::size_t k = 0; k < v.members().size(); ++k) {
            keys.push_back(v.members()[k].first);
        }

        return true;
    }

    static bool same_keys(const Value& v, const std::vector<std::string>& keys) {
        if (!v.is_object() || v.members().size() != keys.size()) {
            return false;
        }

        for (std::size_t k = 0; k < keys.size(); ++k) {
            if (v.members()[k].first != keys[k]) {
                return false;
            }
        }

        return true;
    }

    /** @brief Field kinds for columns of values (one column per key); false if they do not qualify */
    bool soa_fields(const std::vector<std::vector<const Value*>>& cols, const std::vector<std::string>& names, std::vector<SoaField>& out) const {
        return stack_guard([&]() {
            return soa_fields_here(cols, names, out);
        });
    }

    bool soa_fields_here(const std::vector<std::vector<const Value*>>& cols, const std::vector<std::string>& names, std::vector<SoaField>& out) const {
        out.clear();

        for (std::size_t f = 0; f < names.size(); ++f) {
            const std::vector<const Value*>& col = cols[f];
            SoaField fd;
            fd.name = names[f];
            const Value* first = nullptr;

            for (std::size_t r = 0; r < col.size() && !first; ++r) {
                if (!col[r]->is_null()) {
                    first = col[r];
                }
            }

            if (!first || first->is_string()) {
                // text: a text field has no form for null (it would read back as ""), so a column
                // holding one keeps the records as objects
                std::vector<std::string> uniq;      // the distinct values, in order (the dictionary)
                std::unordered_set<std::string> seen;
                // past this many distinct values a dictionary is ruled out (the ratio, or the
                // 16-bit index), so counting can stop
                const double ratio_max = o.soa_threshold * static_cast<double>(col.size());
                const std::size_t dict_max = ratio_max >= 65535.0 ? 65535 : ratio_max > 0 ? static_cast<std::size_t>(ratio_max) : 0;
                std::uint64_t maxlen = 0, total = 0;

                for (std::size_t r = 0; r < col.size(); ++r) {
                    if (!col[r]->is_string()) {
                        return false;
                    }

                    const std::string s = col[r]->is_null() ? std::string() : col[r]->str();
                    maxlen = std::max<std::uint64_t>(maxlen, s.size());
                    total += s.size();

                    if (uniq.size() <= dict_max && seen.insert(s).second) {
                        uniq.push_back(s);
                    }
                }

                const bool force_offset = o.soa_threshold == 0;

                if (!force_offset && static_cast<double>(uniq.size()) / static_cast<double>(col.size()) <= o.soa_threshold && uniq.size() <= 65535) {
                    fd.kind = SoaField::DictString;
                    fd.dict = uniq;
                    fd.idxtype = min_uint(uniq.size());
                } else if (!force_offset && maxlen <= 255) {
                    fd.kind = SoaField::FixedString;
                    fd.fixedlen = std::max<std::uint64_t>(maxlen, 1);
                } else {
                    fd.kind = SoaField::OffsetString;
                    // offsets reach total; the record slots hold indices up to count - 1
                    fd.idxtype = min_uint(std::max<std::uint64_t>(total, col.size()));
                }

                out.push_back(fd);
                continue;
            }

            if (first->is_object()) {
                std::vector<std::string> subnames;

                if (!keys_of(*first, subnames)) {
                    return false;
                }

                std::vector<std::vector<const Value*>> subcols(subnames.size());

                for (std::size_t r = 0; r < col.size(); ++r) {
                    if (!same_keys(*col[r], subnames)) {
                        return false;
                    }

                    for (std::size_t s = 0; s < subnames.size(); ++s) {
                        subcols[s].push_back(&col[r]->members()[s].second);
                    }
                }

                fd.kind = SoaField::Sub;

                if (!soa_fields(subcols, subnames, fd.sub)) {
                    return false;
                }

                out.push_back(fd);
                continue;
            }

            if (first->is_bool()) {
                for (std::size_t r = 0; r < col.size(); ++r) {
                    if (!col[r]->is_null() && !col[r]->is_bool()) {
                        return false;
                    }
                }

                fd.kind = SoaField::Logical;
                out.push_back(fd);
                continue;
            }

            // numbers, or fixed-length vectors of them
            const bool vec = first->is_ndarray() && first->nd().numel() > 1;
            DType dt = first->is_number() ? first->dtype() : first->is_ndarray() ? first->nd().dtype : DType::Double;

            if (!(first->is_number() || first->is_ndarray()) || dt == DType::Char) {
                return false;
            }

            if (first->is_number() && dtype_is_integer(dt) && !int_column(col, dt)) {
                return false;
            }

            if (first->is_ndarray() && (first->nd().complex || !first->nd().order_free() || first->nd().numel() == 0)) {
                return false;
            }

            for (std::size_t r = 0; r < col.size(); ++r) {
                const Value& x = *col[r];

                if (x.is_null()) {
                    continue;
                }

                if (vec) {
                    if (!x.is_ndarray() || x.nd().dtype != dt || x.nd().complex || x.nd().numel() != first->nd().numel() || !x.nd().order_free()) {
                        return false;
                    }
                } else if (x.is_number() ? x.dtype() != dt && !(dtype_is_integer(dt) && dtype_is_integer(x.dtype()))   // (int_column: they fit dt)
                           : !(x.is_ndarray() && x.nd().numel() == 1 && x.nd().dtype == dt && !x.nd().complex)) {
                    return false;
                }
            }

            fd.dt = dt;

            if (vec) {
                fd.kind = SoaField::FixedArray;
                fd.arrsize = first->nd().numel();
                fd.bools = dt == DType::Bool;
            } else {
                if (dt == DType::Bool) {
                    fd.kind = SoaField::Logical;
                } else {
                    fd.kind = SoaField::Num;
                }
            }

            out.push_back(fd);
        }

        return true;
    }

    void schema(const std::vector<SoaField>& fs, std::string& s) {
        stack_guard([&]() {
            schema_here(fs, s);
        });
    }

    void schema_here(const std::vector<SoaField>& fs, std::string& s) {
        s.push_back('{');

        for (std::size_t k = 0; k < fs.size(); ++k) {
            const SoaField& f = fs[k];
            BjWriter w(o, s, nullptr);
            w.key(f.name);

            switch (f.kind) {
                case SoaField::Num:
                    s.push_back(dtype_marker(f.dt));
                    break;

                case SoaField::Logical:
                    s.push_back('T');
                    break;

                case SoaField::FixedArray:
                    s.push_back('[');
                    s.append(static_cast<std::size_t>(f.arrsize), f.bools ? 'T' : dtype_marker(f.dt));
                    s.push_back(']');
                    break;

                case SoaField::FixedString:
                    s.push_back('S');
                    w.count(f.fixedlen);
                    break;

                case SoaField::DictString:
                    s.append("[$S#");
                    w.count(f.dict.size());

                    for (std::size_t d = 0; d < f.dict.size(); ++d) {
                        w.key(f.dict[d]);
                    }

                    break;

                case SoaField::OffsetString:
                    s.append("[$");
                    s.push_back(f.idxtype);
                    s.push_back(']');
                    break;

                case SoaField::Sub:
                    schema(f.sub, s);
                    break;
            }
        }

        s.push_back('}');
    }

    static void le(std::string& b, std::uint64_t bits, std::size_t nb) {
        for (std::size_t k = 0; k < nb; ++k) {
            b.push_back(static_cast<char>((bits >> (8 * k)) & 0xFF));
        }
    }

    /** @brief One number's bytes as element type dt (little-endian) */
    static void num_bytes(std::string& b, const Value* x, DType dt) {
        if (!x || x->is_null()) {
            b.append(dtype_size(dt), '\0');
            return;
        }

        if (x->is_ndarray()) {
            b.append(reinterpret_cast<const char*>(x->nd().bytes()), dtype_size(dt));
            return;
        }

        switch (dt) {
            case DType::Half:
                le(b, float_to_half(static_cast<float>(x->as_double())), 2);
                return;

            case DType::Single: {
                const float f = static_cast<float>(x->as_double());
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                le(b, u, 4);
                return;
            }

            case DType::Double: {
                const double d = x->as_double();
                std::uint64_t u;
                std::memcpy(&u, &d, 8);
                le(b, u, 8);
                return;
            }

            default:
                // (an integer column may hold integers of other types: int_column; a negative one is
                // written in two's complement)
                le(b, dtype_is_signed(x->dtype()) ? static_cast<std::uint64_t>(x->as_int64()) : x->as_uint64(), dtype_size(dt));
        }
    }

    /** @brief Per-field column bytes; offset tables go to deferred in field order */
    void columns(const std::vector<SoaField>& fs, const std::vector<std::vector<const Value*>>& cs, bool row, std::vector<std::string>& parts, std::vector<std::string>& deferred) const {
        stack_guard([&]() {
            columns_here(fs, cs, row, parts, deferred);
        });
    }

    void columns_here(const std::vector<SoaField>& fs, const std::vector<std::vector<const Value*>>& cs, bool row,
                      std::vector<std::string>& parts, std::vector<std::string>& deferred) const {
        for (std::size_t f = 0; f < fs.size(); ++f) {
            const SoaField& fd = fs[f];
            const std::vector<const Value*>& col = cs[f];
            std::string b;

            switch (fd.kind) {
                case SoaField::Logical:
                    for (std::size_t r = 0; r < col.size(); ++r) {
                        const Value& x = *col[r];
                        const bool t = x.is_bool() ? x.as_bool() : x.is_number() ? x.as_double() != 0 : x.is_ndarray() ? x.nd().bytes()[0] != 0 : false;
                        b.push_back(t ? 'T' : 'F');
                    }

                    break;

                case SoaField::Num:
                    for (std::size_t r = 0; r < col.size(); ++r) {
                        num_bytes(b, col[r], fd.dt);
                    }

                    break;

                case SoaField::FixedArray:
                    for (std::size_t r = 0; r < col.size(); ++r) {
                        const Value& x = *col[r];

                        if (x.is_null()) {
                            b.append(field_bytes(fd), fd.bools ? 'F' : '\0');
                        } else if (fd.bools) {
                            for (std::uint64_t k = 0; k < fd.arrsize; ++k) {
                                b.push_back(x.nd().bytes()[k] ? 'T' : 'F');
                            }
                        } else {
                            b.append(reinterpret_cast<const char*>(x.nd().bytes()), field_bytes(fd));
                        }
                    }

                    if (!row && fd.arrsize > 1) {
                        // columnar: each element is a column of its own (element k of every record)
                        const std::size_t es = fd.bools ? 1 : dtype_size(fd.dt);
                        const std::size_t n = col.size(), k = static_cast<std::size_t>(fd.arrsize);
                        std::string t(b.size(), '\0');

                        for (std::size_t r = 0; r < n; ++r) {
                            for (std::size_t j = 0; j < k; ++j) {
                                std::memcpy(&t[(j * n + r) * es], &b[(r * k + j) * es], es);
                            }
                        }

                        b.swap(t);
                    }

                    break;

                case SoaField::FixedString:
                    for (std::size_t r = 0; r < col.size(); ++r) {
                        std::string t = col[r]->is_null() ? std::string() : col[r]->str();
                        t.resize(static_cast<std::size_t>(fd.fixedlen), '\0');
                        b += t;
                    }

                    break;

                case SoaField::DictString: {
                    std::unordered_map<std::string, std::uint64_t> code;

                    for (std::size_t d = 0; d < fd.dict.size(); ++d) {
                        code.insert(std::make_pair(fd.dict[d], d));
                    }

                    for (std::size_t r = 0; r < col.size(); ++r) {
                        le(b, code.find(col[r]->str())->second, static_cast<std::size_t>(marker_bytes(fd.idxtype)));   // (no nulls: soa_fields)
                    }

                    break;
                }

                case SoaField::OffsetString: {
                    const std::size_t w = static_cast<std::size_t>(marker_bytes(fd.idxtype));
                    std::string offsets, buf;
                    le(offsets, 0, w);

                    for (std::size_t r = 0; r < col.size(); ++r) {
                        le(b, r, w);

                        if (!col[r]->is_null()) {
                            buf += col[r]->str();
                        }

                        le(offsets, buf.size(), w);
                    }

                    deferred.push_back(offsets + buf);
                    break;
                }

                case SoaField::Sub: {
                    std::vector<std::vector<const Value*>> subcols(fd.sub.size());

                    for (std::size_t r = 0; r < col.size(); ++r) {
                        for (std::size_t s = 0; s < fd.sub.size(); ++s) {
                            subcols[s].push_back(&col[r]->members()[s].second);
                        }
                    }

                    std::vector<std::string> subparts;
                    columns(fd.sub, subcols, row, subparts, deferred);

                    if (row) {
                        // the members interleaved per record
                        const std::size_t recb = field_bytes(fd);
                        b.assign(recb * col.size(), '\0');
                        std::size_t off = 0;

                        for (std::size_t s = 0; s < fd.sub.size(); ++s) {
                            const std::size_t fb = field_bytes(fd.sub[s]);

                            for (std::size_t r = 0; r < col.size() && fb; ++r) {
                                std::memcpy(&b[r * recb + off], subparts[s].data() + r * fb, fb);
                            }

                            off += fb;
                        }
                    } else {
                        // one column per member
                        for (std::size_t s = 0; s < subparts.size(); ++s) {
                            b += subparts[s];
                        }
                    }

                    break;
                }
            }

            parts.push_back(b);
        }
    }

    /** @brief Records of a list: flat objects (dims {n}) or a rectangular nesting of lists of
     *  objects with every extent above 1 (row-major); false when it is neither */
    static bool records_of(const Value& v, std::vector<const Value*>& recs, std::vector<std::uint64_t>& dims) {
        recs.clear();
        dims.clear();
        const Value* cur = &v;

        // the extents along the first item of each level
        while (cur->is_array()) {
            if (cur->size() < 2) {
                return false;
            }

            dims.push_back(cur->size());
            cur = &cur->array_items()[0];
        }

        if (!cur->is_object()) {
            return false;
        }

        return collect(v, dims, 0, recs);
    }

    static bool collect(const Value& v, const std::vector<std::uint64_t>& dims, std::size_t level, std::vector<const Value*>& recs) {
        return stack_guard([&]() {
            return collect_here(v, dims, level, recs);
        });
    }

    static bool collect_here(const Value& v, const std::vector<std::uint64_t>& dims, std::size_t level, std::vector<const Value*>& recs) {
        if (level == dims.size()) {
            if (!v.is_object()) {
                return false;
            }

            recs.push_back(&v);
            return true;
        }

        if (!v.is_array() || v.size() != dims[level]) {
            return false;
        }

        for (std::size_t k = 0; k < v.size(); ++k) {
            if (!collect(v.array_items()[k], dims, level + 1, recs)) {
                return false;
            }
        }

        return true;
    }

    bool soa(const Value& v) {
        std::vector<const Value*> recs;
        std::vector<std::uint64_t> dims;

        if (!records_of(v, recs, dims)) {
            return false;
        }

        std::vector<std::string> names;

        if (!keys_of(*recs[0], names)) {
            return false;
        }

        std::vector<std::vector<const Value*>> cols(names.size());

        for (std::size_t r = 0; r < recs.size(); ++r) {
            if (!same_keys(*recs[r], names)) {
                return false;
            }

            for (std::size_t f = 0; f < names.size(); ++f) {
                cols[f].push_back(&recs[r]->members()[f].second);
            }
        }

        std::vector<SoaField> fields;

        if (!soa_fields(cols, names, fields)) {
            return false;
        }

        std::size_t rec = 0;

        for (std::size_t f = 0; f < fields.size(); ++f) {
            rec += field_bytes(fields[f]);
        }

        if (rec == 0) {
            return false;                   // records of no bytes are not allowed (spec, SoA schema rule 8)
        }

        const bool row = o.soa == WriteOptions::SoARow;
        std::vector<std::string> parts, deferred;
        columns(fields, cols, row, parts, deferred);
        put(row ? '[' : '{');
        put('$');
        schema(fields, cur);
        put('#');

        if (dims.size() > 1) {
            put('[');

            for (std::size_t k = 0; k < dims.size(); ++k) {
                count(dims[k]);
            }

            put(']');
        } else {
            count(recs.size());
        }

        if (row) {
            std::size_t recb = 0;

            for (std::size_t f = 0; f < fields.size(); ++f) {
                recb += field_bytes(fields[f]);
            }

            const std::size_t at = cur.size();
            cur.resize(at + recb * recs.size());
            std::size_t off = 0;

            for (std::size_t f = 0; f < fields.size(); ++f) {
                const std::size_t fb = field_bytes(fields[f]);

                for (std::size_t r = 0; r < recs.size() && fb; ++r) {
                    std::memcpy(&cur[at + r * recb + off], parts[f].data() + r * fb, fb);
                }

                off += fb;
            }
        } else {
            for (std::size_t f = 0; f < parts.size(); ++f) {
                cur += parts[f];
            }
        }

        for (std::size_t k = 0; k < deferred.size(); ++k) {
            cur += deferred[k];
        }

        return true;
    }

    // ---- containers ----

    /** @brief The element type shared by all items when they are numbers of one type, else 0 */
    static bool uniform(const std::vector<Value>& items, DType& t) {
        if (items.empty() || !items[0].is_number()) {
            return false;
        }

        t = items[0].dtype();

        for (std::size_t k = 1; k < items.size(); ++k) {
            if (!items[k].is_number() || items[k].dtype() != t) {
                return false;
            }
        }

        return true;
    }

    // ---- chunked arrays with a chunk index (JData chunk extension 4.1, 4.2) ----
    std::size_t index_at = 0;               ///< where the pending _ArrayChunkIndex_ entries are written
    int index_width = 8;                    ///< bytes of each of them: 4 when every offset fits

    /** @brief Whether an annotation is a chunked array with an index to fill in: _ArrayChunkIndex_
     *  (uint32 or uint64, one more entry than chunks) before an _ArrayZipData_ list */
    bool indexed_chunks(const Members& m) const {
        if (big) {
            return false;
        }

        const Value* ix = nullptr;

        for (std::size_t k = 0; k < m.size(); ++k) {
            if (m[k].first == "_ArrayChunkIndex_") {
                ix = &m[k].second;
            } else if (m[k].first == "_ArrayZipData_") {
                return ix && ix->is_ndarray() && (ix->nd().dtype == DType::UInt32 || ix->nd().dtype == DType::UInt64) &&
                       ix->nd().dims.size() == 1 && m[k].second.is_array() && ix->nd().numel() == m[k].second.size() + 1;
            }
        }

        return false;
    }

    /** @brief The no-op bytes after a chunk of len bytes */
    std::size_t slack_of(std::size_t len) const {
        return o.chunk_slack ? std::max<std::size_t>(64, len / o.chunk_slack) : 0;
    }

    /** @brief Whether the offsets of chunk_list()'s chunks all fit 32 bits: from the most bytes each
     *  can take; false when a chunk is of a kind whose size is not known before it is written */
    bool short_offsets(const std::vector<Value>& items) const {
        const std::uint64_t most = 0xFFFFFFFFu;
        std::uint64_t n = 2;

        for (std::size_t k = 0; k < items.size(); ++k) {
            const Value& it = items[k];
            std::uint64_t len = 0, head = 16;       // a number, null, or [$U#L and its count

            if (it.is_ndarray()) {
                len = it.nd().nbytes();
                head += 16 * (it.nd().dims.size() + 1);
            } else if (!it.is_null() && !it.is_bool() && !it.is_number()) {
                return false;
            }

            if (len > most) {
                return false;
            }

            n += len + head + slack_of(static_cast<std::size_t>(len));

            if (n > most) {
                return false;
            }
        }

        return true;
    }

    /** @brief The index's place: a typed array (uint32 when every offset fits, else uint64) of the
     *  offsets of the chunks in list, filled in by chunk_list() */
    void chunk_index(const Value& v, const Value& list) {
        const std::uint64_t n = v.nd().numel();
        index_width = short_offsets(list.array_items()) ? 4 : 8;
        put('[');
        put('$');
        put(index_width == 4 ? 'm' : 'M');
        put('#');
        count(n);
        index_at = pos();

        for (std::uint64_t k = 0; k < n; ++k) {
            word(0, index_width);
        }
    }

    /** @brief The chunks: byte streams with fixed-width counts ([$U#L) so a chunk can change size in
     *  place, each followed by o.chunk_slack no-op slack (1/chunk_slack of its size, at least 64
     *  bytes; none when 0); then their offsets into the index */
    void chunk_list(const Value& v) {
        const std::vector<Value>& items = v.array_items();
        std::vector<std::uint64_t> off(items.size() + 1);
        put('[');
        const std::size_t start = pos() - 1;

        for (std::size_t k = 0; k < items.size(); ++k) {
            off[k] = pos() - start;
            const Value& it = items[k];
            std::size_t len = 0;

            if (it.is_ndarray() && it.nd().dtype == DType::UInt8 && it.nd().dims.size() == 1 && !it.nd().complex) {
                const NDArray& b = it.nd();
                len = static_cast<std::size_t>(b.nbytes());
                put('[');
                put('$');
                put('U');
                put('#');
                put('L');
                word(len, 8);
                payload(b.bytes(), len, b.buf.owner, 1);
            } else {
                any(it);
            }

            cur.append(slack_of(len), 'N');
        }

        off[items.size()] = pos() - start;
        put(']');

        if (index_width == 4 && off.back() > 0xFFFFFFFFu) {
            throw Error("bjdata: a chunk offset does not fit the chunk index");
        }

        std::string w;

        for (std::size_t k = 0; k < off.size(); ++k) {
            for (int b = 0; b < index_width; ++b) {
                w.push_back(static_cast<char>((off[k] >> (8 * b)) & 0xFF));
            }
        }

        patch(index_at, w);
    }

    /** @brief Overwrite bytes already written at output position at */
    void patch(std::size_t at, const std::string& w) {
        if (at >= flushed) {
            std::memcpy(&cur[at - flushed], w.data(), w.size());
            return;
        }

        std::size_t held = 0;

        for (std::size_t k = 0; k < chunks->size(); ++k) {
            held += (*chunks)[k].ext ? (*chunks)[k].n : (*chunks)[k].own.size();
        }

        std::size_t base = flushed - held;

        for (std::size_t k = 0; k < chunks->size(); ++k) {
            Chunk& c = (*chunks)[k];
            const std::size_t n = c.ext ? c.n : c.own.size();

            if (at >= base && at < base + n) {
                if (c.ext || at + w.size() > base + n) {
                    throw Error("bjdata: the chunk index was split while writing");
                }

                std::memcpy(&c.own[at - base], w.data(), w.size());
                return;
            }

            base += n;
        }

        throw Error("bjdata: the chunk index was not found while writing");
    }

    /** @brief The value of member k of m */
    void member_value(const Members& m, std::size_t k, bool indexed) {
        const std::string& name = m[k].first;
        const Value& v = m[k].second;

        if (indexed && name == "_ArrayChunkIndex_") {
            std::size_t z = k + 1;

            while (m[z].first != "_ArrayZipData_") {        // indexed_chunks() found it
                ++z;
            }

            chunk_index(v, m[z].second);
        } else if (indexed && name == "_ArrayZipData_") {
            chunk_list(v);
        } else if (name == "_ArrayZipData_" && v.is_array()) {
            array(v, true);                 // constant chunks are numbers, but the list is one of chunks
        } else {
            any(v);
        }
    }

    /** @brief A list; plain: its items one by one, never as records or a typed array */
    void array(const Value& v, bool plain = false) {
        const std::vector<Value>& items = v.array_items();
        DType t;

        if (!plain && o.soa != WriteOptions::SoAOff && !big && items.size() > 1 && (!o.soa_records_only || v.records()) && soa(v)) {
            return;
        }

        if (!plain && o.typed_list_min && items.size() >= o.typed_list_min && uniform(items, t) &&
                !(big && t == DType::UInt64)) {
            const char m = marker_of(t);
            put('[');
            put('$');
            put(m);
            put('#');
            count(items.size());

            for (std::size_t k = 0; k < items.size(); ++k) {
                number_bits(items[k], m);
            }

            return;
        }

        put('[');
        ++level;

        for (std::size_t k = 0; k < items.size(); ++k) {
            pad(payload_header(items[k]));

            if (o.locate && level == 1 && (items[k].is_array() || items[k].is_object() || items[k].is_ndarray())) {
                // the containers in a root list: each one located (records, rows; not single numbers)
                member = mmap_item("$", k);
                const std::size_t a = pos();
                any(items[k]);
                locate(member, a, pos());
            } else {
                any(items[k]);
            }
        }

        --level;
        put(']');
    }

    void object(const Value& v) {
        const Members& m = v.members();

        if (o.typed_objects && !m.empty()) {
            std::vector<Value> vals;

            for (std::size_t k = 0; k < m.size(); ++k) {
                vals.push_back(m[k].second);
            }

            DType t;

            if (uniform(vals, t) && !(big && t == DType::UInt64)) {
                const char mk = marker_of(t);
                put('{');
                put('$');
                put(mk);
                put('#');
                count(m.size());

                for (std::size_t k = 0; k < m.size(); ++k) {
                    key(m[k].first);
                    number_bits(m[k].second, mk);
                }

                return;
            }
        }

        put('{');
        ++level;
        const bool indexed = indexed_chunks(m);

        for (std::size_t k = 0; k < m.size(); ++k) {
            if (o.align > 1 && aligned_member(m[k].first)) {
                const std::size_t h = payload_header(m[k].second);

                if (h) {
                    pad(count_bytes(m[k].first.size()) + m[k].first.size() + h);
                }
            }

            key(m[k].first);

            if (o.locate && (level == 1 || (level == 2 && mmapi::payload_key(m[k].first)))) {
                const std::string path = level == 1 ? mmap_member("$", m[k].first) : mmap_member(member, m[k].first);
                const std::size_t a = pos();

                if (level == 1) {
                    member = path;
                }

                member_value(m, k, indexed);

                if (level == 1 || pos() - a >= mmapi::kPayloadLocatorMin) {
                    locate(path, a, pos());
                }
            } else {
                member_value(m, k, indexed);
            }
        }

        --level;

        for (std::size_t k = 0; k < o.member_room && level == 0; ++k) {
            put('N');
        }

        put('}');
    }

    void any(const Value& v) {
        stack_guard([&]() {
            any_here(v);
        });
    }

    void any_here(const Value& v) {
        switch (v.kind()) {
            case Value::Null:
                put('Z');
                return;

            case Value::Bool:
                put(v.as_bool() ? 'T' : 'F');
                return;

            case Value::Number:
                number(v);
                return;

            case Value::String:
                string(v.str());
                return;

            case Value::BigNum:
                put('H');
                key(v.str());
                return;

            case Value::Array:
                array(v);
                return;

            case Value::Object:
                object(v);
                return;

            case Value::ND:
                ndarray(v.nd());
                return;

            case Value::Ext: {
                if (big) {
                    throw Error("ubjson: extension values have no UBJSON form");
                }

                const Extension& e = v.ext();
                put('E');
                count(e.type);
                count(e.bytes.size());
                put(e.bytes.data(), e.bytes.size());
                return;
            }
        }
    }
};

} // namespace

bool bjdata_soa_eligible(const Value& list, const WriteOptions& o) {
    if (!list.is_array() || list.size() < 2 || o.ubjson || o.soa == WriteOptions::SoAOff) {
        return false;
    }

    std::string scratch;
    BjWriter w(o, scratch, nullptr);
    return w.soa(list);
}

void dump_bjdata(const Value& v, std::string& out, const WriteOptions& o) {
    BjWriter w(o, out, nullptr);
    w.origin = out.size();
    w.pad(w.payload_header(v));
    const std::size_t a = w.pos();
    w.any(v);

    if (o.locate) {
        w.locate("$", a, w.pos());
    }
}

std::string dump_bjdata(const Value& v, const WriteOptions& o) {
    std::string out;
    dump_bjdata(v, out, o);
    return out;
}

std::size_t bjdata_pieces(const Value& v, const WriteOptions& o, std::vector<Piece>& pieces, std::shared_ptr<void>& hold) {
    struct Held {
        std::string cur;
        std::vector<Chunk> chunks;
        Value v;
    };
    std::shared_ptr<Held> h = std::make_shared<Held>();
    h->v = v;                               // its arrays stay alive with the pieces
    BjWriter w(o, h->cur, &h->chunks);
    w.pad(w.payload_header(h->v));
    w.any(h->v);
    pieces.clear();

    for (std::size_t k = 0; k < h->chunks.size(); ++k) {
        const Chunk& c = h->chunks[k];
        pieces.push_back(c.ext ? Piece(c.ext, c.n) : Piece(reinterpret_cast<const std::uint8_t*>(c.own.data()), c.own.size()));
    }

    pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(h->cur.data()), h->cur.size()));
    hold = h;
    return w.pos();
}

// ----------------------------------------------------------------------
// BjdataStream
// ----------------------------------------------------------------------

struct BjdataStream::Impl {
    SaveOptions so;
    WriteOptions w;
    bool table;
    MmapTable loc;
    std::string cur;
    std::vector<Chunk> chunks;
    std::size_t flushed = 0;
    std::vector<Value> held;                // values whose array memory chunks refer to

    Impl(const SaveOptions& o, bool t) : so(o), w(o.binary), table(t) {
        w.locate = t ? &loc : nullptr;
    }

    void pieces(std::vector<Piece>& ps) const {
        for (std::size_t k = 0; k < chunks.size(); ++k) {
            const Chunk& c = chunks[k];
            ps.push_back(c.ext ? Piece(c.ext, c.n) : Piece(reinterpret_cast<const std::uint8_t*>(c.own.data()), c.own.size()));
        }

        ps.push_back(Piece(reinterpret_cast<const std::uint8_t*>(cur.data()), cur.size()));
    }
};

BjdataStream::BjdataStream(const SaveOptions& o, bool table) : d_(new Impl(o, table)) {}

BjdataStream::~BjdataStream() {}

std::string& BjdataStream::out() {
    return d_->cur;
}

void BjdataStream::append(const char* p, std::size_t n) {
    std::string& cur = d_->cur;

    if (!cur.empty() && cur.size() + n > kPieceBytes) {
        Chunk c;
        c.own.swap(cur);
        d_->flushed += c.own.size();
        d_->chunks.push_back(std::move(c));
        cur.reserve(std::max(n, kPieceBytes));
    }

    cur.append(p, n);
}

std::size_t BjdataStream::pos() const {
    return d_->flushed + d_->cur.size();
}

void BjdataStream::value(const Value& v, const std::string& member) {
    encoded_value(d_->so.encode ? jdata_encode(v, d_->so.jdata) : v, member);
}

Value BjdataStream::encode_all(const std::vector<Value>& vs) const {
    std::vector<Value> items(vs);
    const Value all = Value::array(std::move(items));
    return d_->so.encode ? jdata_encode(all, d_->so.jdata) : all;
}

void BjdataStream::encoded_value(const Value& v, const std::string& member) {
    d_->held.push_back(v);
    BjWriter w(d_->w, d_->cur, &d_->chunks);
    w.flushed = d_->flushed;

    if (d_->table && member == "$") {
        w.level = 0;                        // the document itself: its locators as save() records them
    } else if (d_->table && !member.empty()) {
        w.level = 1;                        // inside the document: its payload locators recorded
        w.member = member;
    } else {
        w.level = 3;                        // deeper: no locators
    }

    if (pos() == 0) {
        w.pad(w.payload_header(d_->held.back()));   // the root
    }

    w.any(d_->held.back());
    d_->flushed = w.flushed;
}

void BjdataStream::locate(const std::string& path, std::size_t a, std::size_t b) {
    if (d_->table) {
        MmapEntry e;
        e.path = path;
        e.start = a + 1;
        e.length = b - a;
        e.fields = 4;
        d_->loc.entries.push_back(e);
    }
}

void BjdataStream::save(const std::string& path) {
    const std::uint64_t docsize = pos();

    if (d_->table) {
        locate("$", 0, docsize);
    }

    const std::string head = d_->table ? mmapi::table_for_document(d_->loc, docsize, d_->w.align) : std::string();
    std::vector<Piece> ps;

    if (!head.empty()) {
        ps.push_back(Piece(reinterpret_cast<const std::uint8_t*>(head.data()), head.size()));
    }

    d_->pieces(ps);
    write_pieces(path, ps);

    if (d_->table) {
        d_->loc.entries.pop_back();
    }
}

std::string BjdataStream::bytes() {
    std::string out;
    bytes([&](std::size_t n) {
        out.resize(n);
        return &out[0];
    });
    return out;
}

void BjdataStream::bytes(const std::function<char* (std::size_t)>& alloc) {
    const std::uint64_t docsize = pos();

    if (d_->table) {
        locate("$", 0, docsize);
    }

    const std::string head = d_->table ? mmapi::table_for_document(d_->loc, docsize, d_->w.align) : std::string();
    std::vector<Piece> ps;
    ps.push_back(Piece(reinterpret_cast<const std::uint8_t*>(head.data()), head.size()));
    d_->pieces(ps);
    char* to = alloc(head.size() + static_cast<std::size_t>(docsize));

    for (std::size_t k = 0; k < ps.size(); ++k) {
        if (ps[k].size) {
            std::memcpy(to, ps[k].data, ps[k].size);
            to += ps[k].size;
        }
    }

    if (d_->table) {
        d_->loc.entries.pop_back();
    }
}

void save_bjdata(const std::string& path, const Value& v, const WriteOptions& o) {
    save_bjdata_prefixed(path, v, o, std::function<std::string(std::uint64_t)>());
}

void save_bjdata_prefixed(const std::string& path, const Value& v, const WriteOptions& o,
                          const std::function<std::string(std::uint64_t)>& prefix) {
    std::string cur;
    std::vector<Chunk> chunks;
    BjWriter w(o, cur, &chunks);
    w.pad(w.payload_header(v));
    const std::size_t a = w.pos();
    w.any(v);

    if (o.locate) {
        w.locate("$", a, w.pos());
    }

    // bytes before the document (a JSON-Mmap table), made once its size is known
    const std::string head = prefix ? prefix(w.pos()) : std::string();
    std::vector<Piece> pieces;

    if (!head.empty()) {
        pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(head.data()), head.size()));
    }

    for (std::size_t k = 0; k < chunks.size(); ++k) {
        if (chunks[k].ext) {
            pieces.push_back(Piece(chunks[k].ext, chunks[k].n));
        } else {
            pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(chunks[k].own.data()), chunks[k].own.size()));
        }
    }

    pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(cur.data()), cur.size()));
    write_pieces(path, pieces);
}

} // namespace jdai

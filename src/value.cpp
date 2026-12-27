// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file value.cpp  @brief jdai::Value, NDArray and the element-type tables */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "bits.hpp"
#include "jdai/codec.hpp"
#include "jdai/value.hpp"
#include "ndops.hpp"
#include "threads.hpp"

#if defined(__linux__)
    #include <sys/mman.h>
#endif

namespace jdai {

// ----------------------------------------------------------------------
// Element types
// ----------------------------------------------------------------------

namespace {

struct TypeInfo {
    DType t;
    std::size_t size;
    const char* name;
    char marker;
};

const TypeInfo kTypes[] = {
    {DType::Int8, 1, "int8", 'i'},     {DType::UInt8, 1, "uint8", 'U'},   {DType::Int16, 2, "int16", 'I'},
    {DType::UInt16, 2, "uint16", 'u'}, {DType::Int32, 4, "int32", 'l'},   {DType::UInt32, 4, "uint32", 'm'},
    {DType::Int64, 8, "int64", 'L'},   {DType::UInt64, 8, "uint64", 'M'}, {DType::Half, 2, "half", 'h'},
    {DType::Single, 4, "single", 'd'}, {DType::Double, 8, "double", 'D'}, {DType::Bool, 1, "logical", 'T'},
    {DType::Char, 1, "char", 'C'},     {DType::Byte, 1, "uint8", 'B'},
};

const TypeInfo& info(DType t) {
    return kTypes[static_cast<int>(t)];
}

} // namespace

std::size_t dtype_size(DType t) {
    return info(t).size;
}

const char* dtype_name(DType t) {
    return info(t).name;
}

char dtype_marker(DType t) {
    return info(t).marker;
}

bool dtype_from_name(const std::string& n, DType& t) {
    for (const TypeInfo& x : kTypes) {
        if (x.t != DType::Byte && n == x.name) {
            t = x.t;
            return true;
        }
    }

    if (n == "float64") {
        t = DType::Double;
    } else if (n == "float32") {
        t = DType::Single;
    } else if (n == "float16") {
        t = DType::Half;
    } else if (n == "bool") {
        t = DType::Bool;
    } else if (n == "byte") {
        t = DType::Byte;                    // the spec's alias for 8-bit byte arrays ([B] in BJData)
    } else {
        return false;
    }

    return true;
}

bool dtype_from_marker(char m, DType& t) {
    for (const TypeInfo& x : kTypes) {
        if (x.marker == m) {
            t = x.t;
            return true;
        }
    }

    return false;
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sgn = (h >> 15) & 1, ex = (h >> 10) & 31, fr = h & 1023;
    float f;

    if (ex == 0) {
        f = std::ldexp(static_cast<float>(fr), -24);
    } else if (ex == 31) {
        f = fr ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        f = std::ldexp(static_cast<float>(fr | 1024), static_cast<int>(ex) - 25);
    }

    return sgn ? -f : f;
}

std::uint16_t float_to_half(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000;
    const std::uint32_t ax = x & 0x7FFFFFFF;

    if (ax >= 0x7F800000) {                 // inf or nan
        return static_cast<std::uint16_t>(sign | 0x7C00 | (ax > 0x7F800000 ? 0x200 : 0));
    }

    if (ax >= 0x477FF000) {                 // rounds to at least 65520: overflow
        return static_cast<std::uint16_t>(sign | 0x7C00);
    }

    if (ax < 0x38800000) {                  // below the smallest normal half: subnormal or zero
        if (ax < 0x33000000) {
            return static_cast<std::uint16_t>(sign);
        }

        const int e = static_cast<int>(ax >> 23);
        const std::uint32_t m = (ax & 0x7FFFFF) | 0x800000;
        const int shift = 126 - e;          // 14 .. 24 bits off
        std::uint32_t r = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);

        if (rem > half || (rem == half && (r & 1))) {
            ++r;
        }

        return static_cast<std::uint16_t>(sign | r);
    }

    std::uint32_t r = ((ax >> 13) - (112u << 10));
    const std::uint32_t rem = ax & 0x1FFF;

    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) {
        ++r;                                // a carry into the exponent is still right
    }

    return static_cast<std::uint16_t>(sign | r);
}

// ----------------------------------------------------------------------
// Buffers and NDArray
// ----------------------------------------------------------------------

namespace {

const std::size_t kLarge = std::size_t(4) << 20;     // arrays from here on: the large-array path

#if defined(__linux__) && defined(MADV_HUGEPAGE)
/** @brief Free 2 MiB blocks in the kernel's Normal and Movable zones (/proc/buddyinfo orders 9
 *  and up, in 2 MiB units); -1 when unknown. Huge pages come from there without compaction */
long free_huge_blocks() {
    std::FILE* f = std::fopen("/proc/buddyinfo", "r");

    if (!f) {
        return -1;
    }

    long total = 0;
    char line[512];

    while (std::fgets(line, sizeof(line), f)) {
        const char* z = std::strstr(line, "zone");

        if (!z || !(std::strstr(z, "Normal") || std::strstr(z, "Movable"))) {
            continue;                       // DMA zones: kept for devices, not given to large pages
        }

        const char* q = z + 4;

        while (*q == ' ') {
            ++q;
        }

        while (*q && *q != ' ') {
            ++q;                            // the zone's name
        }

        long count[16];
        int orders = 0;

        while (orders < 16) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);

            if (end == q) {
                break;
            }

            count[orders++] = v;
            q = end;
        }

        for (int o = 9; o < orders; ++o) {
            total += count[o] << (o - 9);
        }
    }

    std::fclose(f);
    return total;
}
#endif

/** @brief Map fresh memory in now, a page per write, on jdai's threads: the kernel faults the
 *  pages of separate threads in parallel, where one thread filling the array later would take
 *  every fault in turn (190 ms for 256 MiB of 4 KiB pages on a 64-core machine) */
void touch_pages(std::uint8_t* p, std::size_t n) {
    const std::size_t page = 4096;
    const std::size_t nt = std::min<std::size_t>(static_cast<std::size_t>(std::max(1, threads())), n / (std::size_t(1) << 20));
    auto work = [&](std::size_t t) {
        const std::size_t a = n * t / nt, e = n * (t + 1) / nt;

        for (std::size_t i = a - a % page; i < e; i += page) {
            if (i >= a) {
                p[i] = 0;
            }
        }

        if (e > a) {
            p[e - 1] = 0;
        }
    };

    if (nt <= 1) {
        work(0);
        return;
    }

    fork_join(nt, work);
}

} // namespace

// Freed large buffers, kept for the next arrays (at most g_cache_max bytes in all): memory given
// back to the system and allocated again is faulted in and zeroed again, page by page, which took a
// third of the time of loading compressed arrays, and more on several threads
namespace {

struct Spare {
    std::uint8_t* raw;                      ///< from posix_memalign or malloc
    std::uint8_t* data;
    std::size_t cap;
};

struct BufferCache {
    std::mutex lock;
    std::vector<Spare> spare;               ///< the latest freed last
    std::size_t held = 0, max = 0;
};

/** @brief The cache; never destroyed, as arrays may be freed after the static objects are */
BufferCache& buffer_cache() {
    static BufferCache* const c = [] {
        BufferCache* b = new BufferCache;
#if !defined(__SANITIZE_ADDRESS__)       // (there, a use of a freed array must be seen)
        b->max = sizeof(void*) >= 8 ? std::size_t(256) << 20 : 0;
#endif
        return b;
    }();
    return *c;
}

/** @brief A freed buffer: into the cache, the oldest ones dropped for it, or back to the system */
void give_buffer(const Spare& s) {
#if defined(__linux__) && defined(MADV_FREE)
    // the kernel may take its pages back when memory runs short (they are reused as they are until then)
    const std::uintptr_t page = 4096, at = reinterpret_cast<std::uintptr_t>(s.data);
    const std::uintptr_t p0 = (at + page - 1) / page * page, p1 = (at + s.cap) / page * page;

    if (s.cap >= kLarge) {
        ::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_FREE);
    }

#endif
    std::vector<std::uint8_t*> drop;
    BufferCache& c = buffer_cache();
    {
        std::lock_guard<std::mutex> guard(c.lock);

        if (s.cap > c.max) {
            drop.push_back(s.raw);
        } else {
            std::size_t k = 0;

            for (; c.held + s.cap > c.max; ++k) {
                c.held -= c.spare[k].cap;
                drop.push_back(c.spare[k].raw);
            }

            c.spare.erase(c.spare.begin(), c.spare.begin() + static_cast<std::ptrdiff_t>(k));
            c.spare.push_back(s);
            c.held += s.cap;
        }
    }

    for (std::uint8_t* p : drop) {
        std::free(p);
    }
}

/** @brief The smallest spare buffer of n to 1.25 n bytes; false: none */
bool take_buffer(std::size_t n, Spare& s) {
    BufferCache& c = buffer_cache();
    std::lock_guard<std::mutex> guard(c.lock);
    std::size_t best = c.spare.size();

    for (std::size_t k = c.spare.size(); k-- > 0;) {
        if (c.spare[k].cap >= n && c.spare[k].cap - n <= n / 4 && (best == c.spare.size() || c.spare[k].cap < c.spare[best].cap)) {
            best = k;
        }
    }

    if (best == c.spare.size()) {
        return false;
    }

    s = c.spare[best];
    c.held -= s.cap;
    c.spare.erase(c.spare.begin() + static_cast<std::ptrdiff_t>(best));
    return true;
}

} // namespace

void set_buffer_cache(std::size_t bytes) {
    std::vector<Spare> drop;
    BufferCache& c = buffer_cache();
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.max = bytes;

        while (c.held > c.max) {
            c.held -= c.spare.front().cap;
            drop.push_back(c.spare.front());
            c.spare.erase(c.spare.begin());
        }
    }

    for (const Spare& s : drop) {
        std::free(s.raw);
    }
}

Buffer allocate_buffer(std::size_t n, bool touch) {
    Buffer b;
    b.size = n;

    if (n < kLarge) {
        // one allocation, 64-byte aligned inside; the owner frees the original pointer
        std::uint8_t* raw = static_cast<std::uint8_t*>(std::malloc(n + 64));

        if (!raw) {
            throw std::bad_alloc();
        }

        b.owner = std::shared_ptr<void>(raw, std::free);
        b.data = raw + (64 - (reinterpret_cast<std::uintptr_t>(raw) & 63));
        return b;
    }

    Spare s;

    if (!take_buffer(n, s)) {
        s.raw = nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        // large arrays in transparent huge pages (as numpy allocates its own) while the kernel has free
        // 2 MiB blocks to spare: then filling the array takes a fault per 2 MiB, not per 4 KiB. When it
        // has few (memory fragmented by a long uptime), asking for huge pages makes each fault wait for
        // the kernel to compact memory, 3x slower than small pages; small pages are used then.
        const std::size_t huge = std::size_t(2) << 20;
        const std::size_t len = (n + huge - 1) / huge * huge;
        void* raw = nullptr;
        const long spare = free_huge_blocks();

        if (spare >= 0 && static_cast<std::size_t>(spare) >= 2 * (len / huge) + 64 && ::posix_memalign(&raw, huge, len) == 0) {
            ::madvise(raw, len, MADV_HUGEPAGE);
            s.raw = s.data = static_cast<std::uint8_t*>(raw);
            s.cap = len;
        }

#endif

        if (!s.raw) {
            s.raw = static_cast<std::uint8_t*>(std::malloc(n + 64));

            if (!s.raw) {
                throw std::bad_alloc();
            }

            s.data = s.raw + (64 - (reinterpret_cast<std::uintptr_t>(s.raw) & 63));
            s.cap = n;
        }

        if (touch) {
            touch_pages(s.data, n);
        }
    }

    b.data = s.data;
    b.owner = std::shared_ptr<void>(s.raw, [s](void*) {
        give_buffer(s);
    });
    return b;
}

Buffer allocate_bytes(std::size_t n) {
    return allocate_buffer(n, true);
}

Buffer allocate_scratch(std::size_t n) {
    if (n >= kLarge || n < (std::size_t(32) << 10)) {
        return allocate_buffer(n, true);
    }

    Spare s;

    if (!take_buffer(n, s)) {
        s.raw = static_cast<std::uint8_t*>(std::malloc(n + 64));

        if (!s.raw) {
            throw std::bad_alloc();
        }

        s.data = s.raw + (64 - (reinterpret_cast<std::uintptr_t>(s.raw) & 63));
        s.cap = n;
    }

    Buffer b;
    b.data = s.data;
    b.size = n;
    b.owner = std::shared_ptr<void>(s.raw, [s](void*) {
        give_buffer(s);
    });
    return b;
}

namespace {

class DefaultAllocator : public Allocator {
  public:
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) {
        return allocate_bytes(nbytes);
    }
};

} // namespace

Allocator& default_allocator() {
    static DefaultAllocator a;
    return a;
}

std::uint64_t NDArray::numel() const {
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < dims.size(); ++k) {
        n *= dims[k];
    }

    return n;
}

bool NDArray::order_free() const {
    int longer = 0;

    for (std::size_t k = 0; k < dims.size(); ++k) {
        longer += dims[k] > 1 ? 1 : 0;
    }

    return longer <= 1;
}

NDArray NDArray::make(DType t, const std::vector<std::uint64_t>& dims, Order o, bool complex, Allocator* a) {
    NDArray r;
    r.dtype = t;
    r.dims = dims.empty() ? std::vector<std::uint64_t>(1, 1) : dims;
    r.order = o;
    r.complex = complex;
    std::uint64_t n = 1;
    // its bytes must fit a size_t: elements of their own size (complex: twice), not of the largest
    // (a 1 GB uint16 volume fits a 32-bit address space, as in WebAssembly)
    const std::uint64_t limit = std::numeric_limits<std::size_t>::max() / r.elem_size();

    for (std::size_t k = 0; k < r.dims.size(); ++k) {
        if (r.dims[k] && n > limit / r.dims[k]) {
            throw Error("array dimensions are too large");
        }

        n *= r.dims[k];
    }

    const std::size_t nbytes = static_cast<std::size_t>(n) * r.elem_size();
    r.buf = (a ? *a : default_allocator()).allocate(t, r.dims, o, complex, nbytes);
    return r;
}

NDArray NDArray::to_order(Order o, Allocator* a) const {
    if (order == o || order_free()) {
        if (!a) {
            NDArray r(*this);
            r.order = o;
            return r;
        }

        NDArray r = make(dtype, dims, o, complex, a);

        if (nbytes()) {
            std::memcpy(r.buf.data, buf.data, nbytes());
        }

        return r;
    }

    NDArray r = make(dtype, dims, o, complex, a);

    if (order == Order::RowMajor) {
        nd::rowmajor_to_colmajor(buf.data, r.buf.data, dims, elem_size());
    } else {
        nd::colmajor_to_rowmajor(buf.data, r.buf.data, dims, elem_size());
    }

    return r;
}

double NDArray::get(std::uint64_t k) const {
    const std::size_t es = dtype_size(dtype);
    const std::uint8_t* q = buf.data + static_cast<std::size_t>(k) * elem_size();

    switch (dtype) {
        case DType::Int8: {
            std::int8_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt8:
        case DType::Bool:
        case DType::Char:
        case DType::Byte:
            return *q;

        case DType::Int16: {
            std::int16_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt16: {
            std::uint16_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Int32: {
            std::int32_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt32: {
            std::uint32_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Int64: {
            std::int64_t v;
            std::memcpy(&v, q, es);
            return static_cast<double>(v);
        }

        case DType::UInt64: {
            std::uint64_t v;
            std::memcpy(&v, q, es);
            return static_cast<double>(v);
        }

        case DType::Half: {
            std::uint16_t v;
            std::memcpy(&v, q, es);
            return half_to_float(v);
        }

        case DType::Single: {
            float v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Double: {
            double v;
            std::memcpy(&v, q, es);
            return v;
        }
    }

    return 0;
}

// ----------------------------------------------------------------------
// Value
// ----------------------------------------------------------------------

// one small payload type per kind: a node allocates and frees only what its kind holds
namespace {

struct StrP {
    std::string s;
};

struct ArrP {
    std::vector<Value> a;

    ArrP() {}
    ArrP(const ArrP& o) : a(o.a) {}

    /** @brief Its items freed on a new stack when this one runs low: freeing a nested tree
     *  recurses once per level, as reading it does */
    ~ArrP() {
        if (JDAI_UNLIKELY(!a.empty() && stack_low())) {
            stack_hop([&]() {
                std::vector<Value>().swap(a);
            });
        }
    }
};

/** @brief An object's members, and for one of kIndexMin or more members an index of their names:
 *  built by the first lookup, extended to members appended since (a later duplicate name keeps
 *  pointing at the first, as a linear search finds it), dropped by members_mut() (whose caller
 *  may change anything) and not copied. Lookups of a shared object may come from several
 *  threads (jdai decodes on threads), so the index is built and read under a lock */
struct ObjP {
    static const std::size_t kIndexMin = 12;
    static const std::size_t npos = static_cast<std::size_t>(-1);

    Members m;
    mutable std::unordered_map<std::string, std::size_t> idx;
    mutable std::size_t nidx = 0;           ///< the first nidx members are indexed
    mutable std::mutex lock;

    ObjP() {}
    ObjP(const ObjP& o) : m(o.m) {}

    /** @brief Its members freed on a new stack when this one runs low (as ArrP's items) */
    ~ObjP() {
        if (JDAI_UNLIKELY(!m.empty() && stack_low())) {
            stack_hop([&]() {
                Members().swap(m);
            });
        }
    }

    void drop() {
        std::lock_guard<std::mutex> g(lock);
        idx.clear();
        nidx = 0;
    }

    /** @brief The position of a member, npos when absent */
    std::size_t locate(const std::string& key) const {
        if (m.size() < kIndexMin) {
            for (std::size_t k = 0; k < m.size(); ++k) {
                if (m[k].first == key) {
                    return k;
                }
            }

            return npos;
        }

        std::lock_guard<std::mutex> g(lock);

        for (int pass = 0; pass < 2; ++pass) {
            if (nidx > m.size()) {          // members removed: start again
                idx.clear();
                nidx = 0;
            }

            for (; nidx < m.size(); ++nidx) {
                idx.insert(std::make_pair(m[nidx].first, nidx));
            }

            std::unordered_map<std::string, std::size_t>::const_iterator it = idx.find(key);

            if (it == idx.end()) {
                return npos;
            }

            if (it->second < m.size() && m[it->second].first == key) {
                return it->second;
            }

            idx.clear();                    // stale (members changed in place): rebuild once
            nidx = 0;
        }

        return npos;
    }
};

struct NdP {
    NDArray nd;
};

struct ExtP {
    Extension ext;
};

} // namespace

#define PS(v) (static_cast<StrP*>((v).get())->s)
#define PA(v) (static_cast<ArrP*>((v).get())->a)
#define PM(v) (static_cast<ObjP*>((v).get())->m)
#define PO(v) (*static_cast<ObjP*>((v).get()))
#define PN(v) (static_cast<NdP*>((v).get())->nd)
#define PE(v) (static_cast<ExtP*>((v).get())->ext)

Value::Value(const char* s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = s;
}

Value::Value(const std::string& s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = s;
}

Value::Value(std::string&& s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = std::move(s);
}

Value::Value(const NDArray& a) : kind_(ND), dtype_(a.dtype), p_(std::make_shared<NdP>()) {
    u_.u = 0;
    PN(p_) = a;
}

Value::Value(NDArray&& a) : kind_(ND), dtype_(a.dtype), p_(std::make_shared<NdP>()) {
    u_.u = 0;
    PN(p_) = std::move(a);
}

Value Value::number(DType t, double d) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = bits::to_i64(d);
    } else if (dtype_is_integer(t)) {
        v.u_.u = bits::to_u64(d);
    } else {
        v.u_.d = d;
    }

    return v;
}

Value Value::integer(std::int64_t i, DType t) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = i;
    } else if (dtype_is_integer(t)) {
        v.u_.u = static_cast<std::uint64_t>(i);
    } else {
        v.u_.d = static_cast<double>(i);
    }

    return v;
}

Value Value::uinteger(std::uint64_t u, DType t) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = static_cast<std::int64_t>(u);
    } else if (dtype_is_integer(t)) {
        v.u_.u = u;
    } else {
        v.u_.d = static_cast<double>(u);
    }

    return v;
}

Value Value::array() {
    Value v;
    v.kind_ = Array;
    v.p_ = std::make_shared<ArrP>();
    return v;
}

Value Value::array(std::vector<Value>&& items) {
    Value v = array();
    PA(v.p_) = std::move(items);
    return v;
}

Value Value::object() {
    Value v;
    v.kind_ = Object;
    v.p_ = std::make_shared<ObjP>();
    return v;
}

Value Value::object(Members&& m) {
    Value v = object();
    PM(v.p_) = std::move(m);
    return v;
}

Value Value::extension(std::uint64_t type, std::vector<std::uint8_t>&& bytes) {
    Value v;
    v.kind_ = Ext;
    v.p_ = std::make_shared<ExtP>();
    PE(v.p_).type = type;
    PE(v.p_).bytes = std::move(bytes);
    return v;
}

Value Value::bignum(const std::string& text) {
    Value v(text);
    v.kind_ = BigNum;
    return v;
}

void Value::need(Kind k, const char* what) const {
    if (kind_ != k) {
        throw type_error(std::string("the value is not ") + what + " (it is " + (kind_ == Null ? "null" : type_name()) + ")");
    }
}

// ---- the nlohmann/json-style interface (jdata) ----

namespace {

bool is_pair_item(const Value& v) {
    return v.is_array() && v.array_items().size() == 2 && v.array_items()[0].is_string();
}

} // namespace

Value::Value(std::initializer_list<Value> items) : Value() {
    bool obj = items.size() > 0;

    for (const Value& v : items) {
        if (!is_pair_item(v)) {
            obj = false;
            break;
        }
    }

    if (obj) {
        *this = object();
        Members& m = PM(p_);
        m.reserve(items.size());

        for (const Value& v : items) {
            const std::string& k = v.array_items()[0].str();
            Value* old = find_mut(k);

            if (old) {
                *old = v.array_items()[1];        // a repeated key: the last one wins (as in a JSON object)
            } else {
                m.push_back(std::make_pair(k, v.array_items()[1]));
            }
        }
    } else {
        *this = array(std::vector<Value>(items.begin(), items.end()));
    }
}

Value Value::array(std::initializer_list<Value> items) {
    return array(std::vector<Value>(items.begin(), items.end()));
}

Value Value::object(std::initializer_list<Value> pairs) {
    Value v = object();

    for (const Value& p : pairs) {
        if (!is_pair_item(p)) {
            throw type_error("object(): each item must be a [key, value] pair with a string key");
        }

        v[p.array_items()[0].str()] = p.array_items()[1];
    }

    return v;
}

const char* Value::type_name() const {
    switch (kind_) {
        case Null:
            return "null";

        case Bool:
            return "boolean";

        case Number:
            return "number";

        case String:
            return "string";

        case Array:
            return "array";

        case Object:
            return "object";

        case ND:
            return "ndarray";

        case Ext:
            return "extension";

        case BigNum:
            return "bignum";
    }

    return "unknown";
}

const Value& Value::operator[](const std::string& key) const {
    return at(key);
}

Value& Value::operator[](std::size_t i) {
    if (kind_ == Null) {
        *this = array();
    }

    if (kind_ == ND) {
        throw type_error("an N-D array has no items to index: use nd<T>() for its elements");
    }

    std::vector<Value>& a = array_items_mut();

    if (i >= a.size()) {
        a.resize(i + 1);
    }

    return a[i];
}

const Value& Value::operator[](std::size_t i) const {
    return at(i);
}

Value& Value::at(const std::string& key) {
    need(Object, "an object");
    Value* v = find_mut(key);

    if (!v) {
        throw out_of_range("no member \"" + key + "\"");
    }

    return *v;
}

const Value& Value::at(const std::string& key) const {
    need(Object, "an object");
    const Value* v = find(key);

    if (!v) {
        throw out_of_range("no member \"" + key + "\"");
    }

    return *v;
}

Value& Value::at(std::size_t i) {
    if (kind_ == ND) {
        throw type_error("an N-D array has no items to index: use nd<T>() for its elements");
    }

    std::vector<Value>& a = array_items_mut();

    if (i >= a.size()) {
        throw out_of_range("item " + std::to_string(static_cast<unsigned long long>(i)) + " of " +
                           std::to_string(static_cast<unsigned long long>(a.size())));
    }

    return a[i];
}

const Value& Value::at(std::size_t i) const {
    if (kind_ == ND) {
        throw type_error("an N-D array has no items to index: use nd<T>() for its elements");
    }

    const std::vector<Value>& a = array_items();

    if (i >= a.size()) {
        throw out_of_range("item " + std::to_string(static_cast<unsigned long long>(i)) + " of " +
                           std::to_string(static_cast<unsigned long long>(a.size())));
    }

    return a[i];
}

bool Value::contains(const std::string& key) const {
    return find(key) != nullptr;
}

std::string Value::value(const std::string& key, const char* def) const {
    const Value* v = find(key);
    return v ? v->str() : std::string(def);
}

std::size_t Value::erase(const std::string& key) {
    need(Object, "an object");
    Members& m = members_mut();

    for (std::size_t k = 0; k < m.size(); ++k) {
        if (m[k].first == key) {
            m.erase(m.begin() + static_cast<std::ptrdiff_t>(k));
            return 1;
        }
    }

    return 0;
}

void Value::erase(std::size_t i) {
    std::vector<Value>& a = array_items_mut();

    if (i >= a.size()) {
        throw out_of_range("item " + std::to_string(static_cast<unsigned long long>(i)) + " of " +
                           std::to_string(static_cast<unsigned long long>(a.size())));
    }

    a.erase(a.begin() + static_cast<std::ptrdiff_t>(i));
}

bool Value::empty() const {
    switch (kind_) {
        case Null:
            return true;

        case Array:
        case Object:
        case ND:
            return size() == 0;

        default:
            return false;
    }
}

void Value::clear() {
    switch (kind_) {
        case Bool:
            u_.u = 0;
            break;

        case Number:
            u_.u = 0;                       // 0 in every type (integers and +0.0)
            break;

        case String:
        case BigNum:
            str_mut().clear();
            break;

        case Array:
            *this = array();
            break;

        case Object:
            *this = object();
            break;

        case ND:
            *this = Value(NDArray::make(nd().dtype, std::vector<std::uint64_t>(1, 0), nd().order, nd().complex));
            break;

        case Ext:
            *this = extension(ext().type, std::vector<std::uint8_t>());
            break;

        default:
            break;
    }
}

Value::iterator Value::begin() {
    if (kind_ == Object) {
        return iterator(members_mut().begin());
    }

    if (kind_ == Null) {
        return iterator();
    }

    std::vector<Value>& a = array_items_mut();
    return iterator(a.begin(), a.begin());
}

Value::iterator Value::end() {
    if (kind_ == Object) {
        return iterator(members_mut().end());
    }

    if (kind_ == Null) {
        return iterator();
    }

    std::vector<Value>& a = array_items_mut();
    return iterator(a.end(), a.begin());
}

Value::const_iterator Value::begin() const {
    if (kind_ == Object) {
        return const_iterator(members().begin());
    }

    if (kind_ == Null) {
        return const_iterator();
    }

    const std::vector<Value>& a = array_items();
    return const_iterator(a.begin(), a.begin());
}

Value::const_iterator Value::end() const {
    if (kind_ == Object) {
        return const_iterator(members().end());
    }

    if (kind_ == Null) {
        return const_iterator();
    }

    const std::vector<Value>& a = array_items();
    return const_iterator(a.end(), a.begin());
}

Value::const_iterator Value::cbegin() const {
    return begin();
}

Value::const_iterator Value::cend() const {
    return end();
}

value_items<false> Value::items() {
    iterator b = begin();
    return value_items<false>(b, end());
}

value_items<true> Value::items() const {
    return value_items<true>(begin(), end());
}

namespace detail {

void kind_error(const char* want, const Value& j) {
    throw type_error(std::string("cannot convert ") + (j.is_null() ? "null" : j.type_name()) + " to " + want);
}

} // namespace detail

void from_jdata(const Value& j, bool& b) {
    if (!j.is_bool()) {
        detail::kind_error("a boolean", j);
    }

    b = j.as_bool();
}

void from_jdata(const Value& j, std::string& s) {
    if (!j.is_string() && j.kind() != Value::BigNum) {
        detail::kind_error("a string", j);
    }

    s = j.str();
}

void from_jdata(const Value& j, Value& v) {
    v = j;
}

void from_jdata(const Value& j, NDArray& a) {
    a = j.nd();
}

bool value_equals_double(const Value& v, double d) {
    return v.is_number() && v.as_double() == d;
}

bool value_equals_int(const Value& v, std::int64_t i) {
    if (!v.is_number()) {
        return false;
    }

    if (v.is_integer()) {
        return v.is_unsigned() ? (i >= 0 && v.as_uint64() == static_cast<std::uint64_t>(i)) : v.as_int64() == i;
    }

    return v.as_double() == static_cast<double>(i);
}

bool value_equals_uint(const Value& v, std::uint64_t u) {
    if (!v.is_number()) {
        return false;
    }

    if (v.is_integer()) {
        return v.is_unsigned() ? v.as_uint64() == u : (v.as_int64() >= 0 && static_cast<std::uint64_t>(v.as_int64()) == u);
    }

    return v.as_double() == static_cast<double>(u);
}

bool operator==(const Value& v, bool b) {
    return v.is_bool() && v.as_bool() == b;
}

bool operator==(const Value& v, const char* s) {
    return v.is_string() && v.str() == s;
}

bool operator==(const Value& v, const std::string& s) {
    return v.is_string() && v.str() == s;
}

void Value::detach() {
    if (!p_ || p_.use_count() <= 1) {
        return;
    }

    switch (kind_) {
        case String:
        case BigNum:
            p_ = std::make_shared<StrP>(*static_cast<StrP*>(p_.get()));
            break;

        case Array:
            p_ = std::make_shared<ArrP>(*static_cast<ArrP*>(p_.get()));
            break;

        case Object:
            p_ = std::make_shared<ObjP>(*static_cast<ObjP*>(p_.get()));
            break;

        case ND:
            p_ = std::make_shared<NdP>(*static_cast<NdP*>(p_.get()));
            break;

        case Ext:
            p_ = std::make_shared<ExtP>(*static_cast<ExtP*>(p_.get()));
            break;

        default:
            break;
    }
}

bool Value::as_bool() const {
    if (kind_ == Bool) {
        return u_.u != 0;
    }

    return as_double() != 0;
}

double Value::as_double() const {
    if (kind_ == Bool) {
        return u_.u ? 1.0 : 0.0;
    }

    if (kind_ != Number) {
        throw Error("the value is not a number");
    }

    return dtype_is_signed(dtype_) ? static_cast<double>(u_.i) : dtype_is_integer(dtype_) ? static_cast<double>(u_.u) : u_.d;
}

std::int64_t Value::as_int64() const {
    if (kind_ == Number && dtype_is_integer(dtype_)) {
        return dtype_is_signed(dtype_) ? u_.i : static_cast<std::int64_t>(u_.u);
    }

    return bits::to_i64(as_double());
}

std::uint64_t Value::as_uint64() const {
    if (kind_ == Number && dtype_is_integer(dtype_)) {
        return dtype_is_signed(dtype_) ? static_cast<std::uint64_t>(u_.i) : u_.u;
    }

    return bits::to_u64(as_double());
}

const std::string& Value::str() const {
    if (kind_ != String && kind_ != BigNum) {
        throw Error("the value is not a string");
    }

    return PS(p_);
}

std::string& Value::str_mut() {
    if (kind_ != String && kind_ != BigNum) {
        throw Error("the value is not a string");
    }

    detach();
    return PS(p_);
}

const std::vector<Value>& Value::array_items() const {
    need(Array, "an array");
    return PA(p_);
}

std::vector<Value>& Value::array_items_mut() {
    need(Array, "an array");
    detach();
    return PA(p_);
}

void Value::push_back(const Value& v) {
    if (kind_ == Null) {
        *this = array();                    // as nlohmann/json: a null value becomes a list
    }

    array_items_mut().push_back(v);
}

void Value::push_back(Value&& v) {
    if (kind_ == Null) {
        *this = array();
    }

    array_items_mut().push_back(std::move(v));
}

const Members& Value::members() const {
    need(Object, "an object");
    return PM(p_);
}

Members& Value::members_mut() {
    need(Object, "an object");
    detach();
    PO(p_).drop();                          // the caller may change anything
    return PM(p_);
}

const Value* Value::find(const std::string& key) const {
    if (kind_ != Object) {
        return nullptr;
    }

    const std::size_t k = PO(p_).locate(key);
    return k == ObjP::npos ? nullptr : &PM(p_)[k].second;
}

Value* Value::find_mut(const std::string& key) {
    if (kind_ != Object) {
        return nullptr;
    }

    detach();
    const std::size_t k = PO(p_).locate(key);
    return k == ObjP::npos ? nullptr : &PM(p_)[k].second;
}

Value& Value::operator[](const std::string& key) {
    if (kind_ == Null) {
        *this = object();
    }

    need(Object, "an object");
    Value* v = find_mut(key);

    if (v) {
        return *v;
    }

    Members& m = PM(p_);                    // appended: the index takes it in at the next lookup
    m.push_back(std::make_pair(key, Value()));
    return m.back().second;
}

void Value::append(const std::string& key, Value&& v) {
    need(Object, "an object");
    detach();
    PM(p_).push_back(std::make_pair(key, std::move(v)));
}

std::size_t Value::size() const {
    switch (kind_) {
        case Null:
            return 0;

        case Array:
            return PA(p_).size();

        case Object:
            return PM(p_).size();

        case ND:
            return static_cast<std::size_t>(PN(p_).numel());

        default:
            return 1;
    }
}

const NDArray& Value::nd() const {
    need(ND, "an N-D array");
    return PN(p_);
}

NDArray& Value::nd_mut() {
    need(ND, "an N-D array");

    if (p_.use_count() > 1) {
        // copy the payload and the array's bytes: the copy must not write into shared memory
        p_ = std::make_shared<NdP>(*static_cast<NdP*>(p_.get()));
        NDArray& a = PN(p_);
        Buffer b = allocate_bytes(a.buf.size);

        if (a.buf.size) {
            std::memcpy(b.data, a.buf.data, a.buf.size);
        }

        a.buf = b;
    }

    return PN(p_);
}

const Extension& Value::ext() const {
    need(Ext, "an extension");
    return PE(p_);
}

bool Value::operator==(const Value& o) const {
    if (kind_ != o.kind_) {
        return false;
    }

    switch (kind_) {
        case Null:
            return true;

        case Bool:
            return u_.u == o.u_.u;

        case Number:
            if (dtype_ != o.dtype_) {
                return false;
            }

            if (dtype_is_integer(dtype_)) {
                return u_.u == o.u_.u;
            }

            return u_.d == o.u_.d || (u_.d != u_.d && o.u_.d != o.u_.d);

        case String:
        case BigNum:
            return PS(p_) == PS(o.p_);

        case Array:     // (nested values compared on a new stack when this one runs low)
            return stack_guard([&]() {
                return PA(p_) == PA(o.p_);
            });

        case Object:
            return stack_guard([&]() {
                return PM(p_) == PM(o.p_);
            });

        case Ext:
            return PE(p_).type == PE(o.p_).type && PE(p_).bytes == PE(o.p_).bytes;

        case ND: {
            const NDArray& a = PN(p_);
            const NDArray& b = PN(o.p_);

            if (a.dtype != b.dtype || a.complex != b.complex || a.dims != b.dims) {
                return false;
            }

            if (a.order == b.order || a.order_free()) {
                return a.nbytes() == 0 || std::memcmp(a.buf.data, b.buf.data, a.nbytes()) == 0;
            }

            const NDArray c = b.to_order(a.order);
            return a.nbytes() == 0 || std::memcmp(a.buf.data, c.buf.data, a.nbytes()) == 0;
        }
    }

    return false;
}

} // namespace jdai

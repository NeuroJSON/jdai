// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file test_dlpack.cpp  @brief Aligned payloads (WriteOptions::align), zero-copy views of files,
 *  and DLPack tensors in and out (C++ and C interfaces) */

#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "jdai/dlpack.hpp"
#include "jdai/jdai.h"
#include "jdai/jdai.hpp"

using namespace jdai;

namespace {

std::string out(const std::string& name) {
    return std::string(JDAI_TEST_OUT) + "/" + name;
}

Value sample() {
    std::vector<double> a(1000);
    std::vector<std::int16_t> b(7 * 9 * 11);
    std::vector<float> c(33 * 17);
    std::vector<double> f(5 * 6);

    for (std::size_t k = 0; k < a.size(); ++k) {
        a[k] = 0.5 * static_cast<double>(k);
    }

    for (std::size_t k = 0; k < b.size(); ++k) {
        b[k] = static_cast<std::int16_t>(k % 999);
    }

    for (std::size_t k = 0; k < c.size(); ++k) {
        c[k] = static_cast<float>(k) / 7.0f;
    }

    for (std::size_t k = 0; k < f.size(); ++k) {
        f[k] = static_cast<double>(k) * 3.0;
    }

    Value v = Value::object();
    v["a"] = ndarray({1000}, a);
    v["longer_key_name_x"] = ndarray({7, 9, 11}, b);
    v["f32"] = ndarray({33, 17}, c);
    v["fort"] = ndarray({5, 6}, f, Order::ColMajor);
    v["n"] = Value(5);
    v["s"] = Value("text");
    Value nested = Value::object();
    nested["k"] = Value(3);
    nested["w"] = ndarray({10}, std::vector<std::uint64_t>(10, 7));
    v["nested"] = nested;
    Value list = Value::array();
    list.push_back(ndarray({13}, std::vector<std::int32_t>(13, -2)));
    list.push_back(Value("x"));
    list.push_back(ndarray({3, 3}, std::vector<double>(9, 1.25)));
    v["list"] = list;
    return v;
}

/** @brief Each N-D array in v (depth first) */
void arrays(const Value& v, std::vector<const NDArray*>& out) {
    if (v.is_ndarray()) {
        out.push_back(&v.nd());
    } else if (v.is_object()) {
        for (std::size_t k = 0; k < v.members().size(); ++k) {
            arrays(v.members()[k].second, out);
        }
    } else if (v.is_array()) {
        for (std::size_t k = 0; k < v.array_items().size(); ++k) {
            arrays(v.array_items()[k], out);
        }
    }
}

/** @brief The arrays of v that point into [p, p + n): their offsets there */
std::vector<std::size_t> offsets_in(const Value& v, const std::uint8_t* p, std::size_t n) {
    std::vector<const NDArray*> as;
    arrays(v, as);
    std::vector<std::size_t> r;

    for (std::size_t k = 0; k < as.size(); ++k) {
        const std::uint8_t* q = as[k]->bytes();

        if (q >= p && q < p + n) {
            r.push_back(static_cast<std::size_t>(q - p));
        }
    }

    return r;
}

/** @brief An owner for bytes the test keeps alive itself */
std::shared_ptr<void> keep() {
    static int token = 0;
    return std::shared_ptr<void>(static_cast<void*>(&token), [](void*) {});
}

int g_deleted = 0;

void count_deleter(DLManagedTensorVersioned* self) {
    ++g_deleted;
    (void)self;
}

void count_deleter0(DLManagedTensor* self) {
    ++g_deleted;
    (void)self;
}

/** @brief A tensor over data that the test owns; the deleter only counts */
DLManagedTensorVersioned tensor(void* data, DLDataType t, std::vector<std::int64_t>& shape, std::int64_t* strides) {
    DLManagedTensorVersioned m;
    std::memset(&m, 0, sizeof m);
    m.version.major = DLPACK_MAJOR_VERSION;
    m.version.minor = DLPACK_MINOR_VERSION;
    m.deleter = &count_deleter;
    m.dl_tensor.data = data;
    m.dl_tensor.device.device_type = kDLCPU;
    m.dl_tensor.ndim = static_cast<std::int32_t>(shape.size());
    m.dl_tensor.dtype = t;
    m.dl_tensor.shape = shape.data();
    m.dl_tensor.strides = strides;
    return m;
}

DLDataType dt(std::uint8_t code, std::uint8_t bits) {
    DLDataType t;
    t.code = code;
    t.bits = bits;
    t.lanes = 1;
    return t;
}

} // namespace

// ---- WriteOptions::align ----

TEST(align_buffer) {
    const Value v = sample();
    const std::string plain = dump_bjdata(v);

    for (std::size_t al : {
                std::size_t(8), std::size_t(64), std::size_t(4096)
            }) {
        WriteOptions w;
        w.align = al;
        const std::string b = dump_bjdata(v, w);
        CHECK(b.size() >= plain.size());
        ReadOptions r;
        r.zero_copy = true;
        r.input_owner = keep();
        const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(b.data());
        const Value got = parse_bjdata(p, b.size(), r);
        CHECK(got == v);
        const std::vector<std::size_t> offs = offsets_in(got, p, b.size());
        CHECK(offs.size() == 7);            // every array is a view of the bytes

        for (std::size_t k = 0; k < offs.size(); ++k) {
            CHECK(offs[k] % al == 0);
        }
    }

    // the unaligned bytes: the same values; most arrays not even aligned to 8 bytes
    ReadOptions r;
    r.zero_copy = true;
    r.input_owner = keep();
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(plain.data());
    const std::vector<std::size_t> offs = offsets_in(parse_bjdata(p, plain.size(), r), p, plain.size());
    std::size_t odd = 0;

    for (std::size_t k = 0; k < offs.size(); ++k) {
        odd += offs[k] % 8 != 0;
    }

    CHECK(odd > 0);
}

TEST(align_root_and_options) {
    WriteOptions w;
    w.align = 64;
    const Value root = ndarray({3, 5, 7}, std::vector<float>(105, 2.5f));
    const std::string b = dump_bjdata(root, w);
    CHECK(b[0] == 'N');                     // no-op bytes before the root
    CHECK(parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size()) == root);
    CHECK((b.size() - 105 * 4) % 64 == 0);  // the payload ends the bytes, and starts aligned

    // nothing to align: compact, UBJSON, compressed payloads, no arrays
    const Value v = sample();
    WriteOptions c(w);
    c.compact = true;
    WriteOptions cc;
    cc.compact = true;
    CHECK(dump_bjdata(v, c) == dump_bjdata(v, cc));
    WriteOptions u(w);
    u.ubjson = true;
    WriteOptions uu;
    uu.ubjson = true;
    CHECK(dump_bjdata(v, u) == dump_bjdata(v, uu));
    SaveOptions z;
    z.format = Format::BJData;
    z.jdata.compression = "zlib";
    z.jdata.compress_min = 0;
    const std::string zb = save_bytes(v, z);
    z.binary.align = 64;
    CHECK(save_bytes(v, z) == zb);
    Value plain = Value::object();
    plain["a"] = Value(1);
    CHECK(dump_bjdata(plain, w) == dump_bjdata(plain));
}

TEST(align_files_zero_copy) {
    const Value v = sample();

    for (const char* ext : {
                ".bjd", ".pmat"
            }) {
        const std::string f = out(std::string("aligned") + ext);
        SaveOptions so;
        so.binary.align = 64;
        save(f, v, so);
        LoadOptions lo;
        lo.binary.zero_copy = true;
        const Value got = load(f, lo);
        CHECK(got == v);
        std::vector<const NDArray*> as;
        arrays(got, as);
        CHECK(as.size() == 7);

        for (std::size_t k = 0; k < as.size(); ++k) {
            // a mapped file starts at a page: an aligned offset is an aligned address
            CHECK(reinterpret_cast<std::uintptr_t>(as[k]->bytes()) % 64 == 0);
        }

        // members read alone through the table (.pmat), and the whole file without zero copy
        LoadOptions one;
        one.keys.push_back("fort");
        one.keys.push_back("nested");
        const Value part = load(f, one);
        CHECK(part["fort"] == v["fort"]);
        CHECK(part["nested"] == v["nested"]);
        CHECK(load(f) == v);
    }

    // the table's locators move with its padding: in-place updates still work
    const std::string f = out("aligned.pmat");
    update(f, "n", Value(77));
    const Value after = load(f);
    CHECK(after["n"] == Value(77));
    CHECK(after["fort"] == v["fort"]);
}

// ---- DLPack: out ----

TEST(dlpack_export) {
    std::vector<double> d(24);

    for (std::size_t k = 0; k < d.size(); ++k) {
        d[k] = static_cast<double>(k);
    }

    DLManagedTensorVersioned* t = nullptr;
    const double* mem = nullptr;
    {
        const Value v = ndarray({2, 3, 4}, d);
        mem = v.nd().data<double>();
        t = to_dlpack(v);
    }   // the value is gone: the tensor keeps its memory

    CHECK(t->version.major == DLPACK_MAJOR_VERSION);
    CHECK(t->dl_tensor.data == mem);        // no copy
    CHECK(t->dl_tensor.device.device_type == kDLCPU);
    CHECK(t->dl_tensor.ndim == 3);
    CHECK(t->dl_tensor.dtype.code == kDLFloat && t->dl_tensor.dtype.bits == 64 && t->dl_tensor.dtype.lanes == 1);
    CHECK(t->dl_tensor.shape[0] == 2 && t->dl_tensor.shape[1] == 3 && t->dl_tensor.shape[2] == 4);
    CHECK(t->dl_tensor.strides[0] == 12 && t->dl_tensor.strides[1] == 4 && t->dl_tensor.strides[2] == 1);
    CHECK(static_cast<const double*>(t->dl_tensor.data)[23] == 23.0);
    t->deleter(t);

    // column-major keeps its layout; complex, booleans, char, half
    const Value cm = ndarray({2, 3}, std::vector<float>(6, 1.0f), Order::ColMajor);
    DLManagedTensor* u = to_dlpack_unversioned(cm);
    CHECK(u->dl_tensor.strides[0] == 1 && u->dl_tensor.strides[1] == 2);
    CHECK(u->dl_tensor.dtype.code == kDLFloat && u->dl_tensor.dtype.bits == 32);
    u->deleter(u);

    const Value cx = ndarray({4}, std::vector<std::complex<float>>(4, std::complex<float>(1, -1)));
    t = to_dlpack(cx);
    CHECK(t->dl_tensor.dtype.code == kDLComplex && t->dl_tensor.dtype.bits == 64);
    t->deleter(t);

    NDArray b;
    b.dtype = DType::Bool;
    b.dims.push_back(3);
    b.buf = allocate_bytes(3);
    std::memset(b.buf.data, 1, 3);
    t = to_dlpack(Value(std::move(b)));
    CHECK(t->dl_tensor.dtype.code == kDLBool && t->dl_tensor.dtype.bits == 8);
    t->deleter(t);

    CHECK_THROWS(to_dlpack(Value(1.5)));
    CHECK_THROWS(to_dlpack(Value::object()));

    // memory not aligned to its elements: copied
    std::vector<std::uint8_t> raw(8 * 5 + 1);
    double* odd = reinterpret_cast<double*>(raw.data() + 1);
    const Value w = wrap(odd, {5});
    t = to_dlpack(w);
    CHECK(t->dl_tensor.data != static_cast<void*>(odd));
    CHECK(reinterpret_cast<std::uintptr_t>(t->dl_tensor.data) % 8 == 0);
    t->deleter(t);
}

// ---- DLPack: in ----

TEST(dlpack_import) {
    std::vector<std::int32_t> d(12);

    for (std::size_t k = 0; k < d.size(); ++k) {
        d[k] = static_cast<std::int32_t>(k);
    }

    // row-major, no strides: the memory used in place, the deleter run at release
    g_deleted = 0;
    std::vector<std::int64_t> shape = {3, 4};
    DLManagedTensorVersioned m = tensor(d.data(), dt(kDLInt, 32), shape, nullptr);
    {
        Value v = from_dlpack(&m);
        CHECK(v.nd().bytes() == reinterpret_cast<const std::uint8_t*>(d.data()));
        CHECK(v.nd().dtype == DType::Int32 && v.nd().dims == std::vector<std::uint64_t>({3, 4}));
        CHECK(v.nd().order == Order::RowMajor);
        Value copy = v;
        CHECK(g_deleted == 0);
        v = Value();
        CHECK(g_deleted == 0);              // a copy still holds it
    }
    CHECK(g_deleted == 1);

    // column-major strides: in place, column-major
    std::int64_t fs[2] = {1, 3};
    m = tensor(d.data(), dt(kDLInt, 32), shape, fs);
    {
        const Value v = from_dlpack(&m);
        CHECK(v.nd().bytes() == reinterpret_cast<const std::uint8_t*>(d.data()));
        CHECK(v.nd().order == Order::ColMajor);
        CHECK(v.nd().data<std::int32_t>()[1] == 1);
    }
    CHECK(g_deleted == 2);

    // other strides (every second column of a 3x8 array): copied, the deleter run at once
    std::vector<std::int32_t> wide(24);

    for (std::size_t k = 0; k < wide.size(); ++k) {
        wide[k] = static_cast<std::int32_t>(k);
    }

    std::int64_t ss[2] = {8, 2};
    m = tensor(wide.data(), dt(kDLInt, 32), shape, ss);
    {
        const Value v = from_dlpack(&m);
        CHECK(g_deleted == 3);
        CHECK(v.nd().bytes() != reinterpret_cast<const std::uint8_t*>(wide.data()));
        const std::int32_t* p = v.nd().data<std::int32_t>();
        CHECK(p[0] == 0 && p[1] == 2 && p[3] == 6 && p[4] == 8 && p[11] == 22);
    }

    // byte_offset, a 0-D tensor
    std::vector<std::int64_t> none;
    m = tensor(d.data(), dt(kDLInt, 32), none, nullptr);
    m.dl_tensor.byte_offset = 4 * 5;
    {
        const Value v = from_dlpack(&m);
        CHECK(v.nd().numel() == 1 && v.nd().data<std::int32_t>()[0] == 5);
    }

    // refused, and then not taken: another device, an unknown type, a newer ABI
    g_deleted = 0;
    m = tensor(d.data(), dt(kDLInt, 32), shape, nullptr);
    m.dl_tensor.device.device_type = kDLCUDA;
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(d.data(), dt(kDLBfloat, 16), shape, nullptr);
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(d.data(), dt(kDLInt, 32), shape, nullptr);
    m.version.major = DLPACK_MAJOR_VERSION + 1;
    CHECK_THROWS(from_dlpack(&m));
    CHECK(g_deleted == 0);

    // DLPack 0.x tensors
    DLManagedTensor m0;
    std::memset(&m0, 0, sizeof m0);
    m0.deleter = &count_deleter0;
    m0.dl_tensor.data = d.data();
    m0.dl_tensor.device.device_type = kDLCPU;
    m0.dl_tensor.ndim = 2;
    m0.dl_tensor.dtype = dt(kDLUInt, 32);
    m0.dl_tensor.shape = shape.data();
    {
        const Value v = from_dlpack(&m0);
        CHECK(v.nd().dtype == DType::UInt32 && v.nd().numel() == 12);
    }
    CHECK(g_deleted == 1);
}

TEST(dlpack_types_and_refusals) {
    // export: unsigned, char and byte arrays are kDLUInt 8; bool is kDLBool; complex is kDLComplex
    const DType u8s[3] = {DType::UInt8, DType::Char, DType::Byte};

    for (int k = 0; k < 3; ++k) {
        NDArray a = NDArray::make(u8s[k], {4});
        std::memset(a.mutable_bytes(), 9, 4);
        DLManagedTensorVersioned* t = to_dlpack(Value(std::move(a)));
        CHECK(t->dl_tensor.dtype.code == kDLUInt && t->dl_tensor.dtype.bits == 8);
        t->deleter(t);
    }

    NDArray bl = NDArray::make(DType::Bool, {3});
    std::memset(bl.mutable_bytes(), 1, 3);
    DLManagedTensorVersioned* tb = to_dlpack(Value(std::move(bl)));
    CHECK(tb->dl_tensor.dtype.code == kDLBool && tb->dl_tensor.dtype.bits == 8);
    {
        const Value back = from_dlpack(tb);         // and back: bool, in place
        CHECK(back.nd().dtype == DType::Bool && back.nd().numel() == 3 && back.nd().bytes()[2] == 1);
    }

    const DType cts[3] = {DType::Half, DType::Single, DType::Double};

    for (int k = 0; k < 3; ++k) {
        NDArray c = NDArray::make(cts[k], {2, 3}, Order::RowMajor, true);
        std::memset(c.mutable_bytes(), 0, c.nbytes());
        DLManagedTensorVersioned* t = to_dlpack(Value(std::move(c)));
        CHECK(t->dl_tensor.dtype.code == kDLComplex);
        CHECK(t->dl_tensor.dtype.bits == 2 * 8 * dtype_size(cts[k]));
        const Value back = from_dlpack(t);
        CHECK(back.nd().complex && back.nd().dtype == cts[k] && back.nd().numel() == 6);
    }

    NDArray ci = NDArray::make(DType::Int32, {2}, Order::RowMajor, true);   // complex integers: none in DLPack
    CHECK_THROWS(to_dlpack(Value(std::move(ci))));

    // import of complex double, through the test's own tensor
    std::vector<std::complex<double>> z(4);
    z[3] = std::complex<double>(1.5, -2.5);
    std::vector<std::int64_t> shape = {4};
    g_deleted = 0;
    DLManagedTensorVersioned m = tensor(z.data(), dt(kDLComplex, 128), shape, nullptr);
    {
        const Value v = from_dlpack(&m);
        CHECK(v.nd().complex && v.nd().dtype == DType::Double);
        CHECK(v.nd().bytes() == reinterpret_cast<const std::uint8_t*>(z.data()));
        CHECK(reinterpret_cast<const double*>(v.nd().bytes())[7] == -2.5);
    }
    CHECK(g_deleted == 1);

    // refused, and not taken: lanes, odd widths, no shape, a negative extent, no data, no tensor
    std::vector<std::int32_t> d(4, 1);
    g_deleted = 0;
    m = tensor(d.data(), dt(kDLInt, 32), shape, nullptr);
    m.dl_tensor.dtype.lanes = 4;
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(d.data(), dt(kDLInt, 24), shape, nullptr);
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(d.data(), dt(kDLBool, 1), shape, nullptr);
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(d.data(), dt(kDLInt, 32), shape, nullptr);
    m.dl_tensor.shape = nullptr;
    CHECK_THROWS(from_dlpack(&m));
    std::vector<std::int64_t> neg = {-1};
    m = tensor(d.data(), dt(kDLInt, 32), neg, nullptr);
    CHECK_THROWS(from_dlpack(&m));
    m = tensor(nullptr, dt(kDLInt, 32), shape, nullptr);
    CHECK_THROWS(from_dlpack(&m));
    CHECK(g_deleted == 0);
    CHECK_THROWS(from_dlpack(static_cast<DLManagedTensorVersioned*>(nullptr)));
    CHECK_THROWS(from_dlpack(static_cast<DLManagedTensor*>(nullptr)));

    // an empty tensor with no data is fine
    std::vector<std::int64_t> zero = {0};
    m = tensor(nullptr, dt(kDLFloat, 32), zero, nullptr);
    {
        const Value v = from_dlpack(&m);
        CHECK(v.nd().numel() == 0 && v.nd().dtype == DType::Single);
    }
    CHECK(g_deleted == 1);
}

TEST(dlpack_round_trip_from_file) {
    // an aligned file, mapped: its arrays go out as tensors and come back, never copied
    const Value v = sample();
    const std::string f = out("dlpack.bjd");
    SaveOptions so;
    so.binary.align = 64;
    save(f, v, so);
    LoadOptions lo;
    lo.binary.zero_copy = true;
    DLManagedTensorVersioned* t = nullptr;
    const std::uint8_t* mem = nullptr;
    {
        const Value got = load(f, lo);
        mem = got["f32"].nd().bytes();
        t = to_dlpack(got["f32"]);
    }   // the document is gone; the tensor holds the mapping
    CHECK(t->dl_tensor.data == mem);
    const Value back = from_dlpack(t);
    CHECK(back.nd().bytes() == mem);
    CHECK(back == v["f32"]);
}

// ---- the C interface ----

TEST(dlpack_c_api) {
    const Value v = sample();
    const std::string f = out("dlpack_c.bjd");
    jdai_save_options o;
    jdai_save_options_init(&o);
    CHECK(o.align == 0);
    o.align = 64;
    CHECK(jdai_save_with(f.c_str(), reinterpret_cast<const jdai_value*>(&v), &o) == 0);

    jdai_value* doc = jdai_load_file(f.c_str(), JDAI_AUTO, JDAI_ZERO_COPY);
    CHECK(doc != nullptr);
    const jdai_value* a = jdai_get(doc, "longer_key_name_x");
    const void* mem = jdai_nd_data(a, nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(mem) % 64 == 0);
    DLManagedTensorVersioned* t = jdai_to_dlpack(a);
    CHECK(t && t->dl_tensor.data == mem && t->dl_tensor.dtype.code == kDLInt && t->dl_tensor.dtype.bits == 16);
    jdai_free(doc);
    jdai_value* back = jdai_from_dlpack(t);
    CHECK(back && jdai_nd_data(back, nullptr) == mem);
    jdai_free(back);

    DLManagedTensor* u = jdai_to_dlpack_unversioned(jdai_get(reinterpret_cast<const jdai_value*>(&v), "a"));
    CHECK(u && u->dl_tensor.ndim == 1 && u->dl_tensor.shape[0] == 1000);
    jdai_value* ub = jdai_from_dlpack_unversioned(u);
    CHECK(ub && jdai_size(ub) == 1000);
    jdai_free(ub);

    CHECK(jdai_to_dlpack(jdai_get(reinterpret_cast<const jdai_value*>(&v), "s")) == nullptr);
    CHECK(std::strlen(jdai_last_error()) > 0);
    CHECK(jdai_from_dlpack(nullptr) == nullptr);
}

JDAI_TEST_MAIN

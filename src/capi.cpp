// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file capi.cpp  @brief The C interface (jdi.h) over the C++ library; no exception crosses it */

#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#include "jdi/jdi.h"
#include "jdi/jdi.hpp"

// jdi_value stays an incomplete type: a jdi_value* is a jdi::Value*
namespace {

thread_local std::string g_error;

void fail(const char* what) {
    g_error = what;
}

const jdi::Value* V(const jdi_value* p) {
    if (!p) {
        throw jdi::Error("no value");
    }

    return reinterpret_cast<const jdi::Value*>(p);
}

jdi::Value* M(jdi_value* p) {
    return reinterpret_cast<jdi::Value*>(p);
}

const jdi_value* H(const jdi::Value* v) {
    return reinterpret_cast<const jdi_value*>(v);
}

jdi_value* own(jdi::Value&& v) {
    return reinterpret_cast<jdi_value*>(new jdi::Value(std::move(v)));
}

/** @brief Run f, turning exceptions into the thread's error and the given failure result */
template <typename R, typename F>
R guard(R failed, F f) {
    try {
        g_error.clear();
        return f();
    } catch (const std::exception& e) {
        fail(e.what());
    } catch (...) {
        fail("unknown error");
    }

    return failed;
}

jdi::Format fmt(jdi_format f) {
    switch (f) {
        case JDI_JSON:
            return jdi::Format::JSON;

        case JDI_BJDATA:
            return jdi::Format::BJData;

        case JDI_UBJSON:
            return jdi::Format::UBJSON;

        case JDI_MSGPACK:
            return jdi::Format::MessagePack;

        default:
            return jdi::Format::Auto;
    }
}

jdi::LoadOptions load_options(jdi_format format, int flags) {
    jdi::LoadOptions o;
    o.format = fmt(format);
    o.decode = !(flags & JDI_NO_DECODE);
    o.jdata.order = (flags & JDI_LOAD_COLMAJOR) ? jdi::DecodeOptions::ColMajor : (flags & JDI_LOAD_ROWMAJOR) ? jdi::DecodeOptions::RowMajor
                    : jdi::DecodeOptions::Keep;
    o.json.numeric_arrays = (flags & JDI_NUMERIC_ARRAYS) != 0;
    o.binary.soa_columns = (flags & JDI_SOA_COLUMNS) != 0;
    return o;
}

jdi::SaveOptions save_options(const jdi_save_options* p) {
    jdi_save_options d;
    jdi_save_options_init(&d);
    const jdi_save_options& c = p ? *p : d;
    jdi::SaveOptions o;
    o.format = fmt(c.format);
    o.encode = c.encode != 0;
    o.jdata.compression = c.compression ? c.compression : "";
    o.jdata.level = c.level;
    o.jdata.compress_min = c.compress_min;
    o.jdata.shuffle = c.shuffle;
    o.jdata.keep_order = c.keep_order != 0;
    o.binary.compact = c.compact != 0;
    o.binary.keep_order = c.keep_order != 0;
    o.binary.soa = c.soa == 0 ? jdi::WriteOptions::SoAOff : c.soa == 2 ? jdi::WriteOptions::SoARow : jdi::WriteOptions::SoAColumn;
    o.json.indent = c.indent < 0 ? std::string("\t") : std::string(static_cast<std::size_t>(c.indent), ' ');
    o.json.float_digits = c.float_digits;
    return o;
}

void* copy_out(const void* p, std::size_t n, std::size_t* outn) {
    void* b = std::malloc(n ? n : 1);

    if (!b) {
        throw std::bad_alloc();
    }

    if (n) {
        std::memcpy(b, p, n);
    }

    if (outn) {
        *outn = n;
    }

    return b;
}

} // namespace

extern "C" {

const char* jdi_version(void) {
    return jdi::version();
}

const char* jdi_last_error(void) {
    return g_error.c_str();
}

void jdi_save_options_init(jdi_save_options* o) {
    if (!o) {
        return;
    }

    std::memset(o, 0, sizeof(*o));
    o->format = JDI_AUTO;
    o->encode = 1;
    o->compress_min = 300;
    o->keep_order = 1;
    o->soa = 1;
}

jdi_value* jdi_load_file(const char* path, jdi_format format, int flags) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (!path) {
            throw jdi::Error("no file name");
        }

        return own(jdi::load(path, load_options(format, flags)));
    });
}

jdi_value* jdi_load_buffer(const void* data, size_t n, jdi_format format, int flags) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (!data && n) {
            throw jdi::Error("no data");
        }

        return own(jdi::load_bytes(static_cast<const std::uint8_t*>(data), n, load_options(format, flags)));
    });
}

int jdi_save_file(const char* path, const jdi_value* v, const jdi_save_options* o) {
    return guard<int>(-1, [&]() {
        if (!path || !v) {
            throw jdi::Error("no file name or value");
        }

        jdi::save(path, (*V(v)), save_options(o));
        return 0;
    });
}

void* jdi_save_buffer(const jdi_value* v, const jdi_save_options* o, size_t* n) {
    return guard<void*>(nullptr, [&]() {
        if (!v) {
            throw jdi::Error("no value");
        }

        const std::string b = jdi::save_bytes((*V(v)), save_options(o));
        return copy_out(b.data(), b.size(), n);
    });
}

void jdi_free_buffer(void* p) {
    std::free(p);
}

void jdi_free(jdi_value* v) {
    delete reinterpret_cast<jdi::Value*>(v);
}

jdi_value* jdi_copy(const jdi_value* v) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(v ? jdi::Value((*V(v))) : jdi::Value());
    });
}

jdi_kind jdi_kind_of(const jdi_value* v) {
    return v ? static_cast<jdi_kind>((*V(v)).kind()) : JDI_NULL;
}

size_t jdi_size(const jdi_value* v) {
    return v ? (*V(v)).size() : 0;
}

int jdi_equal(const jdi_value* a, const jdi_value* b) {
    return a && b && (*V(a)) == (*V(b)) ? 1 : 0;
}

int jdi_get_bool(const jdi_value* v) {
    return guard<int>(0, [&]() {
        return v && (*V(v)).as_bool() ? 1 : 0;
    });
}

double jdi_get_double(const jdi_value* v) {
    return guard<double>(0, [&]() {
        return v ? (*V(v)).as_double() : 0.0;
    });
}

int64_t jdi_get_int64(const jdi_value* v) {
    return guard<int64_t>(0, [&]() {
        return v ? (*V(v)).as_int64() : 0;
    });
}

uint64_t jdi_get_uint64(const jdi_value* v) {
    return guard<uint64_t>(0, [&]() {
        return v ? (*V(v)).as_uint64() : 0;
    });
}

jdi_dtype jdi_number_dtype(const jdi_value* v) {
    return v ? static_cast<jdi_dtype>((*V(v)).dtype()) : JDI_DOUBLE;
}

const char* jdi_get_string(const jdi_value* v, size_t* len) {
    return guard<const char*>(nullptr, [&]() {
        if (!v) {
            throw jdi::Error("no value");
        }

        const std::string& s = (*V(v)).str();

        if (len) {
            *len = s.size();
        }

        return s.c_str();
    });
}

const jdi_value* jdi_array_get(const jdi_value* v, size_t i) {
    return guard<const jdi_value*>(nullptr, [&]() {
        if (!v || i >= (*V(v)).array_items().size()) {
            throw jdi::Error("array index out of range");
        }

        return H(&(*V(v)).array_items()[i]);
    });
}

const char* jdi_object_key(const jdi_value* v, size_t i, size_t* len) {
    return guard<const char*>(nullptr, [&]() {
        if (!v || i >= (*V(v)).members().size()) {
            throw jdi::Error("member index out of range");
        }

        const std::string& k = (*V(v)).members()[i].first;

        if (len) {
            *len = k.size();
        }

        return k.c_str();
    });
}

const jdi_value* jdi_object_value(const jdi_value* v, size_t i) {
    return guard<const jdi_value*>(nullptr, [&]() {
        if (!v || i >= (*V(v)).members().size()) {
            throw jdi::Error("member index out of range");
        }

        return H(&(*V(v)).members()[i].second);
    });
}

const jdi_value* jdi_object_find(const jdi_value* v, const char* key) {
    return guard<const jdi_value*>(nullptr, [&]() -> const jdi_value* {
        const jdi::Value* x = v && key ? (*V(v)).find(key) : nullptr;

        if (!x) {
            fail("no such member");
            return nullptr;
        }

        return H(x);
    });
}

jdi_dtype jdi_nd_dtype(const jdi_value* v) {
    return guard<jdi_dtype>(JDI_DOUBLE, [&]() {
        return static_cast<jdi_dtype>(V(v)->nd().dtype);
    });
}

size_t jdi_nd_ndim(const jdi_value* v) {
    return guard<size_t>(0, [&]() {
        return V(v)->nd().dims.size();
    });
}

void jdi_nd_dims(const jdi_value* v, uint64_t* dims) {
    guard<int>(0, [&]() {
        const std::vector<std::uint64_t>& d = V(v)->nd().dims;

        for (std::size_t k = 0; k < d.size(); ++k) {
            dims[k] = d[k];
        }

        return 0;
    });
}

jdi_order jdi_nd_order(const jdi_value* v) {
    return guard<jdi_order>(JDI_ROWMAJOR, [&]() {
        return V(v)->nd().order == jdi::Order::ColMajor ? JDI_COLMAJOR : JDI_ROWMAJOR;
    });
}

int jdi_nd_is_complex(const jdi_value* v) {
    return guard<int>(0, [&]() {
        return V(v)->nd().complex ? 1 : 0;
    });
}

const void* jdi_nd_data(const jdi_value* v, size_t* nbytes) {
    return guard<const void*>(nullptr, [&]() {
        const jdi::NDArray& a = V(v)->nd();

        if (nbytes) {
            *nbytes = a.nbytes();
        }

        return static_cast<const void*>(a.bytes());
    });
}

void* jdi_nd_mutable_data(jdi_value* v) {
    return guard<void*>(nullptr, [&]() {
        if (!v) {
            throw jdi::Error("no value");
        }

        return static_cast<void*>(M(v)->nd_mut().mutable_bytes());
    });
}

uint64_t jdi_ext_type(const jdi_value* v) {
    return guard<uint64_t>(0, [&]() {
        return V(v)->ext().type;
    });
}

const void* jdi_ext_data(const jdi_value* v, size_t* n) {
    return guard<const void*>(nullptr, [&]() {
        const jdi::Extension& e = V(v)->ext();

        if (n) {
            *n = e.bytes.size();
        }

        return static_cast<const void*>(e.bytes.data());
    });
}

int jdi_sparse_info(const jdi_value* v, uint64_t* rows, uint64_t* cols, uint64_t* nnz, int* complex) {
    return guard<int>(0, [&]() {
        jdi::SparseView s;

        if (!v || !jdi::sparse_view((*V(v)), s)) {
            return 0;
        }

        if (rows) {
            *rows = s.rows;
        }

        if (cols) {
            *cols = s.cols;
        }

        if (nnz) {
            *nnz = s.i.size();
        }

        if (complex) {
            *complex = s.complex ? 1 : 0;
        }

        return 1;
    });
}

int jdi_sparse_get(const jdi_value* v, uint64_t* i, uint64_t* j, double* re, double* im) {
    return guard<int>(-1, [&]() {
        jdi::SparseView s;

        if (!v || !jdi::sparse_view((*V(v)), s)) {
            throw jdi::Error("not a sparse array");
        }

        for (std::size_t k = 0; k < s.i.size(); ++k) {
            if (i) {
                i[k] = s.i[k];
            }

            if (j) {
                j[k] = s.j[k];
            }

            if (re) {
                re[k] = s.re[k];
            }

            if (im && s.complex) {
                im[k] = s.im[k];
            }
        }

        return 0;
    });
}

jdi_value* jdi_new_null(void) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value());
    });
}

jdi_value* jdi_new_bool(int b) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value(b != 0));
    });
}

jdi_value* jdi_new_double(double d) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value(d));
    });
}

jdi_value* jdi_new_int64(int64_t i) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value::integer(i, jdi::DType::Int64));
    });
}

jdi_value* jdi_new_uint64(uint64_t u) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value::uinteger(u, jdi::DType::UInt64));
    });
}

jdi_value* jdi_new_number(jdi_dtype t, double d) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (t < JDI_INT8 || t > JDI_BYTE || t == JDI_LOGICAL || t == JDI_CHAR) {
            throw jdi::Error("not a number type");
        }

        return own(jdi::Value::number(static_cast<jdi::DType>(t), d));
    });
}

jdi_value* jdi_new_string(const char* s, size_t len) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value(std::string(s ? s : "", s ? len : 0)));
    });
}

jdi_value* jdi_new_array(void) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value::array());
    });
}

jdi_value* jdi_new_object(void) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value::object());
    });
}

jdi_value* jdi_new_ndarray(jdi_dtype t, size_t ndim, const uint64_t* dims, jdi_order order, int complex, const void* data) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (t < JDI_INT8 || t > JDI_BYTE || (ndim && !dims)) {
            throw jdi::Error("bad array type or dimensions");
        }

        const std::vector<std::uint64_t> d(dims, dims + ndim);
        jdi::NDArray a = jdi::NDArray::make(static_cast<jdi::DType>(t), d, order == JDI_COLMAJOR ? jdi::Order::ColMajor : jdi::Order::RowMajor,
                                            complex != 0);

        if (a.nbytes()) {
            if (data) {
                std::memcpy(a.mutable_bytes(), data, a.nbytes());
            } else {
                std::memset(a.mutable_bytes(), 0, a.nbytes());
            }
        }

        return own(jdi::Value(std::move(a)));
    });
}

int jdi_array_append(jdi_value* arr, jdi_value* item) {
    const int r = guard<int>(-1, [&]() {
        if (!arr || !item || !(*M(arr)).is_array()) {
            throw jdi::Error("not an array, or no item");
        }

        (*M(arr)).push_back(std::move((*M(item))));
        return 0;
    });
    delete reinterpret_cast<jdi::Value*>(item);
    return r;
}

int jdi_object_set(jdi_value* obj, const char* key, jdi_value* item) {
    const int r = guard<int>(-1, [&]() {
        if (!obj || !key || !item || !((*M(obj)).is_object() || (*M(obj)).is_null())) {
            throw jdi::Error("not an object, or no key or item");
        }

        (*M(obj))[key] = std::move((*M(item)));
        return 0;
    });
    delete reinterpret_cast<jdi::Value*>(item);
    return r;
}

int jdi_compress(const char* method, const void* data, size_t n, int level, void** out, size_t* outn) {
    return guard<int>(-1, [&]() {
        if (!method || !out || (!data && n)) {
            throw jdi::Error("bad arguments");
        }

        const jdi::codec::Bytes z = jdi::codec::compress(method, static_cast<const std::uint8_t*>(data), n, level);
        *out = copy_out(z.data(), z.size(), outn);
        return 0;
    });
}

int jdi_decompress(const char* method, const void* data, size_t n, void** out, size_t* outn) {
    return guard<int>(-1, [&]() {
        if (!method || !out || (!data && n)) {
            throw jdi::Error("bad arguments");
        }

        const jdi::codec::Bytes z = jdi::codec::decompress(method, static_cast<const std::uint8_t*>(data), n);
        *out = copy_out(z.data(), z.size(), outn);
        return 0;
    });
}

// ---- shorter forms (the members of JData) ----

jdi_value* jdi_load(const char* path) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (!path) {
            throw jdi::Error("no file name");
        }

        return own(neurojson::jdata::load(path));
    });
}

int jdi_save(const char* path, const jdi_value* v) {
    return jdi_save_with(path, v, nullptr);
}

int jdi_save_with(const char* path, const jdi_value* v, const jdi_save_options* o) {
    return guard<int>(-1, [&]() {
        if (!path) {
            throw jdi::Error("no file name");
        }

        V(v)->save(path, save_options(o));  // as jdata saves: lists stay lists
        return 0;
    });
}

jdi_save_options jdi_save_options_default(void) {
    jdi_save_options o;
    jdi_save_options_init(&o);
    return o;
}

jdi_value* jdi_parse(const char* json) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (!json) {
            throw jdi::Error("no text");
        }

        return own(neurojson::jdata::parse(json));
    });
}

char* jdi_dumps(const jdi_value* v, int indent) {
    return guard<char*>(nullptr, [&]() {
        const std::string t = V(v)->dump(indent);
        char* p = static_cast<char*>(std::malloc(t.size() + 1));

        if (!p) {
            throw std::bad_alloc();
        }

        std::memcpy(p, t.c_str(), t.size() + 1);
        return p;
    });
}

void* jdi_to_bjdata(const jdi_value* v, size_t* n) {
    return guard<void*>(nullptr, [&]() {
        const std::vector<std::uint8_t> b = neurojson::jdata::to_bjdata(*V(v));
        void* p = std::malloc(b.size() ? b.size() : 1);

        if (!p) {
            throw std::bad_alloc();
        }

        if (!b.empty()) {
            std::memcpy(p, b.data(), b.size());
        }

        if (n) {
            *n = b.size();
        }

        return p;
    });
}

jdi_value* jdi_from_bjdata(const void* data, size_t n) {
    return guard<jdi_value*>(nullptr, [&]() {
        if (!data && n) {
            throw jdi::Error("no data");
        }

        const std::uint8_t* p = static_cast<const std::uint8_t*>(data);
        return own(neurojson::jdata::from_bjdata(std::vector<std::uint8_t>(p, p + n)));
    });
}

const jdi_value* jdi_get(const jdi_value* v, const char* key_or_path) {
    return guard<const jdi_value*>(nullptr, [&]() -> const jdi_value* {
        if (!key_or_path) {
            throw jdi::Error("no key");
        }

        const jdi::Value& x = *V(v);

        if (key_or_path[0] == '$' || key_or_path[0] == '/') {
            return H(&x.at_path(key_or_path));
        }

        return H(&x.at(key_or_path));
    });
}

jdi_value* jdi_new_text(const char* s) {
    return guard<jdi_value*>(nullptr, [&]() {
        return own(jdi::Value(s ? s : ""));
    });
}

jdi_value* jdi_new_vector(jdi_dtype t, size_t n, const void* data) {
    const uint64_t dims[1] = {n};
    return jdi_new_ndarray(t, 1, dims, JDI_ROWMAJOR, 0, data);
}

jdi_value* jdi_new_matrix(jdi_dtype t, size_t rows, size_t cols, const void* data) {
    const uint64_t dims[2] = {rows, cols};
    return jdi_new_ndarray(t, 2, dims, JDI_ROWMAJOR, 0, data);
}

} // extern "C"

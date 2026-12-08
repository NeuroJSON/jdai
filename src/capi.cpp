// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file capi.cpp  @brief The C interface (jdai.h) over the C++ library; no exception crosses it */

#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#include "jdai/jdai.h"
#include "jdai/jdai.hpp"
#include "jdai/dlpack.hpp"

// jdai_value stays an incomplete type: a jdai_value* is a jdai::Value*
namespace {

thread_local std::string g_error;

void fail(const char* what) {
    g_error = what;
}

const jdai::Value* V(const jdai_value* p) {
    if (!p) {
        throw jdai::Error("no value");
    }

    return reinterpret_cast<const jdai::Value*>(p);
}

jdai::Value* M(jdai_value* p) {
    return reinterpret_cast<jdai::Value*>(p);
}

const jdai_value* H(const jdai::Value* v) {
    return reinterpret_cast<const jdai_value*>(v);
}

jdai_value* own(jdai::Value&& v) {
    return reinterpret_cast<jdai_value*>(new jdai::Value(std::move(v)));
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

jdai::Format fmt(jdai_format f) {
    switch (f) {
        case JDAI_JSON:
            return jdai::Format::JSON;

        case JDAI_BJDATA:
            return jdai::Format::BJData;

        case JDAI_UBJSON:
            return jdai::Format::UBJSON;

        case JDAI_MSGPACK:
            return jdai::Format::MessagePack;

        default:
            return jdai::Format::Auto;
    }
}

jdai::LoadOptions load_options(jdai_format format, int flags) {
    jdai::LoadOptions o;
    o.format = fmt(format);
    o.decode = !(flags & JDAI_NO_DECODE);
    o.jdata.order = (flags & JDAI_LOAD_COLMAJOR) ? jdai::DecodeOptions::ColMajor : (flags & JDAI_LOAD_ROWMAJOR) ? jdai::DecodeOptions::RowMajor
                    : jdai::DecodeOptions::Keep;
    o.json.numeric_arrays = (flags & JDAI_NUMERIC_ARRAYS) != 0;
    o.binary.soa_columns = (flags & JDAI_SOA_COLUMNS) != 0;
    o.binary.zero_copy = (flags & JDAI_ZERO_COPY) != 0;
    return o;
}

jdai::SaveOptions save_options(const jdai_save_options* p) {
    jdai_save_options d;
    jdai_save_options_init(&d);
    const jdai_save_options& c = p ? *p : d;
    jdai::SaveOptions o;
    o.format = fmt(c.format);
    o.encode = c.encode != 0;
    o.jdata.compression = c.compression ? c.compression : "";
    o.jdata.level = c.level;
    o.jdata.compress_min = c.compress_min;
    o.jdata.shuffle = c.shuffle;
    o.jdata.keep_order = c.keep_order != 0;
    o.binary.compact = c.compact != 0;
    o.binary.keep_order = c.keep_order != 0;
    o.binary.soa = c.soa == 0 ? jdai::WriteOptions::SoAOff : c.soa == 2 ? jdai::WriteOptions::SoARow : jdai::WriteOptions::SoAColumn;
    o.json.indent = c.indent < 0 ? std::string("\t") : std::string(static_cast<std::size_t>(c.indent), ' ');
    o.json.float_digits = c.float_digits;
    o.binary.align = c.align > 0 ? static_cast<std::size_t>(c.align) : 0;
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

    const char* jdai_version(void) {
        return jdai::version();
    }

    const char* jdai_last_error(void) {
        return g_error.c_str();
    }

    void jdai_save_options_init(jdai_save_options* o) {
        if (!o) {
            return;
        }

        std::memset(o, 0, sizeof(*o));
        o->format = JDAI_AUTO;
        o->encode = 1;
        o->compress_min = 300;
        o->keep_order = 1;
        o->soa = 1;
    }

    jdai_value* jdai_load_file(const char* path, jdai_format format, int flags) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (!path) {
                throw jdai::Error("no file name");
            }

            return own(jdai::load(path, load_options(format, flags)));
        });
    }

    jdai_value* jdai_load_buffer(const void* data, size_t n, jdai_format format, int flags) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (!data && n) {
                throw jdai::Error("no data");
            }

            return own(jdai::load_bytes(static_cast<const std::uint8_t*>(data), n, load_options(format, flags)));
        });
    }

    int jdai_save_file(const char* path, const jdai_value* v, const jdai_save_options* o) {
        return guard<int>(-1, [&]() {
            if (!path || !v) {
                throw jdai::Error("no file name or value");
            }

            jdai::save(path, (*V(v)), save_options(o));
            return 0;
        });
    }

    void* jdai_save_buffer(const jdai_value* v, const jdai_save_options* o, size_t* n) {
        return guard<void*>(nullptr, [&]() {
            if (!v) {
                throw jdai::Error("no value");
            }

            const std::string b = jdai::save_bytes((*V(v)), save_options(o));
            return copy_out(b.data(), b.size(), n);
        });
    }

    void jdai_free_buffer(void* p) {
        std::free(p);
    }

    void jdai_free(jdai_value* v) {
        delete reinterpret_cast<jdai::Value*>(v);
    }

    jdai_value* jdai_copy(const jdai_value* v) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(v ? jdai::Value((*V(v))) : jdai::Value());
        });
    }

    jdai_kind jdai_kind_of(const jdai_value* v) {
        return v ? static_cast<jdai_kind>((*V(v)).kind()) : JDAI_NULL;
    }

    size_t jdai_size(const jdai_value* v) {
        return v ? (*V(v)).size() : 0;
    }

    int jdai_equal(const jdai_value* a, const jdai_value* b) {
        return a && b && (*V(a)) == (*V(b)) ? 1 : 0;
    }

    int jdai_get_bool(const jdai_value* v) {
        return guard<int>(0, [&]() {
            return v && (*V(v)).as_bool() ? 1 : 0;
        });
    }

    double jdai_get_double(const jdai_value* v) {
        return guard<double>(0, [&]() {
            return v ? (*V(v)).as_double() : 0.0;
        });
    }

    int64_t jdai_get_int64(const jdai_value* v) {
        return guard<int64_t>(0, [&]() {
            return v ? (*V(v)).as_int64() : 0;
        });
    }

    uint64_t jdai_get_uint64(const jdai_value* v) {
        return guard<uint64_t>(0, [&]() {
            return v ? (*V(v)).as_uint64() : 0;
        });
    }

    jdai_dtype jdai_number_dtype(const jdai_value* v) {
        return v ? static_cast<jdai_dtype>((*V(v)).dtype()) : JDAI_DOUBLE;
    }

    const char* jdai_get_string(const jdai_value* v, size_t* len) {
        return guard<const char*>(nullptr, [&]() {
            if (!v) {
                throw jdai::Error("no value");
            }

            const std::string& s = (*V(v)).str();

            if (len) {
                *len = s.size();
            }

            return s.c_str();
        });
    }

    const jdai_value* jdai_array_get(const jdai_value* v, size_t i) {
        return guard<const jdai_value*>(nullptr, [&]() {
            if (!v || i >= (*V(v)).array_items().size()) {
                throw jdai::Error("array index out of range");
            }

            return H(&(*V(v)).array_items()[i]);
        });
    }

    const char* jdai_object_key(const jdai_value* v, size_t i, size_t* len) {
        return guard<const char*>(nullptr, [&]() {
            if (!v || i >= (*V(v)).members().size()) {
                throw jdai::Error("member index out of range");
            }

            const std::string& k = (*V(v)).members()[i].first;

            if (len) {
                *len = k.size();
            }

            return k.c_str();
        });
    }

    const jdai_value* jdai_object_value(const jdai_value* v, size_t i) {
        return guard<const jdai_value*>(nullptr, [&]() {
            if (!v || i >= (*V(v)).members().size()) {
                throw jdai::Error("member index out of range");
            }

            return H(&(*V(v)).members()[i].second);
        });
    }

    const jdai_value* jdai_object_find(const jdai_value* v, const char* key) {
        return guard<const jdai_value*>(nullptr, [&]() -> const jdai_value* {
            const jdai::Value* x = v && key ? (*V(v)).find(key) : nullptr;

            if (!x) {
                fail("no such member");
                return nullptr;
            }

            return H(x);
        });
    }

    jdai_dtype jdai_nd_dtype(const jdai_value* v) {
        return guard<jdai_dtype>(JDAI_DOUBLE, [&]() {
            return static_cast<jdai_dtype>(V(v)->nd().dtype);
        });
    }

    size_t jdai_nd_ndim(const jdai_value* v) {
        return guard<size_t>(0, [&]() {
            return V(v)->nd().dims.size();
        });
    }

    void jdai_nd_dims(const jdai_value* v, uint64_t* dims) {
        guard<int>(0, [&]() {
            const std::vector<std::uint64_t>& d = V(v)->nd().dims;

            for (std::size_t k = 0; k < d.size(); ++k) {
                dims[k] = d[k];
            }

            return 0;
        });
    }

    jdai_order jdai_nd_order(const jdai_value* v) {
        return guard<jdai_order>(JDAI_ROWMAJOR, [&]() {
            return V(v)->nd().order == jdai::Order::ColMajor ? JDAI_COLMAJOR : JDAI_ROWMAJOR;
        });
    }

    int jdai_nd_is_complex(const jdai_value* v) {
        return guard<int>(0, [&]() {
            return V(v)->nd().complex ? 1 : 0;
        });
    }

    const void* jdai_nd_data(const jdai_value* v, size_t* nbytes) {
        return guard<const void*>(nullptr, [&]() {
            const jdai::NDArray& a = V(v)->nd();

            if (nbytes) {
                *nbytes = a.nbytes();
            }

            return static_cast<const void*>(a.bytes());
        });
    }

    void* jdai_nd_mutable_data(jdai_value* v) {
        return guard<void*>(nullptr, [&]() {
            if (!v) {
                throw jdai::Error("no value");
            }

            return static_cast<void*>(M(v)->nd_mut().mutable_bytes());
        });
    }

    uint64_t jdai_ext_type(const jdai_value* v) {
        return guard<uint64_t>(0, [&]() {
            return V(v)->ext().type;
        });
    }

    const void* jdai_ext_data(const jdai_value* v, size_t* n) {
        return guard<const void*>(nullptr, [&]() {
            const jdai::Extension& e = V(v)->ext();

            if (n) {
                *n = e.bytes.size();
            }

            return static_cast<const void*>(e.bytes.data());
        });
    }

    int jdai_sparse_info(const jdai_value* v, uint64_t* rows, uint64_t* cols, uint64_t* nnz, int* complex) {
        return guard<int>(0, [&]() {
            jdai::SparseView s;

            if (!v || !jdai::sparse_view((*V(v)), s)) {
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

    int jdai_sparse_get(const jdai_value* v, uint64_t* i, uint64_t* j, double* re, double* im) {
        return guard<int>(-1, [&]() {
            jdai::SparseView s;

            if (!v || !jdai::sparse_view((*V(v)), s)) {
                throw jdai::Error("not a sparse array");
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

    jdai_value* jdai_new_null(void) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value());
        });
    }

    jdai_value* jdai_new_bool(int b) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value(b != 0));
        });
    }

    jdai_value* jdai_new_double(double d) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value(d));
        });
    }

    jdai_value* jdai_new_int64(int64_t i) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value::integer(i, jdai::DType::Int64));
        });
    }

    jdai_value* jdai_new_uint64(uint64_t u) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value::uinteger(u, jdai::DType::UInt64));
        });
    }

    jdai_value* jdai_new_number(jdai_dtype t, double d) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (t < JDAI_INT8 || t > JDAI_BYTE || t == JDAI_LOGICAL || t == JDAI_CHAR) {
                throw jdai::Error("not a number type");
            }

            return own(jdai::Value::number(static_cast<jdai::DType>(t), d));
        });
    }

    jdai_value* jdai_new_string(const char* s, size_t len) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value(std::string(s ? s : "", s ? len : 0)));
        });
    }

    jdai_value* jdai_new_array(void) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value::array());
        });
    }

    jdai_value* jdai_new_object(void) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value::object());
        });
    }

    jdai_value* jdai_new_ndarray(jdai_dtype t, size_t ndim, const uint64_t* dims, jdai_order order, int complex, const void* data) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (t < JDAI_INT8 || t > JDAI_BYTE || (ndim && !dims)) {
                throw jdai::Error("bad array type or dimensions");
            }

            const std::vector<std::uint64_t> d(dims, dims + ndim);
            jdai::NDArray a = jdai::NDArray::make(static_cast<jdai::DType>(t), d, order == JDAI_COLMAJOR ? jdai::Order::ColMajor : jdai::Order::RowMajor,
                                                  complex != 0);

            if (a.nbytes()) {
                if (data) {
                    std::memcpy(a.mutable_bytes(), data, a.nbytes());
                } else {
                    std::memset(a.mutable_bytes(), 0, a.nbytes());
                }
            }

            return own(jdai::Value(std::move(a)));
        });
    }

    int jdai_array_append(jdai_value* arr, jdai_value* item) {
        const int r = guard<int>(-1, [&]() {
            if (!arr || !item || !(*M(arr)).is_array()) {
                throw jdai::Error("not an array, or no item");
            }

            (*M(arr)).push_back(std::move((*M(item))));
            return 0;
        });
        delete reinterpret_cast<jdai::Value*>(item);
        return r;
    }

    int jdai_object_set(jdai_value* obj, const char* key, jdai_value* item) {
        const int r = guard<int>(-1, [&]() {
            if (!obj || !key || !item || !((*M(obj)).is_object() || (*M(obj)).is_null())) {
                throw jdai::Error("not an object, or no key or item");
            }

            (*M(obj))[key] = std::move((*M(item)));
            return 0;
        });
        delete reinterpret_cast<jdai::Value*>(item);
        return r;
    }

    int jdai_compress(const char* method, const void* data, size_t n, int level, void** out, size_t* outn) {
        return guard<int>(-1, [&]() {
            if (!method || !out || (!data && n)) {
                throw jdai::Error("bad arguments");
            }

            const jdai::codec::Bytes z = jdai::codec::compress(method, static_cast<const std::uint8_t*>(data), n, level);
            *out = copy_out(z.data(), z.size(), outn);
            return 0;
        });
    }

    int jdai_decompress(const char* method, const void* data, size_t n, void** out, size_t* outn) {
        return guard<int>(-1, [&]() {
            if (!method || !out || (!data && n)) {
                throw jdai::Error("bad arguments");
            }

            const jdai::codec::Bytes z = jdai::codec::decompress(method, static_cast<const std::uint8_t*>(data), n);
            *out = copy_out(z.data(), z.size(), outn);
            return 0;
        });
    }

    // ---- shorter forms (the members of JData) ----

    jdai_value* jdai_load(const char* path) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (!path) {
                throw jdai::Error("no file name");
            }

            return own(neurojson::jdata::load(path));
        });
    }

    int jdai_save(const char* path, const jdai_value* v) {
        return jdai_save_with(path, v, nullptr);
    }

    int jdai_save_with(const char* path, const jdai_value* v, const jdai_save_options* o) {
        return guard<int>(-1, [&]() {
            if (!path) {
                throw jdai::Error("no file name");
            }

            V(v)->save(path, save_options(o));  // as jdata saves: lists stay lists
            return 0;
        });
    }

    jdai_save_options jdai_save_options_default(void) {
        jdai_save_options o;
        jdai_save_options_init(&o);
        return o;
    }

    jdai_value* jdai_parse(const char* json) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (!json) {
                throw jdai::Error("no text");
            }

            return own(neurojson::jdata::parse(json));
        });
    }

    char* jdai_dumps(const jdai_value* v, int indent) {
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

    void* jdai_to_bjdata(const jdai_value* v, size_t* n) {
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

    jdai_value* jdai_from_bjdata(const void* data, size_t n) {
        return guard<jdai_value*>(nullptr, [&]() {
            if (!data && n) {
                throw jdai::Error("no data");
            }

            const std::uint8_t* p = static_cast<const std::uint8_t*>(data);
            return own(neurojson::jdata::from_bjdata(std::vector<std::uint8_t>(p, p + n)));
        });
    }

    const jdai_value* jdai_get(const jdai_value* v, const char* key_or_path) {
        return guard<const jdai_value*>(nullptr, [&]() -> const jdai_value* {
            if (!key_or_path) {
                throw jdai::Error("no key");
            }

            const jdai::Value& x = *V(v);

            if (key_or_path[0] == '$' || key_or_path[0] == '/') {
                return H(&x.at_path(key_or_path));
            }

            return H(&x.at(key_or_path));
        });
    }

    jdai_value* jdai_new_text(const char* s) {
        return guard<jdai_value*>(nullptr, [&]() {
            return own(jdai::Value(s ? s : ""));
        });
    }

    jdai_value* jdai_new_vector(jdai_dtype t, size_t n, const void* data) {
        const uint64_t dims[1] = {n};
        return jdai_new_ndarray(t, 1, dims, JDAI_ROWMAJOR, 0, data);
    }

    jdai_value* jdai_new_matrix(jdai_dtype t, size_t rows, size_t cols, const void* data) {
        const uint64_t dims[2] = {rows, cols};
        return jdai_new_ndarray(t, 2, dims, JDAI_ROWMAJOR, 0, data);
    }

} // extern "C"

// ---- DLPack ----

DLManagedTensorVersioned* jdai_to_dlpack(const jdai_value* v) {
    return guard<DLManagedTensorVersioned*>(nullptr, [&]() {
        return jdai::to_dlpack(*V(v));
    });
}

jdai_value* jdai_from_dlpack(DLManagedTensorVersioned* t) {
    return guard<jdai_value*>(nullptr, [&]() {
        return own(jdai::from_dlpack(t));
    });
}

DLManagedTensor* jdai_to_dlpack_unversioned(const jdai_value* v) {
    return guard<DLManagedTensor*>(nullptr, [&]() {
        return jdai::to_dlpack_unversioned(*V(v));
    });
}

jdai_value* jdai_from_dlpack_unversioned(DLManagedTensor* t) {
    return guard<jdai_value*>(nullptr, [&]() {
        return own(jdai::from_dlpack(t));
    });
}

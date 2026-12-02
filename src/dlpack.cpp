// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
/** \file dlpack.cpp  @brief N-D arrays to and from DLPack tensors, sharing their memory */
#include "jdai/dlpack.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace jdai {

namespace {

// ---- element types ----

DLDataType dl_type(const NDArray& a) {
    DLDataType t;
    t.lanes = 1;
    t.bits = static_cast<std::uint8_t>(8 * dtype_size(a.dtype));

    if (a.complex) {
        if (a.dtype != DType::Half && a.dtype != DType::Single && a.dtype != DType::Double) {
            throw Error(std::string("dlpack: complex ") + dtype_name(a.dtype) + " arrays have no DLPack type");
        }

        t.code = kDLComplex;
        t.bits = static_cast<std::uint8_t>(t.bits * 2);
        return t;
    }

    switch (a.dtype) {
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            t.code = kDLInt;
            break;

        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Char:
        case DType::Byte:
            t.code = kDLUInt;
            break;

        case DType::Half:
        case DType::Single:
        case DType::Double:
            t.code = kDLFloat;
            break;

        case DType::Bool:
            t.code = kDLBool;
            break;
    }

    return t;
}

/** @brief jdai's type of a DLPack type; false when it has none */
bool jdai_type(DLDataType t, DType& d, bool& complex) {
    complex = false;

    if (t.lanes != 1) {
        return false;
    }

    switch (t.code) {
        case kDLInt:
            d = t.bits == 8 ? DType::Int8 : t.bits == 16 ? DType::Int16 : t.bits == 32 ? DType::Int32 : DType::Int64;
            return t.bits == 8 || t.bits == 16 || t.bits == 32 || t.bits == 64;

        case kDLUInt:
            d = t.bits == 8 ? DType::UInt8 : t.bits == 16 ? DType::UInt16 : t.bits == 32 ? DType::UInt32 : DType::UInt64;
            return t.bits == 8 || t.bits == 16 || t.bits == 32 || t.bits == 64;

        case kDLFloat:
            d = t.bits == 16 ? DType::Half : t.bits == 32 ? DType::Single : DType::Double;
            return t.bits == 16 || t.bits == 32 || t.bits == 64;

        case kDLBool:
            d = DType::Bool;
            return t.bits == 8;

        case kDLComplex:
            complex = true;
            d = t.bits == 32 ? DType::Half : t.bits == 64 ? DType::Single : DType::Double;
            return t.bits == 32 || t.bits == 64 || t.bits == 128;

        default:
            return false;
    }
}

// ---- export ----

/** @brief What a tensor made by to_dlpack holds: the array (its buffer's owner keeps the memory
 *  alive), its shape and strides */
template <typename Managed>
struct Exported {
    Managed m;
    NDArray a;
    std::vector<std::int64_t> shape, strides;

    static void release(Managed* self) {
        delete static_cast<Exported*>(self->manager_ctx);
    }
};

/** @brief The array to export: v's, or a copy when its memory is not aligned to its elements */
NDArray exportable(const Value& v) {
    if (!v.is_ndarray()) {
        throw Error("dlpack: only N-D arrays can be exported as DLPack tensors");
    }

    NDArray a = v.nd();
    (void)dl_type(a);                       // throws for complex integers
    const std::size_t es = dtype_size(a.dtype);

    if (a.nbytes() && reinterpret_cast<std::uintptr_t>(a.bytes()) % es) {
        Buffer b = allocate_bytes(a.nbytes());
        std::memcpy(b.data, a.bytes(), a.nbytes());
        a.buf = b;
    }

    return a;
}

template <typename Managed>
Exported<Managed>* make_export(const Value& v) {
    std::unique_ptr<Exported<Managed> > e(new Exported<Managed>());
    e->a = exportable(v);
    const NDArray& a = e->a;
    const std::size_t nd = a.dims.size();
    e->shape.resize(nd);
    e->strides.resize(nd);
    std::int64_t s = 1;

    for (std::size_t k = 0; k < nd; ++k) {
        e->shape[k] = static_cast<std::int64_t>(a.dims[k]);
    }

    if (a.order == Order::ColMajor) {
        for (std::size_t k = 0; k < nd; ++k) {
            e->strides[k] = s;
            s *= e->shape[k];
        }
    } else {
        for (std::size_t k = nd; k-- > 0;) {
            e->strides[k] = s;
            s *= e->shape[k];
        }
    }

    static std::uint8_t none[64];           // an empty array's address (never read)
    DLTensor& t = e->m.dl_tensor;
    t.data = a.bytes() ? const_cast<std::uint8_t*>(a.bytes()) : none;
    t.device.device_type = kDLCPU;
    t.device.device_id = 0;
    t.ndim = static_cast<std::int32_t>(nd);
    t.dtype = dl_type(a);
    t.shape = e->shape.data();
    t.strides = e->strides.data();
    t.byte_offset = 0;
    e->m.manager_ctx = e.get();
    e->m.deleter = &Exported<Managed>::release;
    return e.release();
}

// ---- import ----

/** @brief An N-D array over t's memory (its owner not yet set), or for other strides a row-major
 *  copy (copied set) */
NDArray import(const DLTensor& t, bool& copied) {
    copied = false;

    if (t.device.device_type != kDLCPU && t.device.device_type != kDLCUDAHost && t.device.device_type != kDLROCMHost) {
        throw Error("dlpack: the tensor is not in host memory (device type " + std::to_string(static_cast<int>(t.device.device_type)) + ")");
    }

    NDArray a;

    if (!jdai_type(t.dtype, a.dtype, a.complex)) {
        throw Error("dlpack: jdai has no element type for DLPack type code " + std::to_string(static_cast<int>(t.dtype.code)) +
                    ", " + std::to_string(static_cast<int>(t.dtype.bits)) + " bits, " + std::to_string(static_cast<int>(t.dtype.lanes)) + " lanes");
    }

    if (t.ndim < 0 || (t.ndim > 0 && !t.shape)) {
        throw Error("dlpack: the tensor has no shape");
    }

    const std::size_t nd = static_cast<std::size_t>(t.ndim);

    for (std::size_t k = 0; k < nd; ++k) {
        if (t.shape[k] < 0) {
            throw Error("dlpack: the tensor has a negative dimension");
        }

        a.dims.push_back(static_cast<std::uint64_t>(t.shape[k]));
    }

    if (a.dims.empty()) {
        a.dims.push_back(1);                // a 0-D tensor: one element
    }

    const std::size_t es = a.elem_size();
    const std::uint64_t n = a.numel();
    std::uint8_t* p = static_cast<std::uint8_t*>(t.data) + t.byte_offset;

    if (n && !t.data) {
        throw Error("dlpack: the tensor has no data");
    }

    // the layout: compact row-major (no strides, or C strides), compact column-major, or other
    bool rowmajor = true, colmajor = true;

    if (t.strides && n > 1) {
        std::int64_t s = 1;

        for (std::size_t k = nd; k-- > 0;) {
            if (t.shape[k] != 1 && t.strides[k] != s) {
                rowmajor = false;
            }

            s *= t.shape[k];
        }

        s = 1;

        for (std::size_t k = 0; k < nd; ++k) {
            if (t.shape[k] != 1 && t.strides[k] != s) {
                colmajor = false;
            }

            s *= t.shape[k];
        }
    } else {
        colmajor = nd < 2;
    }

    a.order = rowmajor || !colmajor ? Order::RowMajor : Order::ColMajor;

    if (rowmajor || colmajor) {
        a.buf.data = p;
        a.buf.size = static_cast<std::size_t>(n) * es;
        return a;                           // the owner is set by the caller
    }

    // strided: copied, element by element in row-major order
    Buffer b = allocate_bytes(static_cast<std::size_t>(n) * es);
    std::vector<std::uint64_t> idx(nd, 0);

    for (std::uint64_t k = 0; k < n; ++k) {
        std::int64_t off = 0;

        for (std::size_t d = 0; d < nd; ++d) {
            off += static_cast<std::int64_t>(idx[d]) * t.strides[d];
        }

        std::memcpy(b.data + static_cast<std::size_t>(k) * es, p + off * static_cast<std::int64_t>(es), es);

        for (std::size_t d = nd; d-- > 0;) {
            if (++idx[d] < a.dims[d]) {
                break;
            }

            idx[d] = 0;
        }
    }

    a.buf = b;
    copied = true;
    return a;
}

template <typename Managed>
void call_deleter(void* q) {
    Managed* m = static_cast<Managed*>(q);

    if (m->deleter) {
        m->deleter(m);
    }
}

template <typename Managed>
Value take(Managed* m, const DLTensor& t) {
    bool copied = false;
    NDArray a = import(t, copied);          // throws before anything is taken

    if (copied) {
        call_deleter<Managed>(m);
    } else {
        a.buf.owner = std::shared_ptr<void>(static_cast<void*>(m), &call_deleter<Managed>);
    }

    return Value(std::move(a));
}

} // namespace

DLManagedTensorVersioned* to_dlpack(const Value& v) {
    Exported<DLManagedTensorVersioned>* e = make_export<DLManagedTensorVersioned>(v);
    e->m.version.major = DLPACK_MAJOR_VERSION;
    e->m.version.minor = DLPACK_MINOR_VERSION;
    e->m.flags = 0;
    return &e->m;
}

DLManagedTensor* to_dlpack_unversioned(const Value& v) {
    return &make_export<DLManagedTensor>(v)->m;
}

Value from_dlpack(DLManagedTensorVersioned* t) {
    if (!t) {
        throw Error("dlpack: no tensor");
    }

    if (t->version.major != DLPACK_MAJOR_VERSION) {
        throw Error("dlpack: the tensor's DLPack version " + std::to_string(t->version.major) + "." + std::to_string(t->version.minor) +
                    " is not 1.x");
    }

    return take(t, t->dl_tensor);
}

Value from_dlpack(DLManagedTensor* t) {
    if (!t) {
        throw Error("dlpack: no tensor");
    }

    return take(t, t->dl_tensor);
}

} // namespace jdai

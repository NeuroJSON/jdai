// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
/**
 * \file    dlpack.hpp
 * @brief   N-D arrays to and from DLPack tensors (https://dmlc.github.io/dlpack), with no copy: the
 *          exchange format of numpy, PyTorch, JAX, CuPy, TensorFlow and others
 *
 * to_dlpack() hands an N-D array's memory to another library: the tensor's deleter keeps that memory
 * alive (after the Value is gone too), and the consumer calls it when done. from_dlpack() takes a
 * tensor from another library and makes an N-D array over its memory; the deleter runs when the
 * last copy of the Value lets go of it. Arrays loaded from a mapped file with
 * ReadOptions::zero_copy point into the file, so a file saved with WriteOptions::align gives
 * aligned tensors with no copy anywhere.
 *
 * Element types: integers, half/single/double, booleans (kDLBool, 8 bits), complex single/double
 * (kDLComplex 64/128); char and byte arrays become kDLUInt 8. Only CPU (and pinned host) memory.
 */
#pragma once
#include <dlpack/dlpack.h>
#include "jdai/value.hpp"

namespace jdai {

/** @brief An N-D array as a DLPack 1.x tensor (DLManagedTensorVersioned), sharing its memory.
 *  The strides are explicit (column-major arrays keep their layout). The memory is copied only
 *  when its address is not a multiple of the element size (an unaligned view of a file).
 *  The caller owns the result: call its deleter (or pass it to a consumer that will). Throws
 *  jdai::Error when v is not an N-D array or its type has no DLPack form */
DLManagedTensorVersioned* to_dlpack(const Value& v);

/** @brief The same as a DLPack 0.x tensor (DLManagedTensor), for consumers of the older ABI */
DLManagedTensor* to_dlpack_unversioned(const Value& v);

/**
 * @brief An N-D array over a DLPack tensor's memory, taking ownership of t: its deleter runs when
 *        the array (and every copy of it) is released. Row-major and column-major tensors are used
 *        in place; other strides are copied into a row-major array (the deleter then runs at once).
 *        A 0-D tensor becomes a one-element vector. When it throws (another device, a type jdai
 *        does not have, a newer major version), t is not taken: the caller still owns it.
 *        A read-only tensor (DLPACK_FLAG_BITMASK_READ_ONLY) is used in place too: do not write to
 *        the array's memory then.
 */
Value from_dlpack(DLManagedTensorVersioned* t);

/** @brief The same for a DLPack 0.x tensor (DLManagedTensor) */
Value from_dlpack(DLManagedTensor* t);

} // namespace jdai

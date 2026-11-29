/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/** \file capi_struct.c  @brief JData, the C interface as one struct (jdai.h); C, because in C++ the
 *  name jdai is a namespace and JData is declared for C code only */

#include "jdai/jdai.h"

static jdai_dtype value_dtype(const jdai_value* v) {
    return jdai_kind_of(v) == JDAI_NDARRAY ? jdai_nd_dtype(v) : jdai_number_dtype(v);
}

const jdai_api JData = {
    /* the library */
    jdai_version,
    jdai_last_error,

    /* files, text and bytes */
    jdai_load,
    jdai_save,
    jdai_save_with,
    jdai_save_options_default,
    jdai_load_file,
    jdai_parse,
    jdai_dumps,
    jdai_to_bjdata,
    jdai_from_bjdata,
    jdai_load_buffer,
    jdai_save_buffer,
    jdai_free_buffer,

    /* values */
    jdai_free,
    jdai_copy,
    jdai_equal,
    jdai_kind_of,
    jdai_size,

    /* reading */
    jdai_get,
    jdai_array_get,
    jdai_object_key,
    jdai_object_value,
    jdai_get_double,
    jdai_get_int64,
    jdai_get_uint64,
    jdai_get_bool,
    jdai_get_string,
    value_dtype,
    jdai_nd_ndim,
    jdai_nd_dims,
    jdai_nd_order,
    jdai_nd_data,

    /* building */
    jdai_new_null,
    jdai_new_bool,
    jdai_new_double,
    jdai_new_int64,
    jdai_new_uint64,
    jdai_new_number,
    jdai_new_text,
    jdai_new_object,
    jdai_new_array,
    jdai_new_vector,
    jdai_new_matrix,
    jdai_new_ndarray,
    jdai_object_set,
    jdai_array_append,
    jdai_nd_mutable_data,

    /* codecs */
    jdai_compress,
    jdai_decompress,
};

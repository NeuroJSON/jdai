/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/** \file capi_struct.c  @brief JData, the C interface as one struct (jdi.h); C, because in C++ the
 *  name jdi is a namespace and JData is declared for C code only */

#include "jdi/jdi.h"

static jdi_dtype value_dtype(const jdi_value* v) {
    return jdi_kind_of(v) == JDI_NDARRAY ? jdi_nd_dtype(v) : jdi_number_dtype(v);
}

const jdi_api JData = {
    /* the library */
    jdi_version,
    jdi_last_error,

    /* files, text and bytes */
    jdi_load,
    jdi_save,
    jdi_save_with,
    jdi_save_options_default,
    jdi_load_file,
    jdi_parse,
    jdi_dumps,
    jdi_to_bjdata,
    jdi_from_bjdata,
    jdi_load_buffer,
    jdi_save_buffer,
    jdi_free_buffer,

    /* values */
    jdi_free,
    jdi_copy,
    jdi_equal,
    jdi_kind_of,
    jdi_size,

    /* reading */
    jdi_get,
    jdi_array_get,
    jdi_object_key,
    jdi_object_value,
    jdi_get_double,
    jdi_get_int64,
    jdi_get_uint64,
    jdi_get_bool,
    jdi_get_string,
    value_dtype,
    jdi_nd_ndim,
    jdi_nd_dims,
    jdi_nd_order,
    jdi_nd_data,

    /* building */
    jdi_new_null,
    jdi_new_bool,
    jdi_new_double,
    jdi_new_int64,
    jdi_new_uint64,
    jdi_new_number,
    jdi_new_text,
    jdi_new_object,
    jdi_new_array,
    jdi_new_vector,
    jdi_new_matrix,
    jdi_new_ndarray,
    jdi_object_set,
    jdi_array_append,
    jdi_nd_mutable_data,

    /* codecs */
    jdi_compress,
    jdi_decompress,
};

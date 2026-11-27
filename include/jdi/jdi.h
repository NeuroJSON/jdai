/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/**
 * \file    jdi.h
 * @brief   jdi's C interface: load, inspect, build and save JSON / BJData / UBJSON / MessagePack
 *          data, with JData annotations decoded and encoded
 *
 * Ownership: functions named jdi_load_*, jdi_new_* return values the caller owns and releases
 * with jdi_free. Accessors (jdi_array_get, jdi_object_value, jdi_object_find) return borrowed,
 * read-only values that stay valid until their owner is freed or changed. jdi_array_append and
 * jdi_object_set take ownership of the item they are given (also when they fail).
 *
 * Errors: functions return NULL, or a negative int, and jdi_last_error() describes the last
 * failure on the calling thread.
 */

#ifndef JDI_H
#define JDI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(JDI_SHARED_BUILD)
#define JDI_API __declspec(dllexport)
#elif defined(_WIN32) && defined(JDI_SHARED)
#define JDI_API __declspec(dllimport)
#elif defined(__GNUC__)
#define JDI_API __attribute__((visibility("default")))
#else
#define JDI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jdi_value jdi_value;

/** @brief Value kinds */
typedef enum {
    JDI_NULL = 0, JDI_BOOL, JDI_NUMBER, JDI_STRING, JDI_ARRAY, JDI_OBJECT, JDI_NDARRAY, JDI_EXT, JDI_BIGNUM
} jdi_kind;

/** @brief Element types (the order of jdi::DType) */
typedef enum {
    JDI_INT8 = 0, JDI_UINT8, JDI_INT16, JDI_UINT16, JDI_INT32, JDI_UINT32, JDI_INT64, JDI_UINT64,
    JDI_HALF, JDI_SINGLE, JDI_DOUBLE, JDI_LOGICAL, JDI_CHAR, JDI_BYTE
} jdi_dtype;

/** @brief File formats */
typedef enum { JDI_AUTO = 0, JDI_JSON, JDI_BJDATA, JDI_UBJSON, JDI_MSGPACK } jdi_format;

/** @brief Memory orders of N-D arrays */
typedef enum { JDI_ROWMAJOR = 0, JDI_COLMAJOR = 1 } jdi_order;

/** @brief Load flags */
enum {
    JDI_NO_DECODE = 1,                      /**< keep JData annotations as they are */
    JDI_LOAD_ROWMAJOR = 2,                  /**< decoded arrays in row-major memory */
    JDI_LOAD_COLMAJOR = 4,                  /**< decoded arrays in column-major memory */
    JDI_NUMERIC_ARRAYS = 8,                 /**< JSON: rectangular lists of numbers as N-D arrays */
    JDI_SOA_COLUMNS = 16                    /**< structure-of-arrays records as columns */
};

/** @brief Save settings; jdi_save_options_init fills in the defaults */
typedef struct {
    jdi_format format;                      /**< JDI_AUTO: from the file name, else BJData */
    int encode;                             /**< annotate arrays that need it (default 1) */
    const char* compression;                /**< NULL or "" (none), "zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd" */
    int level;                              /**< compression level (0: the method's default) */
    uint64_t compress_min;                  /**< compress arrays of more elements than this (300) */
    int shuffle;                            /**< byte-shuffle compressed payloads: 0, -1 (element size), N */
    int compact;                            /**< BJData/MessagePack: whole numbers in the smallest integer type */
    int keep_order;                         /**< keep column-major arrays as they are (default 1) */
    int soa;                                /**< BJData records: 0 none, 1 columnar (default), 2 interleaved */
    int indent;                             /**< JSON: spaces per level (0: compact), -1 for a tab */
    int float_digits;                       /**< JSON: 0 for the shortest round trip, else %.Ng */
    int reserved[8];
} jdi_save_options;

/** @brief The library version ("major.minor.patch") */
JDI_API const char* jdi_version(void);

/** @brief The last error on this thread ("" when none) */
JDI_API const char* jdi_last_error(void);

JDI_API void jdi_save_options_init(jdi_save_options* o);

/* ---- loading and saving ---- */

JDI_API jdi_value* jdi_load_file(const char* path, jdi_format format, int flags);
JDI_API jdi_value* jdi_load_buffer(const void* data, size_t n, jdi_format format, int flags);

/** @brief Save to a file; 0 on success */
JDI_API int jdi_save_file(const char* path, const jdi_value* v, const jdi_save_options* o);

/** @brief Serialize to a new buffer (release it with jdi_free_buffer); NULL on failure */
JDI_API void* jdi_save_buffer(const jdi_value* v, const jdi_save_options* o, size_t* n);
JDI_API void jdi_free_buffer(void* p);

JDI_API void jdi_free(jdi_value* v);
JDI_API jdi_value* jdi_copy(const jdi_value* v);

/* ---- inspecting ---- */

JDI_API jdi_kind jdi_kind_of(const jdi_value* v);
/** @brief Items (array), members (object), elements (N-D array); 1 for scalars, 0 for null */
JDI_API size_t jdi_size(const jdi_value* v);
JDI_API int jdi_equal(const jdi_value* a, const jdi_value* b);

JDI_API int jdi_get_bool(const jdi_value* v);
JDI_API double jdi_get_double(const jdi_value* v);
JDI_API int64_t jdi_get_int64(const jdi_value* v);
JDI_API uint64_t jdi_get_uint64(const jdi_value* v);
/** @brief A number's element type */
JDI_API jdi_dtype jdi_number_dtype(const jdi_value* v);
/** @brief A string's (or bignum's) UTF-8 bytes, NUL-terminated; its length in *len if not NULL */
JDI_API const char* jdi_get_string(const jdi_value* v, size_t* len);

JDI_API const jdi_value* jdi_array_get(const jdi_value* v, size_t i);
JDI_API const char* jdi_object_key(const jdi_value* v, size_t i, size_t* len);
JDI_API const jdi_value* jdi_object_value(const jdi_value* v, size_t i);
JDI_API const jdi_value* jdi_object_find(const jdi_value* v, const char* key);

JDI_API jdi_dtype jdi_nd_dtype(const jdi_value* v);
JDI_API size_t jdi_nd_ndim(const jdi_value* v);
/** @brief Copy the dims (logical order) into dims[0..ndim) */
JDI_API void jdi_nd_dims(const jdi_value* v, uint64_t* dims);
JDI_API jdi_order jdi_nd_order(const jdi_value* v);
JDI_API int jdi_nd_is_complex(const jdi_value* v);
/** @brief The elements' memory (complex: interleaved pairs); its size in *nbytes if not NULL */
JDI_API const void* jdi_nd_data(const jdi_value* v, size_t* nbytes);

JDI_API uint64_t jdi_ext_type(const jdi_value* v);
JDI_API const void* jdi_ext_data(const jdi_value* v, size_t* n);

/** @brief A sparse array (as decoded): size, nonzero count and complexity; 0 when v is not one */
JDI_API int jdi_sparse_info(const jdi_value* v, uint64_t* rows, uint64_t* cols, uint64_t* nnz, int* complex);
/** @brief Its nonzeros: 0-based indices and values (im may be NULL for real arrays); 0 on success */
JDI_API int jdi_sparse_get(const jdi_value* v, uint64_t* i, uint64_t* j, double* re, double* im);

/* ---- building ---- */

JDI_API jdi_value* jdi_new_null(void);
JDI_API jdi_value* jdi_new_bool(int b);
JDI_API jdi_value* jdi_new_double(double d);
JDI_API jdi_value* jdi_new_int64(int64_t i);
JDI_API jdi_value* jdi_new_uint64(uint64_t u);
/** @brief A number of a given element type */
JDI_API jdi_value* jdi_new_number(jdi_dtype t, double d);
JDI_API jdi_value* jdi_new_string(const char* s, size_t len);
JDI_API jdi_value* jdi_new_array(void);
JDI_API jdi_value* jdi_new_object(void);
/** @brief An N-D array; data (numel elements, interleaved pairs when complex) is copied, or the
 *  array is zero-filled when data is NULL */
JDI_API jdi_value* jdi_new_ndarray(jdi_dtype t, size_t ndim, const uint64_t* dims, jdi_order order, int complex, const void* data);

/** @brief Append to an array (takes item); 0 on success */
JDI_API int jdi_array_append(jdi_value* arr, jdi_value* item);
/** @brief Set a member, replacing one of the same key (takes item); 0 on success */
JDI_API int jdi_object_set(jdi_value* obj, const char* key, jdi_value* item);
/** @brief Writable memory of an N-D array this caller owns */
JDI_API void* jdi_nd_mutable_data(jdi_value* v);

/* ---- codecs ---- */

/** @brief Compress or decompress with a zmat method (see jdi_save_options.compression, plus
 *  "base64"); the result is a new buffer (jdi_free_buffer); 0 on success */
JDI_API int jdi_compress(const char* method, const void* data, size_t n, int level, void** out, size_t* outn);
JDI_API int jdi_decompress(const char* method, const void* data, size_t n, void** out, size_t* outn);

#ifdef __cplusplus
}
#endif

#endif /* JDI_H */

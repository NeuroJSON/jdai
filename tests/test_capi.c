/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/* The C interface, compiled as C99: building, saving in every format, loading back, inspecting,
 * sparse arrays, codecs and errors. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jdai/jdai.h"

static int failures = 0;

#define CHECK(c) \
    do { \
        if (!(c)) { \
            fprintf(stderr, "  FAILED %s:%d: %s (%s)\n", __FILE__, __LINE__, #c, jdai_last_error()); \
            ++failures; \
        } \
    } while (0)

static jdai_value* build(void) {
    jdai_value* root = jdai_new_object();
    jdai_value* list = jdai_new_array();
    double m[6] = {1.5, 2, 3, 4, 5, 6.25};
    uint64_t dims[2] = {2, 3};
    float cpx[4] = {1, -1, 2, -2};
    uint64_t cd[1] = {2};
    jdai_value* big;
    uint64_t bd[1] = {1000};
    int k;
    double* bp;

    CHECK(jdai_object_set(root, "name", jdai_new_string("jdai \xc3\xa9", 7)) == 0);
    CHECK(jdai_object_set(root, "n", jdai_new_int64(-42)) == 0);
    CHECK(jdai_object_set(root, "u", jdai_new_uint64(18446744073709551615ULL)) == 0);
    CHECK(jdai_object_set(root, "pi", jdai_new_double(3.141592653589793)) == 0);
    CHECK(jdai_object_set(root, "h", jdai_new_number(JDAI_SINGLE, 0.5)) == 0);
    CHECK(jdai_object_set(root, "ok", jdai_new_bool(1)) == 0);
    CHECK(jdai_object_set(root, "none", jdai_new_null()) == 0);
    CHECK(jdai_array_append(list, jdai_new_double(1)) == 0);
    CHECK(jdai_array_append(list, jdai_new_string("two", 3)) == 0);
    CHECK(jdai_object_set(root, "list", list) == 0);
    CHECK(jdai_object_set(root, "matrix", jdai_new_ndarray(JDAI_DOUBLE, 2, dims, JDAI_COLMAJOR, 0, m)) == 0);
    CHECK(jdai_object_set(root, "cpx", jdai_new_ndarray(JDAI_SINGLE, 1, cd, JDAI_ROWMAJOR, 1, cpx)) == 0);

    big = jdai_new_ndarray(JDAI_DOUBLE, 1, bd, JDAI_ROWMAJOR, 0, NULL);
    bp = (double*)jdai_nd_mutable_data(big);

    for (k = 0; k < 1000; ++k) {
        bp[k] = k % 17;
    }

    CHECK(jdai_object_set(root, "big", big) == 0);
    return root;
}

int main(void) {
    jdai_value* root = build();
    const jdai_format formats[] = {JDAI_BJDATA, JDAI_JSON, JDAI_UBJSON, JDAI_MSGPACK};
    const char* const zips[] = {"", "zlib", "zstd"};
    int f, z;
    size_t len, n;
    const jdai_value* x;

    CHECK(strlen(jdai_version()) >= 5);
    CHECK(jdai_kind_of(root) == JDAI_OBJECT && jdai_size(root) == 11);

    /* every format and compression comes back equal (JSON and MessagePack hold no N-D or
     * complex arrays of their own: those travel as JData annotations) */
    for (f = 0; f < 4; ++f) {
        for (z = 0; z < 3; ++z) {
            jdai_save_options o;
            void* buf;
            jdai_value* back;

            jdai_save_options_init(&o);
            o.format = formats[f];
            o.compression = zips[z];
            o.compress_min = 100;
            o.shuffle = z == 2 ? -1 : 0;
            buf = jdai_save_buffer(root, &o, &n);
            CHECK(buf != NULL && n > 0);
            back = jdai_load_buffer(buf, n, formats[f], 0);
            CHECK(back != NULL);

            if (back) {
                /* MessagePack has no float32 or uint64 beyond int64 issues: compare the parts it keeps */
                const jdai_value* mb = jdai_object_find(back, "matrix");
                const jdai_value* bb = jdai_object_find(back, "big");
                CHECK(mb && jdai_kind_of(mb) == JDAI_NDARRAY && jdai_equal(mb, jdai_object_find(root, "matrix")));
                CHECK(bb && jdai_equal(bb, jdai_object_find(root, "big")));
                CHECK(jdai_equal(jdai_object_find(back, "cpx"), jdai_object_find(root, "cpx")));
                CHECK(strcmp(jdai_get_string(jdai_object_find(back, "name"), &len), "jdai \xc3\xa9") == 0 && len == 7);
                CHECK(jdai_get_int64(jdai_object_find(back, "n")) == -42);

                if (formats[f] == JDAI_BJDATA) {
                    CHECK(jdai_equal(back, root));
                }

                jdai_free(back);
            }

            jdai_free_buffer(buf);
        }
    }

    /* files, with the format from the name */
    {
        jdai_save_options o;
        jdai_value* back;
        jdai_save_options_init(&o);
        o.compression = "zlib";
        CHECK(jdai_save_file("test_capi_out.jdb", root, &o) == 0);
        back = jdai_load_file("test_capi_out.jdb", JDAI_AUTO, JDAI_LOAD_COLMAJOR);
        CHECK(back && jdai_equal(back, root));
        CHECK(back && jdai_nd_order(jdai_object_find(back, "matrix")) == JDAI_COLMAJOR);
        jdai_free(back);
        CHECK(jdai_save_file("test_capi_out.json", root, NULL) == 0);
        back = jdai_load_file("test_capi_out.json", JDAI_AUTO, 0);
        CHECK(back && jdai_equal(jdai_object_find(back, "matrix"), jdai_object_find(root, "matrix")));
        jdai_free(back);
        remove("test_capi_out.jdb");
        remove("test_capi_out.json");
    }

    /* inspecting */
    x = jdai_object_find(root, "matrix");
    {
        uint64_t d[2];
        size_t nb;
        const double* p = (const double*)jdai_nd_data(x, &nb);
        CHECK(jdai_nd_dtype(x) == JDAI_DOUBLE && jdai_nd_ndim(x) == 2 && nb == 48);
        jdai_nd_dims(x, d);
        CHECK(d[0] == 2 && d[1] == 3 && p[5] == 6.25 && !jdai_nd_is_complex(x));
    }
    CHECK(strcmp(jdai_object_key(root, 0, NULL), "name") == 0);
    CHECK(jdai_get_uint64(jdai_object_find(root, "u")) == 18446744073709551615ULL);
    CHECK(jdai_number_dtype(jdai_object_find(root, "h")) == JDAI_SINGLE);
    CHECK(jdai_kind_of(jdai_array_get(jdai_object_find(root, "list"), 1)) == JDAI_STRING);
    CHECK(fabs(jdai_get_double(jdai_object_value(root, 3)) - 3.141592653589793) == 0);

    /* JSON text and sparse arrays */
    {
        const char* t = "{\"s\":{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,"
                        "\"_ArrayData_\":[[1,3],[2,2],[7.5,8.5]]}, \"v\":[[1,2],[3,4]]}";
        jdai_value* v = jdai_load_buffer(t, strlen(t), JDAI_AUTO, JDAI_NUMERIC_ARRAYS);
        uint64_t rows, cols, nnz, i[2], j[2];
        int cx;
        double re[2];
        CHECK(v != NULL);
        CHECK(jdai_sparse_info(jdai_object_find(v, "s"), &rows, &cols, &nnz, &cx) && rows == 3 && cols == 3 && nnz == 2 && !cx);
        CHECK(jdai_sparse_get(jdai_object_find(v, "s"), i, j, re, NULL) == 0 && i[1] == 2 && j[1] == 1 && re[1] == 8.5);
        CHECK(jdai_kind_of(jdai_object_find(v, "v")) == JDAI_NDARRAY);
        jdai_free(v);
    }

    /* codecs */
    {
        const char msg[] = "hello hello hello hello hello hello";
        void* c, *d;
        size_t cn, dn;
        CHECK(jdai_compress("zstd", msg, sizeof(msg), 0, &c, &cn) == 0);
        CHECK(jdai_decompress("zstd", c, cn, &d, &dn) == 0 && dn == sizeof(msg) && memcmp(d, msg, dn) == 0);
        jdai_free_buffer(c);
        jdai_free_buffer(d);
        CHECK(jdai_compress("blosc2zstd", msg, sizeof(msg), 0, &c, &cn) != 0 && strlen(jdai_last_error()) > 0);
    }

    /* errors */
    CHECK(jdai_load_buffer("[1,", 3, JDAI_JSON, 0) == NULL && strstr(jdai_last_error(), "json") != NULL);
    CHECK(jdai_load_file("/no/such/file.json", JDAI_AUTO, 0) == NULL);
    CHECK(jdai_object_find(root, "nosuch") == NULL);
    CHECK(jdai_array_get(root, 0) == NULL);
    CHECK(jdai_get_string(jdai_object_find(root, "n"), NULL) == NULL);
    CHECK(jdai_array_append(root, jdai_new_null()) != 0);   /* not an array; the item is still released */

    jdai_free(root);
    printf("C interface: %d failed checks\n", failures);
    return failures ? 1 : 0;
}

/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/* The C interface, compiled as C99: building, saving in every format, loading back, inspecting,
 * sparse arrays, codecs and errors. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jdi/jdi.h"

static int failures = 0;

#define CHECK(c) \
    do { \
        if (!(c)) { \
            fprintf(stderr, "  FAILED %s:%d: %s (%s)\n", __FILE__, __LINE__, #c, jdi_last_error()); \
            ++failures; \
        } \
    } while (0)

static jdi_value* build(void) {
    jdi_value* root = jdi_new_object();
    jdi_value* list = jdi_new_array();
    double m[6] = {1.5, 2, 3, 4, 5, 6.25};
    uint64_t dims[2] = {2, 3};
    float cpx[4] = {1, -1, 2, -2};
    uint64_t cd[1] = {2};
    jdi_value* big;
    uint64_t bd[1] = {1000};
    int k;
    double* bp;

    CHECK(jdi_object_set(root, "name", jdi_new_string("jdi \xc3\xa9", 6)) == 0);
    CHECK(jdi_object_set(root, "n", jdi_new_int64(-42)) == 0);
    CHECK(jdi_object_set(root, "u", jdi_new_uint64(18446744073709551615ULL)) == 0);
    CHECK(jdi_object_set(root, "pi", jdi_new_double(3.141592653589793)) == 0);
    CHECK(jdi_object_set(root, "h", jdi_new_number(JDI_SINGLE, 0.5)) == 0);
    CHECK(jdi_object_set(root, "ok", jdi_new_bool(1)) == 0);
    CHECK(jdi_object_set(root, "none", jdi_new_null()) == 0);
    CHECK(jdi_array_append(list, jdi_new_double(1)) == 0);
    CHECK(jdi_array_append(list, jdi_new_string("two", 3)) == 0);
    CHECK(jdi_object_set(root, "list", list) == 0);
    CHECK(jdi_object_set(root, "matrix", jdi_new_ndarray(JDI_DOUBLE, 2, dims, JDI_COLMAJOR, 0, m)) == 0);
    CHECK(jdi_object_set(root, "cpx", jdi_new_ndarray(JDI_SINGLE, 1, cd, JDI_ROWMAJOR, 1, cpx)) == 0);

    big = jdi_new_ndarray(JDI_DOUBLE, 1, bd, JDI_ROWMAJOR, 0, NULL);
    bp = (double*)jdi_nd_mutable_data(big);

    for (k = 0; k < 1000; ++k) {
        bp[k] = k % 17;
    }

    CHECK(jdi_object_set(root, "big", big) == 0);
    return root;
}

int main(void) {
    jdi_value* root = build();
    const jdi_format formats[] = {JDI_BJDATA, JDI_JSON, JDI_UBJSON, JDI_MSGPACK};
    const char* const zips[] = {"", "zlib", "zstd"};
    int f, z;
    size_t len, n;
    const jdi_value* x;

    CHECK(strlen(jdi_version()) >= 5);
    CHECK(jdi_kind_of(root) == JDI_OBJECT && jdi_size(root) == 11);

    /* every format and compression comes back equal (JSON and MessagePack hold no N-D or
     * complex arrays of their own: those travel as JData annotations) */
    for (f = 0; f < 4; ++f) {
        for (z = 0; z < 3; ++z) {
            jdi_save_options o;
            void* buf;
            jdi_value* back;

            jdi_save_options_init(&o);
            o.format = formats[f];
            o.compression = zips[z];
            o.compress_min = 100;
            o.shuffle = z == 2 ? -1 : 0;
            buf = jdi_save_buffer(root, &o, &n);
            CHECK(buf != NULL && n > 0);
            back = jdi_load_buffer(buf, n, formats[f], 0);
            CHECK(back != NULL);

            if (back) {
                /* MessagePack has no float32 or uint64 beyond int64 issues: compare the parts it keeps */
                const jdi_value* mb = jdi_object_find(back, "matrix");
                const jdi_value* bb = jdi_object_find(back, "big");
                CHECK(mb && jdi_kind_of(mb) == JDI_NDARRAY && jdi_equal(mb, jdi_object_find(root, "matrix")));
                CHECK(bb && jdi_equal(bb, jdi_object_find(root, "big")));
                CHECK(jdi_equal(jdi_object_find(back, "cpx"), jdi_object_find(root, "cpx")));
                CHECK(strcmp(jdi_get_string(jdi_object_find(back, "name"), &len), "jdi \xc3\xa9") == 0 && len == 6);
                CHECK(jdi_get_int64(jdi_object_find(back, "n")) == -42);

                if (formats[f] == JDI_BJDATA) {
                    CHECK(jdi_equal(back, root));
                }

                jdi_free(back);
            }

            jdi_free_buffer(buf);
        }
    }

    /* files, with the format from the name */
    {
        jdi_save_options o;
        jdi_value* back;
        jdi_save_options_init(&o);
        o.compression = "zlib";
        CHECK(jdi_save_file("test_capi_out.jdb", root, &o) == 0);
        back = jdi_load_file("test_capi_out.jdb", JDI_AUTO, JDI_LOAD_COLMAJOR);
        CHECK(back && jdi_equal(back, root));
        CHECK(back && jdi_nd_order(jdi_object_find(back, "matrix")) == JDI_COLMAJOR);
        jdi_free(back);
        CHECK(jdi_save_file("test_capi_out.json", root, NULL) == 0);
        back = jdi_load_file("test_capi_out.json", JDI_AUTO, 0);
        CHECK(back && jdi_equal(jdi_object_find(back, "matrix"), jdi_object_find(root, "matrix")));
        jdi_free(back);
        remove("test_capi_out.jdb");
        remove("test_capi_out.json");
    }

    /* inspecting */
    x = jdi_object_find(root, "matrix");
    {
        uint64_t d[2];
        size_t nb;
        const double* p = (const double*)jdi_nd_data(x, &nb);
        CHECK(jdi_nd_dtype(x) == JDI_DOUBLE && jdi_nd_ndim(x) == 2 && nb == 48);
        jdi_nd_dims(x, d);
        CHECK(d[0] == 2 && d[1] == 3 && p[5] == 6.25 && !jdi_nd_is_complex(x));
    }
    CHECK(strcmp(jdi_object_key(root, 0, NULL), "name") == 0);
    CHECK(jdi_get_uint64(jdi_object_find(root, "u")) == 18446744073709551615ULL);
    CHECK(jdi_number_dtype(jdi_object_find(root, "h")) == JDI_SINGLE);
    CHECK(jdi_kind_of(jdi_array_get(jdi_object_find(root, "list"), 1)) == JDI_STRING);
    CHECK(fabs(jdi_get_double(jdi_object_value(root, 3)) - 3.141592653589793) == 0);

    /* JSON text and sparse arrays */
    {
        const char* t = "{\"s\":{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,"
                        "\"_ArrayData_\":[[1,3],[2,2],[7.5,8.5]]}, \"v\":[[1,2],[3,4]]}";
        jdi_value* v = jdi_load_buffer(t, strlen(t), JDI_AUTO, JDI_NUMERIC_ARRAYS);
        uint64_t rows, cols, nnz, i[2], j[2];
        int cx;
        double re[2];
        CHECK(v != NULL);
        CHECK(jdi_sparse_info(jdi_object_find(v, "s"), &rows, &cols, &nnz, &cx) && rows == 3 && cols == 3 && nnz == 2 && !cx);
        CHECK(jdi_sparse_get(jdi_object_find(v, "s"), i, j, re, NULL) == 0 && i[1] == 2 && j[1] == 1 && re[1] == 8.5);
        CHECK(jdi_kind_of(jdi_object_find(v, "v")) == JDI_NDARRAY);
        jdi_free(v);
    }

    /* codecs */
    {
        const char msg[] = "hello hello hello hello hello hello";
        void *c, *d;
        size_t cn, dn;
        CHECK(jdi_compress("zstd", msg, sizeof(msg), 0, &c, &cn) == 0);
        CHECK(jdi_decompress("zstd", c, cn, &d, &dn) == 0 && dn == sizeof(msg) && memcmp(d, msg, dn) == 0);
        jdi_free_buffer(c);
        jdi_free_buffer(d);
        CHECK(jdi_compress("blosc2zstd", msg, sizeof(msg), 0, &c, &cn) != 0 && strlen(jdi_last_error()) > 0);
    }

    /* errors */
    CHECK(jdi_load_buffer("[1,", 3, JDI_JSON, 0) == NULL && strstr(jdi_last_error(), "json") != NULL);
    CHECK(jdi_load_file("/no/such/file.json", JDI_AUTO, 0) == NULL);
    CHECK(jdi_object_find(root, "nosuch") == NULL);
    CHECK(jdi_array_get(root, 0) == NULL);
    CHECK(jdi_get_string(jdi_object_find(root, "n"), NULL) == NULL);
    CHECK(jdi_array_append(root, jdi_new_null()) != 0);   /* not an array; the item is still released */

    jdi_free(root);
    printf("C interface: %d failed checks\n", failures);
    return failures ? 1 : 0;
}

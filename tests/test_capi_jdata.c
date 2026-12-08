/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/* JData, the C interface as one struct (jdai.h): compiled as C99, and as C11 for JDAI_VAL. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jdai/jdai.h"

static int failures = 0;

#define CHECK(c) \
    do { \
        if (!(c)) { \
            fprintf(stderr, "  FAILED %s:%d: %s (%s)\n", __FILE__, __LINE__, #c, JData.error()); \
            ++failures; \
        } \
    } while (0)

int main(void) {
    double affine[16] = {1, 0, 0, -90, 0, 1, 0, -126, 0, 0, 1, -72, 0, 0, 0, 1};
    float spectrum[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    jdai_value* doc = JData.object();
    jdai_value* tags = JData.array();
    jdai_value* list = JData.array();
    jdai_value* back;
    const jdai_value* a;
    uint64_t dims[2];
    size_t nbytes, n;
    char* text;
    void* bytes;
    jdai_save_options o;

    CHECK(strlen(JData.version()) > 0);

    /* building */
    CHECK(JData.set(doc, "name", JData.string("scan")) == 0);
    CHECK(JData.set(doc, "age", JData.integer(31)) == 0);
    CHECK(JData.set(doc, "pi", JData.number(3.5)) == 0);
    CHECK(JData.set(doc, "ok", JData.boolean(1)) == 0);
    CHECK(JData.set(doc, "none", JData.null()) == 0);
    CHECK(JData.append(tags, JData.string("T1")) == 0 && JData.append(tags, JData.string("MNI")) == 0);
    CHECK(JData.set(doc, "tags", tags) == 0);
    CHECK(JData.append(list, JData.number(1.0)) == 0 && JData.append(list, JData.number(1.5)) == 0);
    CHECK(JData.set(doc, "voxel", list) == 0);
    CHECK(JData.set(doc, "affine", JData.matrix(JDAI_DOUBLE, 4, 4, affine)) == 0);
    CHECK(JData.set(doc, "spectrum", JData.vector(JDAI_SINGLE, 4, spectrum)) == 0);
    CHECK(JData.set(doc, "subject", JData.parse("{\"id\": \"s01\", \"sites\": [10, 20]}")) == 0);
    CHECK(JData.kind(doc) == JDAI_OBJECT && JData.size(doc) == 10);

    /* reading: members, JSON-Mmap paths, JSON Pointers */
    CHECK(strcmp(JData.as_string(JData.get(doc, "name"), NULL), "scan") == 0);
    CHECK(JData.as_int64(JData.get(doc, "age")) == 31 && JData.as_number(JData.get(doc, "pi")) == 3.5);
    CHECK(JData.as_bool(JData.get(doc, "ok")) == 1 && JData.kind(JData.get(doc, "none")) == JDAI_NULL);
    CHECK(strcmp(JData.as_string(JData.get(doc, "$.subject.id"), NULL), "s01") == 0);
    CHECK(JData.as_int64(JData.get(doc, "$.subject.sites[1]")) == 20);
    CHECK(JData.as_int64(JData.get(doc, "/subject/sites/0")) == 10);
    CHECK(strcmp(JData.as_string(JData.item(JData.get(doc, "tags"), 1), NULL), "MNI") == 0);
    CHECK(strcmp(JData.key(doc, 0, NULL), "name") == 0 && JData.value(doc, 0) == JData.get(doc, "name"));
    CHECK(JData.get(doc, "missing") == NULL && strlen(JData.error()) > 0);
    CHECK(JData.get(doc, "$.subject.zz") == NULL);

    a = JData.get(doc, "affine");
    CHECK(JData.kind(a) == JDAI_NDARRAY && JData.dtype(a) == JDAI_DOUBLE && JData.ndim(a) == 2);
    JData.dims(a, dims);
    CHECK(dims[0] == 4 && dims[1] == 4 && JData.order(a) == JDAI_ROWMAJOR);
    CHECK(((const double*)JData.data(a, &nbytes))[3] == -90 && nbytes == 16 * sizeof(double));
    CHECK(JData.dtype(JData.get(doc, "spectrum")) == JDAI_SINGLE && JData.dtype(JData.get(doc, "age")) == JDAI_INT64);

    /* JSON text: small arrays as plain lists, doubles with a decimal point */
    text = JData.dumps(doc, -1);
    CHECK(text && strstr(text, "\"age\":31") && strstr(text, "\"voxel\":[1.0,1.5]") && strstr(text, "[1.0,0.0,0.0,-90.0]"));
    JData.release_buffer(text);
    text = JData.dumps(JData.get(doc, "subject"), 2);
    CHECK(text && strcmp(text, "{\n  \"id\": \"s01\",\n  \"sites\": [\n    10,\n    20\n  ]\n}") == 0);
    JData.release_buffer(text);

    /* BJData bytes, and files: lists stay lists, typed arrays stay typed */
    bytes = JData.to_bjdata(doc, &n);
    back = JData.from_bjdata(bytes, n);
    CHECK(back && JData.equal(back, doc));
    CHECK(JData.kind(JData.get(back, "voxel")) == JDAI_ARRAY);
    JData.release(back);
    JData.release_buffer(bytes);

    CHECK(JData.save("capi_jdata.pmat", doc) == 0);
    back = JData.load("capi_jdata.pmat");
    CHECK(back && JData.equal(back, doc));
    JData.release(back);

    o = JData.options();
    o.compression = "zstd";
    o.shuffle = -1;
    CHECK(JData.save_with("capi_jdata.json", doc, &o) == 0);
    back = JData.load("capi_jdata.json");
    CHECK(back && JData.equal(JData.get(back, "affine"), a) && JData.kind(JData.get(back, "voxel")) == JDAI_ARRAY);
    JData.release(back);
    remove("capi_jdata.pmat");
    remove("capi_jdata.json");

    /* errors */
    CHECK(JData.load("/no/such/file.pmat") == NULL && strlen(JData.error()) > 0);
    CHECK(JData.parse("{\"a\": [1,") == NULL);
    {
        jdai_value* arr = JData.array();
        CHECK(JData.set(arr, "x", JData.null()) != 0);   /* an array has no members (the item is released) */
        JData.release(arr);
    }

#if defined(JDAI_VAL)
    /* C11: values of the C type */
    {
        jdai_value* v[9];
        char word[] = "words";
        int k;
        v[0] = JDAI_VAL(31);
        v[1] = JDAI_VAL(2.5);
        v[2] = JDAI_VAL(1.5f);
        v[3] = JDAI_VAL("text");
        v[4] = JDAI_VAL((unsigned char)7);
        v[5] = JDAI_VAL(3000000000LL);
        v[6] = JDAI_VAL((_Bool)1);
        v[7] = JDAI_VAL(word);
        v[8] = JDAI_VAL((short) -3);
        CHECK(JData.dtype(v[0]) == JDAI_INT32 && JData.as_int64(v[0]) == 31);
        CHECK(JData.dtype(v[1]) == JDAI_DOUBLE && JData.dtype(v[2]) == JDAI_SINGLE);
        CHECK(strcmp(JData.as_string(v[3], NULL), "text") == 0 && strcmp(JData.as_string(v[7], NULL), "words") == 0);
        CHECK(JData.dtype(v[4]) == JDAI_UINT8 && JData.dtype(v[5]) == JDAI_INT64 && JData.as_int64(v[5]) == 3000000000LL);
        CHECK(JData.kind(v[6]) == JDAI_BOOL && JData.dtype(v[8]) == JDAI_INT16 && JData.as_int64(v[8]) == -3);

        for (k = 0; k < 9; ++k) {
            JData.release(v[k]);
        }

        CHECK(JData.set(doc, "n", JDAI_VAL(7)) == 0 && JData.as_int64(JData.get(doc, "n")) == 7);
        printf("JDAI_VAL: checked (C11)\n");
    }
#endif

    JData.release(doc);
    printf("JData: %d failed checks\n", failures);
    return failures ? 1 : 0;
}

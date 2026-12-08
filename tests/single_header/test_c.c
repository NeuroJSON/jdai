/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/* single_include/jdai.hpp from C99 (its C interface; impl.cpp, compiled as C++, has the implementation) */
#include "jdai.hpp"
#include "vectors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(c) \
    do { \
        if (!(c)) { \
            fprintf(stderr, "  FAILED %s:%d: %s (%s)\n", __FILE__, __LINE__, #c, jdai_last_error()); \
            ++failures; \
        } \
    } while (0)

int main(void) {
    void* out = NULL, *back = NULL;
    size_t outn = 0, backn = 0, n = 0;
    jdai_value* doc, *v2;
    jdai_save_options o;
    char* text;
    void* buf;

    /* the codecs */
    CHECK(jdai_decompress("zlib", kZlib, sizeof(kZlib), &out, &outn) == 0);
    CHECK(outn == sizeof(kText) - 1 && memcmp(out, kText, outn) == 0);
    jdai_free_buffer(out);
    CHECK(jdai_decompress("gzip", kGzip, sizeof(kGzip), &out, &outn) == 0);
    CHECK(outn == sizeof(kText) - 1 && memcmp(out, kText, outn) == 0);
    jdai_free_buffer(out);
    CHECK(jdai_compress("gzip", kText, sizeof(kText), 0, &out, &outn) == 0);
    CHECK(jdai_decompress("gzip", out, outn, &back, &backn) == 0 && backn == sizeof(kText) && memcmp(back, kText, backn) == 0);
    jdai_free_buffer(out);
    jdai_free_buffer(back);
    CHECK(jdai_compress("zstd", kText, sizeof(kText), 0, &out, &outn) != 0);   /* left out of this header */

    /* a document with a JData array, saved as BJData with zlib and loaded back */
    doc = jdai_parse("{\"a\":{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2,3],\"_ArrayData_\":[1,2,3,4,5,6]},\"s\":\"x\"}");
    CHECK(doc != NULL);
    o = jdai_save_options_default();
    o.format = JDAI_BJDATA;
    o.compression = "zlib";
    o.compress_min = 1;
    buf = jdai_save_buffer(doc, &o, &n);
    CHECK(buf != NULL && n > 0);
    v2 = jdai_load_buffer(buf, n, JDAI_BJDATA, 0);
    CHECK(v2 != NULL && jdai_kind_of(jdai_get(v2, "a")) == JDAI_NDARRAY);
    text = jdai_dumps(jdai_get(v2, "s"), 0);
    CHECK(text != NULL && strcmp(text, "\"x\"") == 0);
    free(text);
    jdai_free_buffer(buf);
    jdai_free(v2);
    jdai_free(doc);

    printf("single header (C): %d failed checks\n", failures);
    return failures ? 1 : 0;
}

/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
   Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/** \file test_tls_plugin.c  @brief The plugin of tls_plugin.cpp can be loaded by a running program */

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char** argv) {
    void* lib = argc > 1 ? dlopen(argv[1], RTLD_NOW) : NULL;
    void* sym;
    int (*run)(int);

    if (!lib) {
        fprintf(stderr, "%s\n", argc > 1 ? dlerror() : "usage: test_tls_plugin PLUGIN");
        return 1;
    }

    sym = dlsym(lib, "plugin_run");
    memcpy(&run, &sym, sizeof(run));

    if (!sym || run(5) != 3) {
        fprintf(stderr, "the plugin gives a wrong result\n");
        return 1;
    }

    return 0;
}

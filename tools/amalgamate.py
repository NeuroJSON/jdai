#!/usr/bin/env python3
"""amalgamate.py: generate jdai as a single header (stb style) for use in other projects.

    python3 tools/amalgamate.py                     # single_include/jdai.hpp: the whole library, zlib/gzip codecs
    python3 tools/amalgamate.py --zlibmt            # single_include/jdai_zlibmt.hpp: the codecs only (zlibmt)
    python3 tools/amalgamate.py --codecs zlib,zstd,lz4,labelac -o my/jdai.hpp

Codecs: zlib and gzip (jdai's own block-parallel deflate/inflate, "zlibmt"), base64 and identity are always
in; zstd, labelac (jdai's own) and lz4 (the bundled LZ4) can be added with --codecs. The LZMA family (lzma,
lzip, xz) needs the 40-file LZMA SDK and is not offered here: use the CMake build for it.

The output has two parts. The declarations (the C API in jdai.h, readable by C and C++ compilers, and, for
C++, the C++ API) are seen wherever the header is included. The implementation is compiled only in the one
C++ file that defines JDAI_IMPLEMENTATION before including it:

    #define JDAI_IMPLEMENTATION
    #include "jdai.hpp"

Every other C or C++ file just includes it. Link with the platform's thread library (-pthread).
"""
import argparse, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC_BASE = [
    os.path.join(ROOT, d)
    for d in (
        "include",
        "src",
        "third_party/ryu",
        "third_party/fast_float/include",
        "third_party/dlpack/include",
    )
]

ALL_CODECS = ("zlib", "gzip", "zstd", "lz4", "labelac")
# library sources, in a dependency-friendly order (C sources of the C API last)
# (fileio.cpp includes <windows.h> on Windows: last, so that its macros reach as little code as possible)
LIB_SRC = [
    "threads",
    "deflate",
    "zmat",
    "zstd",
    "lzcodecs",
    "labelac",
    "value",
    "ndops",
    "chunks",
    "builder",
    "json",
    "yaml",
    "bjdata_read",
    "bjdata_write",
    "msgpack",
    "jdata",
    "jdata_class",
    "mmap",
    "api",
    "dlpack",
    "capi",
    "fileio",
]
ZLIBMT_SRC = ["threads", "deflate", "zmat", "zstd", "lzcodecs", "labelac"]
PUBLIC = ["jdai/jdai.hpp", "jdai/stream.hpp", "jdai/dlpack.hpp"]

LICENSES = """ * jdai: Copyright (c) 2026 Qianqian Fang <q.fang at neu.edu>; dual-licensed under the BSD 3-Clause
 *   license or the GNU General Public License version 3 or later (LICENSE_BSD.txt, LICENSE_GPLv3.txt at
 *   https://github.com/NeuroJSON/jdai).
%s"""
THIRD = {
    "ryu": " * Ryu (float to text, third_party/ryu): Copyright 2018 Ulf Adams; Apache License 2.0 or Boost Software\n"
    " *   License 1.0 (https://github.com/ulfjack/ryu).\n",
    "fast_float": " * fast_float (text to float, third_party/fast_float): Daniel Lemire et al.; Apache License 2.0, MIT or\n"
    " *   Boost Software License 1.0 (https://github.com/fastfloat/fast_float).\n",
    "dlpack": " * DLPack (third_party/dlpack): Apache License 2.0 (https://github.com/dmlc/dlpack).\n",
    "lz4": " * LZ4 (third_party/lz4): Copyright Yann Collet; BSD 2-Clause license (https://github.com/lz4/lz4).\n",
}


THIRD_PUSH = """#if defined(__GNUC__) && defined(__cplusplus)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnarrowing"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif"""
THIRD_POP = """#if defined(__GNUC__) && defined(__cplusplus)
#pragma GCC diagnostic pop
#endif"""


class Inliner:
    def __init__(self, inc):
        self.inc = [
            os.path.normpath(d) for d in inc
        ]  # Windows: compared with normalized paths below
        self.seen = set()
        self.used = set()
        self.in_third = False

    def resolve(self, name, cur_dir, angle):
        cands = ([] if angle else [cur_dir]) + self.inc
        for d in cands:
            p = os.path.normpath(os.path.join(d, name))
            # jdai's own files, and third-party ones only from the selected include folders (a left-out
            # codec's headers stay out even when a file of its folder asks for them)
            own = not os.path.relpath(p, ROOT).startswith("third_party")
            if (
                os.path.isfile(p)
                and p.startswith(ROOT + os.sep)
                and (own or any(p.startswith(x + os.sep) for x in self.inc))
            ):
                return p
        return None

    def file(self, path):
        """the text of a project file with its project #includes inlined (each file once)."""
        path = os.path.normpath(path)
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")  # the same header on every OS
        if path in self.seen:
            return ""
        self.seen.add(path)
        for k in THIRD:
            if "third_party/" + k in rel or (k == "ryu" and "third_party/ryu" in rel):
                self.used.add(k)
        out = ["// ---- %s ----" % rel]
        outer = rel.startswith("third_party") and not self.in_third
        if outer:
            self.in_third = True
        text = open(path, encoding="utf-8").read()
        for line in text.split("\n"):
            m = re.match(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', line)
            if m:
                angle, name = m.group(1) == "<", m.group(2)
                p = self.resolve(name, os.path.dirname(path), angle)
                if p is not None and (not angle or name.startswith("dlpack/")):
                    out.append(self.file(p))
                    continue
                if not angle:
                    # a header of a codec left out (inside its #ifndef JDAI_NO_... block): keep it visible, inert
                    out.append("// (not bundled) " + line.strip())
                    continue
            out.append(line)
        text = "\n".join(out)
        if outer:
            self.in_third = False
            # bundled third-party code: its warnings stay out of the user's build, as for the system headers
            # the CMake build makes of third_party/
            text = THIRD_PUSH + "\n" + text + "\n" + THIRD_POP
        return text


def version():
    s = open(os.path.join(ROOT, "CMakeLists.txt"), encoding="utf-8").read()
    m = re.search(r"project\(\s*jdai[^)]*VERSION\s+([\d.]+)", s, re.I)
    return m.group(1) if m else "?"


def build(codecs, zlibmt, outpath, cmdline):
    defs = []
    if "zstd" not in codecs:
        defs.append("JDAI_NO_ZSTD")
    if "lz4" not in codecs:
        defs.append("JDAI_NO_LZ4")
    if "labelac" not in codecs:
        defs.append("JDAI_NO_LABELAC")
    defs.append("JDAI_NO_LZMA")
    inl = Inliner(INC_BASE + ([os.path.join(ROOT, "third_party/lz4")] if "lz4" in codecs else []))
    guard = "JDAI_ZLIBMT_SINGLE_HPP" if zlibmt else "JDAI_SINGLE_HPP"
    name = os.path.basename(outpath)
    have = ", ".join(c for c in ALL_CODECS if c in codecs) + ", base64, identity"

    # ---- declarations ----
    decl = []
    if zlibmt:
        decl.append(inl.file(os.path.join(ROOT, "include/jdai/codec.hpp")))
    else:
        decl.append(inl.file(os.path.join(ROOT, "include/jdai/jdai.h")))
        decl.append("#ifdef __cplusplus")
        for h in PUBLIC:
            decl.append(inl.file(os.path.join(ROOT, "include", h)))
        decl.append("#endif // __cplusplus")

    # ---- implementation ----
    impl = []
    if not zlibmt:
        impl.append(inl.file(os.path.join(ROOT, "third_party/ryu/ryu/d2s.c")))
        impl.append(inl.file(os.path.join(ROOT, "third_party/ryu/ryu/f2s.c")))
    if "lz4" in codecs:
        impl.append(inl.file(os.path.join(ROOT, "third_party/lz4/lz4.c")))
        impl.append(inl.file(os.path.join(ROOT, "third_party/lz4/lz4hc.c")))
    for s in ZLIBMT_SRC if zlibmt else LIB_SRC:
        impl.append(inl.file(os.path.join(ROOT, "src", s + ".cpp")))
    if not zlibmt:
        # the C API's function table: C linkage (jdai.h declares it for C only)
        capi = inl.file(os.path.join(ROOT, "src/capi_struct.c"))
        capi = capi.replace(
            "const jdai_api JData = {",
            'extern "C" {\nJDAI_API extern const jdai_api JData;\n}\n'
            'extern "C" const jdai_api JData = {',
            1,
        )
        assert (
            'extern "C" const jdai_api JData' in capi
        ), "capi_struct.c changed: update amalgamate.py"
        impl.append(capi)

    third = "".join(THIRD[k] for k in ("ryu", "fast_float", "dlpack", "lz4") if k in inl.used)
    usage = (
        "the parallel zlib/gzip codecs (zlibmt) and the zmat-style dispatcher of jdai::codec"
        if zlibmt
        else "the jdai library (C++ API and C API)"
    )
    head = """/* %(name)s: %(usage)s as a single header.
 * Generated by tools/amalgamate.py from jdai %(ver)s (https://github.com/NeuroJSON/jdai); do not edit this file:
 * edit the sources and run the script again (%(cmd)s).
 *
 * Codecs in this header: %(have)s.%(left)s
 *
 * HOW TO USE
 *   In exactly one C++ file, define JDAI_IMPLEMENTATION before including this header:
 *
 *     #define JDAI_IMPLEMENTATION
 *     #include "%(name)s"
 *
 *   Every other file (C++%(cfiles)s) just includes it. Build with C++11 or later and link with the
 *   platform's thread library (-pthread with GCC/Clang). %(compilers)s
 *   Threads: jdai::set_threads(n) (default: up to 8, at most the hardware's).%(capi)s
 *
 * LICENSES
%(lic)s */
""" % dict(
        name=name,
        usage=usage,
        ver=version(),
        cmd=cmdline,
        have=have,
        left='\n * Left out: %s; calling them throws a std::runtime_error ("... is not in this build of jdai").'
        % ", ".join([c for c in ALL_CODECS if c not in codecs] + ["lzma", "lzip", "xz"]),
        cfiles="" if zlibmt else " or C",
        lic=LICENSES % third,
        compilers="Tested with GCC 4.8 to 12 and Clang 14."
        if zlibmt
        else "Tested with GCC 4.8, 5, 7 to 12 and Clang 14;\n *   GCC 6 has a compiler bug (an internal compiler error) on the one-file implementation: use another\n"
        " *   compiler or the CMake build there. MSVC needs /bigobj for the implementation file.",
        capi=""
        if zlibmt
        else "\n *   From C, use the jdai_* functions or the JData table (jdai.h); the implementation file must be C++.",
    )
    impl_guard = guard + "_IMPLEMENTED"
    body = [head, "#ifndef %s\n#define %s\n" % (guard, guard)] + decl + ["\n#endif // %s\n" % guard]
    body.append(
        """
#if defined(JDAI_IMPLEMENTATION) && !defined(%(g)s)
#define %(g)s
#ifndef __cplusplus
#error "JDAI_IMPLEMENTATION must be defined in a C++ file: the implementation of %(name)s is C++11"
#endif
%(defs)s
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 6
#pragma GCC diagnostic push
/* classes of the implementation use types of unnamed namespaces: fine in the one implementation file */
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
"""
        % dict(
            g=impl_guard,
            name=name,
            defs="\n".join("#ifndef %s\n#define %s\n#endif" % (d, d) for d in defs),
        )
    )
    body += impl
    body.append(
        """
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 6
#pragma GCC diagnostic pop
#endif
#endif // JDAI_IMPLEMENTATION
"""
    )
    text = "\n".join(body)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
    with open(outpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(
        "%s: %d lines, %d KiB (codecs: %s)"
        % (os.path.relpath(outpath), text.count("\n"), len(text.encode()) // 1024, have),
        file=sys.stderr,
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--zlibmt", action="store_true", help="the codecs only (jdai::codec), not the whole library"
    )
    ap.add_argument(
        "--codecs",
        default="zlib,gzip",
        help="comma-separated: zlib,gzip (always), zstd, lz4, labelac; or 'all'",
    )
    ap.add_argument(
        "-o", "--output", help="output file (default single_include/jdai.hpp or jdai_zlibmt.hpp)"
    )
    a = ap.parse_args()
    codecs = (
        ALL_CODECS
        if a.codecs == "all"
        else tuple(c.strip() for c in a.codecs.split(",") if c.strip())
    )
    bad = [c for c in codecs if c not in ALL_CODECS]
    if bad:
        ap.error(
            "unknown or unsupported codec(s): %s (lzma/lzip/xz need the CMake build)"
            % ", ".join(bad)
        )
    codecs = tuple(sorted(set(codecs) | {"zlib", "gzip"}, key=ALL_CODECS.index))
    out = a.output or os.path.join(
        ROOT, "single_include", "jdai_zlibmt.hpp" if a.zlibmt else "jdai.hpp"
    )
    cmd = (
        "python3 tools/amalgamate.py"
        + (" --zlibmt" if a.zlibmt else "")
        + ("" if codecs == ("zlib", "gzip") else " --codecs " + ",".join(codecs))
    )
    build(codecs, a.zlibmt, out, cmd)


if __name__ == "__main__":
    main()

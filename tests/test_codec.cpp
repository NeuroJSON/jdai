// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The codecs against reference streams from CPython's zlib/gzip, zstd, xz-utils/lzip and the
// holder's zmat (tests/reference/), plus round trips through the zmat method table.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

#include "check.hpp"
#include "jdai/codec.hpp"

using namespace jdai;
using codec::Bytes;
using jdtest::file;
using jdtest::exists;

namespace {

const char* const kCases[] = {"empty", "one", "text", "random", "runs", "mixed"};

std::string py(const std::string& s) {
    return jdtest::refdir() + "python-zlib/codec/" + s;
}

std::string zm(const std::string& s) {
    return jdtest::refdir() + "zmat/codec/" + s;
}

Bytes input(const char* name) {
    return file(py(std::string(name) + ".in"));
}

} // namespace

TEST(zlib_gzip_reference) {
    int checked = 0;

    for (const char* name : kCases) {
        const Bytes data = input(name);
        const int levels[] = {0, 1, 6, 9};

        for (int level : levels) {
            const Bytes z = file(py(std::string(name) + ".zlib-" + std::to_string(level)));
            CHECK(codec::zlib_decompress(z.data(), z.size()) == data);
            ++checked;
        }

        const Bytes g = file(py(std::string(name) + ".gz"));
        CHECK(codec::gzip_decompress(g.data(), g.size()) == data);
        ++checked;
    }

    // a gzip file of several members
    const Bytes m = file(py("members.gz"));
    CHECK(codec::gzip_decompress(m.data(), m.size()) == input("members"));
    CHECK(checked == 30);
}

TEST(zmat_reference) {
    const char* const methods[] = {"zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd"};
    int checked = 0;
    bool all = true;

    for (const char* name : kCases) {
        const Bytes data = input(name);

        for (const char* m : methods) {
            if (!codec::has_method(m)) {
                all = false;                // a codec this build leaves out
                continue;
            }

            const std::string p = zm(std::string(name) + "." + m);

            if (!exists(p)) {
                continue;                   // zmat refuses some inputs (refused.txt)
            }

            const Bytes s = file(p);

            // zmat's xz streams carry an invalid stream-header checksum (the xz tool rejects them too)
            if (std::strcmp(m, "xz") == 0) {
                CHECK_THROWS(codec::decompress(m, s.data(), s.size()));
                continue;
            }

            codec::CodecOptions o;
            o.expected = data.size();
            CHECK(codec::decompress(m, s.data(), s.size(), o) == data);
            ++checked;
        }

        for (int mode = 1; mode <= 3; ++mode) {
            const std::string p = zm(std::string(name) + ".base64-" + std::to_string(mode));

            if (!exists(p)) {
                continue;
            }

            const Bytes want = file(p);
            CHECK(codec::compress("base64", data.data(), data.size(), mode) == want);
            CHECK(codec::decompress("base64", want.data(), want.size()) == data);
            ++checked;
        }
    }

    CHECK(checked >= (all ? 50 : 20));
}

TEST(xz_utils_reference) {
    if (!codec::has_method("xz")) {
        std::fprintf(stderr, "  (skipped: xz is not in this build)\n");
        return;
    }

    int checked = 0;

    for (const char* name : kCases) {
        const Bytes data = input(name);

        if (data.empty()) {
            continue;
        }

        const std::string base = jdtest::refdir() + "xz-utils/codec/" + name;
        const Bytes x = file(base + ".xz"), a = file(base + ".lzma"), l = file(base + ".lz");
        CHECK(codec::xz_decompress(x.data(), x.size()) == data);
        CHECK(codec::lzma_decompress(a.data(), a.size()) == data);
        CHECK(codec::lzip_decompress(l.data(), l.size()) == data);
        checked += 3;
    }

    CHECK(checked == 15);
}

TEST(zstd_reference) {
    const char* const kinds[] = {"l1", "l3", "l19", "l22", "nocheck", "long"};
    int checked = 0;

    for (const char* name : kCases) {
        const Bytes data = input(name);

        for (const char* k : kinds) {
            const Bytes z = file(jdtest::refdir() + "zstd/codec/" + name + "." + k + ".zst");
            CHECK(codec::zstd_decompress(z.data(), z.size()) == data);
            ++checked;
        }
    }

    // two frames around a skippable frame
    const Bytes mixed = input("mixed");
    Bytes both(mixed);
    both.insert(both.end(), mixed.begin(), mixed.end());
    const Bytes multi = file(jdtest::refdir() + "zstd/codec/multi.zst");
    CHECK(codec::zstd_decompress(multi.data(), multi.size()) == both);
    CHECK(checked == 36);
}

TEST(round_trips) {
    std::mt19937 rng(12345);
    Bytes data(3 << 20);

    // compressible: short runs of a small alphabet, with noise
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<std::uint8_t>((i / 7) % 13 + (rng() % 16 == 0 ? rng() % 256 : 0));
    }

    const char* const methods[] = {"zlib", "gzip", "base64", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd"};

    for (const char* m : methods) {
        if (!codec::has_method(m)) {
            CHECK_THROWS(codec::compress(m, data.data(), data.size()));   // left out of this build
            continue;
        }

        const Bytes c = codec::compress(m, data.data(), data.size());
        codec::CodecOptions o;
        o.expected = data.size();
        CHECK(codec::decompress(m, c.data(), c.size(), o) == data);

        if (std::strcmp(m, "base64") != 0) {
            CHECK(c.size() < data.size());
        }

        // empty stays empty
        CHECK(codec::compress(m, data.data(), 0).empty());
    }

    // levels
    for (int lv = 1; lv <= 9; lv += 4) {
        const Bytes z = codec::compress("zlib", data.data(), data.size(), lv);
        CHECK(codec::zlib_decompress(z.data(), z.size()) == data);
    }

    const Bytes z19 = codec::compress("zstd", data.data(), 100000, 19);
    CHECK(codec::zstd_decompress(z19.data(), z19.size()) == Bytes(data.begin(), data.begin() + 100000));
}

// incompressible data whose literals fill the symbol buffer (16000) exactly at the end: the final
// block must be the last thing before the checksum (a second, empty final block was once added)
TEST(final_block_at_buffer_boundary) {
    std::mt19937 rng(7);

    for (std::size_t n : {
                16000u, 32000u, 48000u, 15999u, 16001u
            }) {
        Bytes data(n);

        for (std::size_t i = 0; i < n; ++i) {
            data[i] = static_cast<std::uint8_t>(rng());
        }

        for (int lv = 1; lv <= 9; ++lv) {
            const Bytes z = codec::compress("zlib", data.data(), n, lv);
            CHECK(codec::zlib_decompress(z.data(), z.size()) == data);   // checks the Adler-32 too
            std::size_t used = 0;
            const Bytes raw = codec::inflate_raw(z.data() + 2, z.size() - 2, &used);
            CHECK(raw == data && used == z.size() - 6);                   // nothing after the final block
            const Bytes g = codec::compress("gzip", data.data(), n, lv);
            CHECK(codec::decompress("gzip", g.data(), g.size()) == data);
        }
    }
}

TEST(zstd_poor_blocks) {
    // blocks whose short matches hardly pay (searched less after the first one) between blocks that
    // compress well, at every level
    std::vector<std::uint8_t> x(std::size_t(3) << 20);
    std::uint32_t s = 12345;

    for (std::size_t k = 0; k < x.size(); ++k) {
        s = s * 1103515245u + 12345u;
        const std::size_t part = (k >> 18) % 3;
        x[k] = static_cast<std::uint8_t>(part == 0 ? (s >> 16) & 63 : part == 1 ? k >> 6 : (k % 7 < 5 ? (k >> 9) * 37 + k % 7 : s >> 16));
    }

    for (int level = 1; level <= 5; ++level) {
        const codec::Bytes z = codec::zstd_compress(x.data(), x.size(), level);
        CHECK(z.size() < x.size() * 2 / 3);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == x);
    }
}

TEST(unshuffle_sizes_and_lengths) {
    // the vector paths and their tails: every element size, short and odd lengths, unaligned addresses
    for (std::size_t es = 1; es <= 17; ++es) {
        for (std::size_t n = 0; n <= 133; ++n) {
            Bytes in(n * es + 1), want(n * es), out(n * es + 4, 0xA5);

            for (std::size_t i = 0; i < in.size(); ++i) {
                in[i] = static_cast<std::uint8_t>((i * 2654435761u) >> 13);
            }

            for (std::size_t u = 0; u < n; ++u) {
                for (std::size_t b = 0; b < es; ++b) {
                    want[u * es + b] = in[1 + b * n + u];
                }
            }

            codec::unshuffle_bytes(in.data() + 1, out.data() + 1, n, es);
            CHECK(std::equal(want.begin(), want.end(), out.begin() + 1));
            CHECK(out[0] == 0xA5 && out[n * es + 1] == 0xA5 && out[n * es + 3] == 0xA5);   // nothing outside
        }
    }
}

TEST(shuffle_sizes_and_lengths) {
    // as unshuffle_sizes_and_lengths; the last length is cut into ranges on several threads
    for (std::size_t es = 1; es <= 17; ++es) {
        for (std::size_t n = 0; n <= 134; ++n) {
            const std::size_t count = n == 134 ? (std::size_t(1) << 17) + 21 : n;
            Bytes in(count * es + 1), want(count * es), out(count * es + 4, 0xA5);

            for (std::size_t i = 0; i < in.size(); ++i) {
                in[i] = static_cast<std::uint8_t>((i * 2654435761u) >> 13);
            }

            for (std::size_t u = 0; u < count; ++u) {
                for (std::size_t b = 0; b < es; ++b) {
                    want[b * count + u] = in[1 + u * es + b];
                }
            }

            codec::shuffle_bytes(in.data() + 1, out.data() + 1, count, es);
            CHECK(std::equal(want.begin(), want.end(), out.begin() + 1));
            CHECK(out[0] == 0xA5 && out[count * es + 1] == 0xA5 && out[count * es + 3] == 0xA5);   // nothing outside
        }
    }
}

TEST(lz4_into_and_acceleration) {
    if (!codec::has_method("lz4")) {
        CHECK_THROWS(codec::lz4_bound(1));
        return;
    }

    Bytes x(300000);

    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<std::uint8_t>(i % 7 ? (i * i) >> 9 : i * 2654435761u >> 20);
    }

    for (int level : {
                0, -1, -8, -1000000, 9
            }) {
        const Bytes z = codec::lz4_compress(x.data(), x.size(), level);
        CHECK(codec::lz4_decompress(z.data(), z.size(), x.size()) == x);
        Bytes to(codec::lz4_bound(x.size()));
        to.resize(codec::lz4_compress_into(x.data(), x.size(), to.data(), to.size(), level));
        CHECK(to == z);
        CHECK_THROWS(codec::lz4_compress_into(x.data(), x.size(), to.data(), 10, level));
    }

    CHECK(codec::compress("lz4", x.data(), x.size(), -8) == codec::lz4_compress(x.data(), x.size(), -8));
    CHECK(codec::compress("lz4", x.data(), x.size(), 5) == codec::lz4_compress(x.data(), x.size()));   // no levels above 0
    CHECK(codec::compress("lz4hc", x.data(), x.size(), -8) == codec::lz4_compress(x.data(), x.size(), 8));
}

TEST(decompress_into_and_shuffle) {
    std::vector<double> x(1 << 20);

    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(i % 1000) * 0.5;
    }

    const std::uint8_t* raw = reinterpret_cast<const std::uint8_t*>(x.data());
    const std::size_t nb = x.size() * sizeof(double);
    Bytes sh(nb);
    codec::shuffle_bytes(raw, sh.data(), x.size(), sizeof(double));
    Bytes back(nb);
    codec::unshuffle_bytes(sh.data(), back.data(), x.size(), sizeof(double));
    CHECK(std::memcmp(back.data(), raw, nb) == 0);

    const Bytes z = codec::compress("zlib", sh.data(), sh.size());
    std::vector<double> y(x.size());
    CHECK(codec::zlib_decompress_into(z.data(), z.size(), reinterpret_cast<std::uint8_t*>(y.data()), nb, sizeof(double)));
    CHECK(y == x);

    const Bytes zs = codec::compress("zstd", raw, nb);
    std::vector<double> w(x.size());
    CHECK(codec::zstd_decompress_into(zs.data(), zs.size(), reinterpret_cast<std::uint8_t*>(w.data()), nb));
    CHECK(w == x);

    // zstd: several frames (8 MiB in), decoded on threads, unshuffled as they are copied
    const Bytes zsh = codec::compress("zstd", sh.data(), sh.size());
    std::size_t frames = 0;

    for (std::size_t k = 0; k + 4 <= zsh.size(); ++k) {
        frames += zsh[k] == 0x28 && zsh[k + 1] == 0xB5 && zsh[k + 2] == 0x2F && zsh[k + 3] == 0xFD;
    }

    CHECK(frames >= 2);
    std::vector<double> v(x.size());
    CHECK(codec::zstd_decompress_into(zsh.data(), zsh.size(), reinterpret_cast<std::uint8_t*>(v.data()), nb, sizeof(double)));
    CHECK(v == x);

    // and one small frame, through the serial path
    const Bytes small = codec::compress("zstd", sh.data(), 4096 * 8);
    Bytes sm(4096 * 8);
    codec::shuffle_bytes(raw, sm.data(), 4096, 8);
    const Bytes smz = codec::compress("zstd", sm.data(), sm.size());
    std::vector<double> u(4096);
    CHECK(codec::zstd_decompress_into(smz.data(), smz.size(), reinterpret_cast<std::uint8_t*>(u.data()), 4096 * 8, 8));
    CHECK(std::memcmp(u.data(), raw, 4096 * 8) == 0);
    (void)small;
}

TEST(errors) {
    const std::uint8_t junk[] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK_THROWS(codec::compress("blosc2zstd", junk, 8));
    CHECK_THROWS(codec::compress("nosuch", junk, 8));
    CHECK_THROWS(codec::decompress("zlib", junk, 8));
    CHECK_THROWS(codec::decompress("zstd", junk, 8));
    CHECK_THROWS(codec::decompress("base64", junk, 3));
    CHECK(!codec::has_method("blosc2lz4"));
    CHECK(codec::has_method("zlib") && codec::has_method("gzip") && codec::has_method("zstd") && codec::has_method("base64"));

    bool bad = false;

    try {
        codec::decompress("gzip", junk, 8);
    } catch (const codec::BadData&) {
        bad = true;
    }

    CHECK(bad);
}

namespace {

/** @brief The plain one-character-at-a-time encoder with zmat's line rules: the oracle */
Bytes b64_oracle(const Bytes& in, int mode) {
    static const char t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    Bytes o;
    std::size_t line = 0, i = 0;

    for (; i + 3 <= in.size(); i += 3) {
        const std::uint32_t v = (in[i] << 16) | (in[i + 1] << 8) | in[i + 2];

        for (int s = 18; s >= 0; s -= 6) {
            o.push_back(static_cast<std::uint8_t>(t[(v >> s) & 63]));
        }

        line += 4;

        if (mode > 1 && line >= 72) {
            o.push_back('\n');
            line = 0;
        }
    }

    if (i < in.size()) {
        const std::uint32_t v = (in[i] << 16) | (i + 1 < in.size() ? in[i + 1] << 8 : 0);
        o.push_back(static_cast<std::uint8_t>(t[(v >> 18) & 63]));
        o.push_back(static_cast<std::uint8_t>(t[(v >> 12) & 63]));
        o.push_back(i + 1 < in.size() ? static_cast<std::uint8_t>(t[(v >> 6) & 63]) : '=');
        o.push_back('=');
        line += 4;
    }

    if (mode > 2 && line) {
        o.push_back('\n');
    }

    return o;
}

} // namespace

TEST(base64_every_length) {
    std::mt19937 rng(7);

    for (std::size_t n = 0; n < 400; ++n) {
        Bytes d(n);

        for (std::size_t i = 0; i < n; ++i) {
            d[i] = static_cast<std::uint8_t>(rng());
        }

        for (int mode = 1; mode <= 3; ++mode) {
            const Bytes e = codec::base64_encode(d.data(), d.size(), mode);
            CHECK(e == b64_oracle(d, mode));

            if (n) {
                CHECK(codec::base64_decode(e.data(), e.size()) == d);
            }
        }

        // other characters are skipped: CRLF line breaks and spaces
        if (n) {
            const Bytes e = codec::base64_encode(d.data(), d.size(), 1);
            Bytes noisy;

            for (std::size_t i = 0; i < e.size(); ++i) {
                noisy.push_back(e[i]);

                if (i % 5 == 4) {
                    noisy.push_back(i % 2 ? ' ' : '\r');
                    noisy.push_back('\n');
                }
            }

            CHECK(codec::base64_decode(noisy.data(), noisy.size()) == d);
        }
    }

    const std::string bad1 = "QQ==QQ==", bad2 = "QQ=A", bad3 = "QUJ";
    CHECK_THROWS(codec::base64_decode(reinterpret_cast<const std::uint8_t*>(bad1.data()), bad1.size()));
    CHECK_THROWS(codec::base64_decode(reinterpret_cast<const std::uint8_t*>(bad2.data()), bad2.size()));
    CHECK_THROWS(codec::base64_decode(reinterpret_cast<const std::uint8_t*>(bad3.data()), bad3.size()));
    const std::string ok = "QUJD";
    const Bytes abc = codec::base64_decode(reinterpret_cast<const std::uint8_t*>(ok.data()), ok.size());
    CHECK(std::string(abc.begin(), abc.end()) == "ABC");
}

TEST(parallel_inflate_chance_marks) {
    // data full of the full-flush mark 00 00 FF FF: stored (level 0) it appears in the stream as is,
    // so the parallel inflate meets many false starts; every stream must still decode exactly
    std::mt19937 rng(5);
    Bytes data(12 << 20);

    for (std::size_t k = 0; k < data.size(); ++k) {
        data[k] = static_cast<std::uint8_t>(rng());
    }

    for (std::size_t k = 0; k + 4 < data.size(); k += 997 + rng() % 5000) {
        data[k] = 0;
        data[k + 1] = 0;
        data[k + 2] = 0xFF;
        data[k + 3] = 0xFF;
    }

    const int levels[] = {0, 1, 6};
    const std::size_t blocks[] = {0, std::size_t(256) << 10, std::size_t(3) << 20, data.size()};

    for (int lv : levels) {
        for (std::size_t bs : blocks) {
            codec::ParallelOptions o;
            o.level = lv;
            o.blocksize = bs;
            const Bytes z = codec::zlib_compress(data.data(), data.size(), o);
            Bytes out(data.size());
            CHECK(codec::zlib_decompress_into(z.data(), z.size(), out.data(), out.size()));
            CHECK(out == data);
            CHECK(codec::zlib_decompress(z.data(), z.size()) == data);
            const Bytes g = codec::gzip_compress(data.data(), data.size(), o);
            CHECK(codec::gzip_decompress(g.data(), g.size()) == data);
        }
    }

    // shuffled, highly compressible doubles (where chance marks broke the chain before)
    std::vector<double> x(1 << 21);

    for (std::size_t k = 0; k < x.size(); ++k) {
        x[k] = static_cast<double>(k % 4096) * 0.25 + std::sin(static_cast<double>(k) * 1e-3);
    }

    const std::size_t nb = x.size() * 8;
    Bytes sh(nb);
    codec::shuffle_bytes(reinterpret_cast<const std::uint8_t*>(x.data()), sh.data(), x.size(), 8);
    const Bytes z = codec::zlib_compress(sh.data(), nb);
    std::vector<double> y(x.size());
    CHECK(codec::zlib_decompress_into(z.data(), z.size(), reinterpret_cast<std::uint8_t*>(y.data()), nb, 8));
    CHECK(y == x);
}

JDAI_TEST_MAIN

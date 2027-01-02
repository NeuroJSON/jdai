// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file test_codec_more.cpp  @brief Tests of paths the other suites do not reach (coverage) */

// The codecs' error paths, from hand-made DEFLATE, zlib, gzip and zstd streams (each one damaged
// in one specific way), plus the size limits, the parallel paths and the rarer encoder choices.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>

#include "check.hpp"
#include "jdai/jdai.hpp"

using namespace jdai;
using codec::Bytes;

namespace {

/** @brief An LSB-first bit writer (DEFLATE and the zstd forward bit streams) */
struct Bits {
    Bytes b;
    int n = 0;

    void put(std::uint32_t v, int k) {
        for (int i = 0; i < k; ++i, ++n) {
            if (n % 8 == 0) {
                b.push_back(0);
            }

            b.back() = static_cast<std::uint8_t>(b.back() | (((v >> i) & 1u) << (n % 8)));
        }
    }

    /** @brief A Huffman code, most significant bit first (DEFLATE's order for codes) */
    void code(std::uint32_t c, int len) {
        for (int i = len - 1; i >= 0; --i) {
            put((c >> i) & 1u, 1);
        }
    }

    /** @brief A fixed-Huffman literal/length symbol (RFC 1951 3.2.6) */
    void fixed_lit(int s) {
        if (s < 144) {
            code(0x30 + s, 8);
        } else if (s < 256) {
            code(0x190 + s - 144, 9);
        } else if (s < 280) {
            code(s - 256, 7);
        } else {
            code(0xC0 + s - 280, 8);
        }
    }
};

Bytes str(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

Bytes cat(Bytes a, const Bytes& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Bytes pad(Bytes a, std::size_t k) {
    a.resize(a.size() + k, 0);
    return a;
}

/** @brief Append a copy of d[at, at + k) to d (a range insert from the vector itself is undefined) */
void again(Bytes& d, std::size_t at, std::size_t k) {
    const Bytes piece(d.begin() + static_cast<long>(at), d.begin() + static_cast<long>(at + k));
    d.insert(d.end(), piece.begin(), piece.end());
}

void le(Bytes& o, std::uint64_t v, int k) {
    for (int i = 0; i < k; ++i) {
        o.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
    }
}

bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const codec::BadData&) {
        return true;
    } catch (...) {
        return false;                       // a different exception is a failure too
    }

    return false;
}

Bytes noise(std::size_t n, std::uint32_t seed, int alphabet = 256) {
    std::mt19937 rng(seed);
    Bytes d(n);

    for (std::size_t i = 0; i < n; ++i) {
        d[i] = static_cast<std::uint8_t>(rng() % static_cast<std::uint32_t>(alphabet));
    }

    return d;
}

/** @brief Compressible: short runs of a small alphabet, with noise */
Bytes mixed(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Bytes d(n);

    for (std::size_t i = 0; i < n; ++i) {
        d[i] = static_cast<std::uint8_t>((i / 7) % 13 + (rng() % 16 == 0 ? rng() % 256 : 0));
    }

    return d;
}

// ---- zstd frames by hand ----

/** @brief A frame header: no content size, no checksum, a window descriptor */
Bytes zhead(std::uint8_t fhd = 0) {
    Bytes f;
    le(f, 0xFD2FB528u, 4);
    f.push_back(fhd);

    if (!(fhd & 0x20)) {
        f.push_back(0);                     // the window descriptor
    }

    return f;
}

Bytes zblock(int type, const Bytes& body, bool last = true, std::size_t size = SIZE_MAX) {
    Bytes o;
    le(o, (last ? 1u : 0u) | static_cast<std::uint32_t>(type) << 1 | static_cast<std::uint32_t>(size == SIZE_MAX ? body.size() : size) << 3, 3);
    return cat(o, body);
}

/** @brief One frame of one compressed block with this content */
Bytes zc(const Bytes& content) {
    return cat(zhead(), zblock(2, content));
}

/** @brief A frame: 8 raw bytes "ABCDEFGH" (so matches have history), then a compressed block */
Bytes zc8(const Bytes& content) {
    return cat(cat(zhead(), zblock(0, str("ABCDEFGH"), false)), zblock(2, content));
}

/** @brief A compressed literals header (type 2 or 3) */
Bytes lith(int type, int sf, std::uint64_t regen, std::uint64_t comp) {
    const int w = sf < 2 ? 10 : sf == 2 ? 14 : 18, hdr = sf < 2 ? 3 : sf == 2 ? 4 : 5;
    Bytes o;
    le(o, static_cast<std::uint64_t>(type) | static_cast<std::uint64_t>(sf) << 2 | regen << 4 | comp << (4 + w), hdr);
    return o;
}

/** @brief Compressed literals (one stream) with this tree and stream data, then no sequences */
Bytes huflit(std::uint64_t regen, const Bytes& rest, int sf = 0) {
    return cat(cat(lith(2, sf, regen, rest.size()), rest), Bytes{0});
}

bool zbad(const Bytes& z, std::size_t limit = 0) {
    return throws([&] {
        codec::zstd_decompress(z.data(), z.size(), limit);
    });
}

} // namespace

// ----------------------------------------------------------------------
// zstd: the decoder
// ----------------------------------------------------------------------

TEST(zstd_valid_hand_made) {
    // RLE literals, no sequences
    const Bytes rle = zc(Bytes{0x01 | 5 << 3, 'a', 0});
    CHECK(codec::zstd_decompress(rle.data(), rle.size()) == str("aaaaa"));

    // RLE sequence tables (LL 0, OF 0, ML 0: a repeat offset), then a block that repeats all tables
    const Bytes seq = Bytes{0x00, 0x01, 0x54, 0, 0, 0, 0x01};
    const Bytes rep = Bytes{0x00, 0x01, 0xFC, 0x01};
    const Bytes two = cat(cat(cat(zhead(), zblock(0, str("ABCDEFGH"), false)), zblock(2, seq, false)), zblock(2, rep));
    CHECK(codec::zstd_decompress(two.data(), two.size()) == str("ABCDEFGHEFGGGG"));

    // a one-symbol Huffman stream
    const Bytes h = zc(huflit(1, Bytes{0x80, 0x10, 0x03}));
    CHECK(codec::zstd_decompress(h.data(), h.size()) == Bytes{1});

    // limits per block type
    const Bytes rleblk = cat(zhead(), zblock(1, Bytes{'q'}, true, 10));
    CHECK(codec::zstd_decompress(rleblk.data(), rleblk.size()) == Bytes(10, 'q'));
    CHECK(zbad(rleblk, 5));
    const Bytes raw = cat(zhead(), zblock(0, Bytes(10, 'r')));
    CHECK(zbad(raw, 5));
    const Bytes lit10 = zc(Bytes{0x01 | 10 << 3, 'a', 0});
    CHECK(zbad(lit10, 5));

    // into: fewer bytes than the room, and empty
    Bytes dst(20);
    CHECK(!codec::zstd_decompress_into(rle.data(), rle.size(), dst.data(), 20));
    const Bytes empty = codec::zstd_compress(dst.data(), 0);
    CHECK(codec::zstd_decompress_into(empty.data(), empty.size(), dst.data(), 0));
    CHECK(codec::zstd_decompress(empty.data(), empty.size()).empty());
}

TEST(zstd_bad_literals) {
    CHECK(zbad(cat(zhead(), zblock(2, Bytes()))));          // no literals section
    CHECK(zbad(zc(Bytes{0x04})));                           // 2-byte raw header, truncated
    CHECK(zbad(zc(Bytes{0x0C})));                           // 3-byte raw header, truncated
    CHECK(zbad(zc(Bytes{0x08})));                           // a raw literal missing
    CHECK(zbad(zc(Bytes{0x01})));                           // the RLE byte missing
    CHECK(zbad(zc(Bytes{0x0D, 0xD4, 48, 'z', 0})));          // 200000 RLE literals
    CHECK(zbad(zc(Bytes{0x0E, 0, 0})));                     // a 5-byte Huffman header, truncated
    CHECK(zbad(zc(cat(lith(2, 3, 200000, 0), Bytes{0}))));  // regenerated size above a block
    CHECK(zbad(zc(cat(lith(3, 0, 4, 0), Bytes{0}))));       // a treeless block with no tree before

    // Huffman trees
    CHECK(zbad(zc(huflit(1, Bytes()))));                    // no tree
    CHECK(zbad(zc(huflit(1, Bytes{0x80, 0xC0}))));          // weight 12
    CHECK(zbad(zc(huflit(1, Bytes{0x80, 0x00}))));          // no symbols
    CHECK(zbad(zc(huflit(1, Bytes{0x81, 0x31}))));          // weights 3, 1: no complete tree
    CHECK(zbad(zc(huflit(1, Bytes{0x81, 0xBB}))));          // 12-bit codes
    CHECK(zbad(zc(huflit(1, Bytes{0xFF}))));                // 128 weights, 64 bytes missing
    CHECK(zbad(zc(huflit(1, Bytes{0x00}))));                // an FSE tree of 0 bytes
    CHECK(zbad(zc(huflit(1, Bytes{0x02, 0xF0, 0x03}))));    // FSE weights: a table and no stream
    CHECK(zbad(zc(huflit(1, Bytes{0x04, 0xF0, 0x03, 0x00, 0x80}))));   // weights that never end
    CHECK(zbad(zc(huflit(1, Bytes{0x80, 0x10, 0x07}))));    // a stream with a bit left over

    // four streams
    CHECK(zbad(zc(huflit(4, Bytes{0x80, 0x10, 0, 0}, 1))));                      // no jump table
    CHECK(zbad(zc(huflit(4, Bytes{0x80, 0x10, 0xFF, 0xFF, 0, 0, 0, 0, 1}, 1)))); // past its data
    CHECK(zbad(zc(huflit(1, Bytes{0x80, 0x10, 0, 0, 0, 0, 0, 0, 1}, 1))));       // 1 literal, 4 streams
}

TEST(zstd_bad_sequences) {
    CHECK(zbad(zc(Bytes{0x08, 'x'})));                      // no sequences section
    CHECK(zbad(zc(Bytes{0x00, 0x80})));                     // a 2-byte count, truncated
    CHECK(zbad(zc(Bytes{0x00, 0xFF, 0x00})));               // a 3-byte count, truncated
    CHECK(zbad(zc(Bytes{0x00, 0x01})));                     // no modes
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x01})));               // reserved mode bits
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x40, 36})));           // RLE literal-length code 36
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0xC0})));               // a repeated table that does not exist
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x80})));               // an FSE table with no description
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x80, 0x05})));         // FSE accuracy 10
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x00, 0x00})));         // a bit stream ending in a zero byte
    CHECK(zbad(zc(Bytes{0x00, 0x00, 0xAA})));               // bytes after a block without sequences

    // an FSE description of zero-probability symbols only (too many, never complete)
    Bits d;
    d.put(0, 4);
    d.put(1, 5);

    for (int k = 0; k < 12; ++k) {
        d.put(3, 2);
    }

    d.put(0, 2);
    CHECK(zbad(zc(cat(Bytes{0x00, 0x01, 0x80}, cat(d.b, Bytes{0x01})))));

    // offset code 25 (an unchecked reload in the fast loop), then a match before the frame
    Bytes far = Bytes{0x00, 0x01, 0x54, 0, 25, 0};
    far.resize(far.size() + 39, 0xFF);
    far.push_back(0x01);
    CHECK(zbad(zc(far)));

    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x54, 0, 1, 0, 0x03})));        // repeat offset 0
    CHECK(zbad(zc(Bytes{0x00, 0x01, 0x54, 5, 0, 0, 0x01})));        // 5 literals of none
    CHECK(zbad(zc8(Bytes{0x00, 0x02, 0x54, 0, 0, 52, 0, 0, 0, 0, 0x01})));   // 2 x 65539 bytes
    CHECK(zbad(zc8(Bytes{0x00, 0x01, 0x54, 0, 0, 0, 0x03})));       // a bit left over
    CHECK(zbad(zc8(Bytes{0x0D, 0x00, 32, 'z', 0x01, 0x54, 0, 0, 0, 0x01})));  // 3 + 131072 bytes
}

TEST(zstd_bad_frames) {
    Bytes m;
    le(m, 0xFD2FB528u, 4);
    CHECK(zbad(m));                                          // no header
    CHECK(zbad(cat(m, Bytes{0x08, 0, 0, 0, 0})));            // reserved bit
    CHECK(zbad(cat(m, Bytes{0xC0, 0, 1, 2})));               // an 8-byte content size, truncated
    CHECK(zbad(cat(cat(m, Bytes{0x01, 0, 5}), zblock(0, str("abc")))));  // a dictionary
    CHECK(zbad(cat(zhead(), Bytes{1, 0})));                  // a truncated block header
    CHECK(zbad(cat(zhead(), Bytes{0x07, 0, 0, 0})));         // reserved block type
    CHECK(zbad(cat(zhead(), zblock(0, Bytes(4, 0), true, 131073))));    // a block above 128 KiB
    CHECK(zbad(cat(zhead(), Bytes{0x03, 0, 0})));            // an RLE block without its byte
    CHECK(zbad(cat(zhead(), zblock(0, Bytes(2, 0), true, 10))));        // a truncated raw block

    // content size and checksum
    CHECK(zbad(cat(cat(m, Bytes{0x20, 5}), zblock(0, str("abc")))));
    const Bytes chk = cat(zhead(0x04), zblock(0, str("abcdef")));
    CHECK(zbad(chk));                                        // checksum missing
    CHECK(zbad(cat(chk, Bytes{1, 2, 3, 4})));                // checksum wrong

    // skippable frames and trailing bytes
    const Bytes ok = codec::zstd_compress(reinterpret_cast<const std::uint8_t*>("hello"), 5);
    Bytes skip;
    le(skip, 0x184D2A50u, 4);
    CHECK(zbad(cat(ok, skip)));                              // a skippable magic only
    Bytes skip2 = skip;
    le(skip2, 100, 4);
    CHECK(zbad(cat(ok, skip2)));                             // content shorter than its length
    CHECK(zbad(cat(ok, Bytes{0x28, 0xB5})));                 // 2 bytes after a frame
    Bytes skip3 = skip;
    le(skip3, 3, 4);
    const Bytes good = cat(cat(skip3, Bytes{1, 2, 3}), ok);
    CHECK(codec::zstd_decompress(good.data(), good.size()) == str("hello"));
}

TEST(zstd_parallel_frames) {
    jdai::set_threads(4);
    const Bytes data = mixed(3 << 20, 11);                   // level 1: frames of 1 MiB
    const Bytes z = codec::zstd_compress(data.data(), data.size(), 1);
    CHECK(codec::zstd_decompress(z.data(), z.size()) == data);
    CHECK(throws([&] {
        codec::zstd_decompress(z.data(), z.size(), data.size() - 1);
    }));

    Bytes out(data.size());
    CHECK(codec::zstd_decompress_into(z.data(), z.size(), out.data(), out.size()));
    CHECK(out == data);
    // wrong sizes: the parallel path declines, the serial one reports
    CHECK(throws([&] {
        codec::zstd_decompress_into(z.data(), z.size(), out.data(), out.size() - 8);
    }));
    CHECK(!codec::zstd_decompress_into(z.data(), z.size(), out.data(), out.size() - 8, 8));
    CHECK(throws([&] {
        codec::zstd_decompress_into(z.data(), z.size(), out.data(), out.size() - 3, 8);
    }));

    // a damaged checksum in the first frame: found on a thread, reported by the serial decoder
    std::size_t second = 0;

    for (std::size_t k = 4; k + 4 <= z.size(); ++k) {
        if (z[k] == 0x28 && z[k + 1] == 0xB5 && z[k + 2] == 0x2F && z[k + 3] == 0xFD) {
            second = k;
            break;
        }
    }

    CHECK(second > 0);
    Bytes bad = z;
    bad[second - 1] ^= 0x55;
    CHECK(zbad(bad));
    jdai::set_threads(0);
}

// ----------------------------------------------------------------------
// zstd: the encoder's rarer choices
// ----------------------------------------------------------------------

// blocks that end where the runs of a shuffled array do: the same data, and smaller, also in several frames
TEST(zstd_planes) {
    for (std::size_t count : {
                5000u, 40000u, 300000u, 1000003u
            }) {
        Bytes raw(count * 4), d(count * 4);
        const Bytes low = noise(count, 5), mid = noise(count, 6, 24), high = noise(count, 7, 3);

        for (std::size_t i = 0; i < count; ++i) {
            raw[4 * i] = low[i];
            raw[4 * i + 1] = mid[i];
            raw[4 * i + 2] = high[i];
            raw[4 * i + 3] = 63;
        }

        codec::shuffle_bytes(raw.data(), d.data(), count, 4);

        for (int lv : {
                    1, 3, 4, 9
                }) {
            const Bytes z = codec::zstd_compress(d.data(), d.size(), lv, count), y = codec::zstd_compress(d.data(), d.size(), lv);
            CHECK(codec::zstd_decompress(z.data(), z.size()) == d);
            CHECK(z.size() <= y.size());
            Bytes back(raw.size());
            CHECK(codec::zstd_decompress_into(z.data(), z.size(), back.data(), back.size(), 4) && back == raw);
        }
    }

    // run lengths that mean nothing for the data
    const Bytes m = mixed(300000, 4);

    for (std::size_t plane : {
                1u, 4096u, 131072u, 131073u, 299999u, 300000u, 400000u
            }) {
        const Bytes z = codec::zstd_compress(m.data(), m.size(), 3, plane);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == m);
    }
}

TEST(zstd_encoder_paths) {
    // level 1 (no hash chains) over data with long and short matches
    const Bytes m = mixed(300000, 3);

    for (int lv : {
                1, 2, 9
            }) {
        const Bytes z = codec::zstd_compress(m.data(), m.size(), lv);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == m);
    }

    // random bytes: literals that Huffman codes do not shrink; and 16 equally likely symbols
    for (int alpha : {
                256, 16, 4
            }) {
        Bytes r = noise(5000, 9, alpha);
        again(r, 0, 2000);                                   // one match, so the block is compressed
        const Bytes z = codec::zstd_compress(r.data(), r.size(), 3);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == r);
    }

    // literals of one byte value (RLE literals, 1000 and 6000 of them): a random block, then
    // pieces of it joined by 'a'
    for (std::size_t piece : {
                100u, 20u
            }) {
        Bytes d = noise(std::size_t(128) << 10, 17);

        for (std::size_t k = 0; k < 120000 / piece; ++k) {
            again(d, k * piece, piece);
            d.push_back('a');
        }

        const Bytes z = codec::zstd_compress(d.data(), d.size(), 9);   // (level 3 leaves a few other literals)
        CHECK(codec::zstd_decompress(z.data(), z.size()) == d);
    }

    // literals without matches that Huffman codes would shrink, but whose tree costs too much:
    // graded frequencies over all 256 values (some seeds give an FSE-coded tree of about 90 bytes,
    // which, with the jump table, leaves too little gain) ...
    for (std::uint32_t seed = 0; seed < 40; ++seed) {
        std::mt19937 rng(seed);
        const int p0 = static_cast<int>(rng() % 20), k10 = 26 + static_cast<int>(rng() % 6);
        Bytes d;

        for (int s = 0; s < 256; ++s) {
            const bool absent = static_cast<int>(rng() % 100) < p0 && s != 255;
            const int f = static_cast<int>(std::exp((rng() % 1000) / 1000.0 * k10 / 10.0));

            if (!absent) {
                d.insert(d.end(), static_cast<std::size_t>(std::max(f, 1)), static_cast<std::uint8_t>(s));
            }
        }

        for (std::size_t i = d.size(); i > 1; --i) {
            std::swap(d[i - 1], d[rng() % i]);
        }

        const Bytes z = codec::zstd_compress(d.data(), d.size(), 3);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == d);
    }

    // ... and 192 values of equal weight (no FSE-coded tree) plus one 64 times as common: too many
    // weights for a direct tree
    {
        std::mt19937 rng(1);
        Bytes d;

        for (int s = 0; s < 192; ++s) {
            d.insert(d.end(), 5, static_cast<std::uint8_t>(s));
        }

        d.insert(d.end(), 320, 192);

        for (std::size_t i = d.size(); i > 1; --i) {
            std::swap(d[i - 1], d[rng() % i]);
        }

        const Bytes z = codec::zstd_compress(d.data(), d.size(), 3);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == d);
    }

    // more than 0x7F00 sequences in a block: 4-byte tokens taken from random places of a random block
    {
        std::mt19937 rng(23);
        Bytes d = noise(std::size_t(128) << 10, 29);
        const std::size_t first = d.size();

        for (std::size_t k = 0; k < 32768; ++k) {
            const std::size_t at = rng() % (first - 4);
            again(d, at, 4);
        }

        const Bytes z = codec::zstd_compress(d.data(), d.size(), 19);
        CHECK(codec::zstd_decompress(z.data(), z.size()) == d);
    }
}

// ----------------------------------------------------------------------
// DEFLATE, zlib, gzip
// ----------------------------------------------------------------------

namespace {

bool raw_bad(const Bytes& s, std::size_t limit = 0) {
    return throws([&] {
        std::size_t used = 0;
        codec::inflate_raw(s.data(), s.size(), &used, limit);
    });
}

/** @brief A dynamic block header with these code-length code lengths (in kClOrder order) */
Bits dyn(int nlit, int ndist, const std::vector<int>& cl) {
    Bits b;
    b.put(1, 1);
    b.put(2, 2);
    b.put(static_cast<std::uint32_t>(nlit - 257), 5);
    b.put(static_cast<std::uint32_t>(ndist - 1), 5);
    b.put(static_cast<std::uint32_t>(cl.size() - 4), 4);

    for (int v : cl) {
        b.put(static_cast<std::uint32_t>(v), 3);
    }

    return b;
}

} // namespace

TEST(inflate_bad_streams) {
    // fixed blocks: invalid length and distance symbols, a distance before the data; each short
    // (the careful loop) and with input to spare (the fast loop)
    for (int spare : {
                0, 32
            }) {
        Bits a;
        a.put(1, 1);
        a.put(1, 2);
        a.fixed_lit(286);
        CHECK(raw_bad(pad(a.b, spare)));

        Bits b;
        b.put(1, 1);
        b.put(1, 2);
        b.fixed_lit('x');
        b.fixed_lit(257);
        b.code(30, 5);
        CHECK(raw_bad(pad(b.b, spare)));

        Bits c;
        c.put(1, 1);
        c.put(1, 2);
        c.fixed_lit(257);
        c.code(0, 5);
        CHECK(raw_bad(pad(c.b, spare)));
    }

    // the end of the input
    CHECK(raw_bad(Bytes{0x03}));                             // a fixed block that runs out
    {
        Bytes h = dyn(257, 1, std::vector<int>(19, 0)).b;      // a dynamic header that runs out
        h.resize(3);
        CHECK(raw_bad(h));
    }
    CHECK(raw_bad(Bytes{0x01, 100, 0, 0x9B, 0xFF, 1, 2, 3})); // a stored block of 100, 3 there

    // dynamic headers
    CHECK(raw_bad(pad(dyn(287, 1, {0, 0, 0, 0}).b, 16)));    // 287 literal codes
    {
        Bits b = dyn(257, 1, {1, 1, 0, 0});                  // 16: '0', 17: '1'
        b.code(0, 1);                                        // a repeat first
        CHECK(raw_bad(pad(b.b, 16)));
    }
    {
        Bits b = dyn(257, 1, {0, 1, 1, 0});                  // 17: '0', 18: '1'
        b.code(1, 1);
        b.put(127, 7);
        b.code(1, 1);
        b.put(127, 7);                                       // 276 lengths of 258
        CHECK(raw_bad(pad(b.b, 16)));
    }
    {
        Bits b = dyn(257, 1, {0, 1, 1, 0});
        b.code(1, 1);
        b.put(127, 7);
        b.code(1, 1);
        b.put(109, 7);                                       // 258 zeros: no end code
        CHECK(raw_bad(pad(b.b, 16)));
    }
    {
        Bits b = dyn(257, 1, {1, 0, 0, 0, 1});               // 8: '0', 16: '1'
        b.code(0, 1);                                        // length 8, then 257 copies of it

        for (int k = 0; k < 42; ++k) {
            b.code(1, 1);
            b.put(3, 2);
        }

        b.code(1, 1);
        b.put(2, 2);
        CHECK(raw_bad(pad(b.b, 16)));                        // 258 codes of 8 bits: too many
    }

    // the size limit
    const Bytes data = mixed(5000, 2);
    Bytes stored;
    codec::deflate_raw(data.data(), data.size(), 0, true, stored);
    CHECK(raw_bad(stored, 100));
    Bytes packed;
    codec::deflate_raw(data.data(), data.size(), 6, true, packed);
    CHECK(raw_bad(packed, 100));
    std::size_t used = 0;
    CHECK(codec::inflate_raw(packed.data(), packed.size(), &used, data.size()) == data);
}

TEST(zlib_gzip_containers) {
    const Bytes data = mixed(20000, 4);
    const Bytes z = codec::compress("zlib", data.data(), data.size());
    Bytes out(data.size() + 10);

    // a preset dictionary
    const Bytes dict = {0x78, 0x20, 0, 0, 0, 0};
    CHECK(throws([&] {
        codec::zlib_decompress(dict.data(), dict.size());
    }));
    CHECK(throws([&] {
        codec::zlib_decompress_into(dict.data(), dict.size(), out.data(), 4);
    }));

    // no checksum, a wrong checksum, a different size
    const Bytes cut(z.begin(), z.end() - 4);
    CHECK(throws([&] {
        codec::zlib_decompress(cut.data(), cut.size());
    }));
    CHECK(throws([&] {
        codec::zlib_decompress_into(cut.data(), cut.size(), out.data(), data.size());
    }));
    Bytes wrong = z;
    wrong.back() ^= 1;
    CHECK(throws([&] {
        codec::zlib_decompress(wrong.data(), wrong.size());
    }));
    CHECK(throws([&] {
        codec::zlib_decompress_into(wrong.data(), wrong.size(), out.data(), data.size());
    }));
    CHECK(!codec::zlib_decompress_into(z.data(), z.size(), out.data(), data.size() + 10));
    CHECK(codec::zlib_decompress_into(z.data(), z.size(), out.data(), data.size()));
    CHECK(Bytes(out.begin(), out.begin() + static_cast<long>(data.size())) == data);
    CHECK(codec::decompress("zlib", z.data(), 0).empty());

    // gzip: every optional header field
    Bytes g = {0x1F, 0x8B, 8, 4 | 8 | 16 | 2, 0, 0, 0, 0, 0, 3};
    le(g, 3, 2);
    g.insert(g.end(), {'x', 'y', 'z'});
    g.insert(g.end(), {'n', 'a', 'm', 'e', 0});
    g.insert(g.end(), {'c', 0});
    g.insert(g.end(), {0, 0});                               // the header CRC (not checked)
    codec::deflate_raw(data.data(), data.size(), 6, true, g);
    le(g, codec::crc32(data.data(), data.size()), 4);
    le(g, data.size(), 4);
    CHECK(codec::gzip_decompress(g.data(), g.size()) == data);
    Bytes gw = g;
    gw[gw.size() - 5] ^= 1;
    CHECK(throws([&] {
        codec::gzip_decompress(gw.data(), gw.size());
    }));

    // a file name without its end
    Bytes gn = {0x1F, 0x8B, 8, 8, 0, 0, 0, 0, 0, 3};
    gn.resize(18, 'n');
    CHECK(throws([&] {
        codec::gzip_decompress(gn.data(), gn.size());
    }));
}

TEST(deflate_parallel_paths) {
    jdai::set_threads(4);
    CHECK(codec::zlibmt_block_bytes(0) == std::size_t(256) << 10);
    CHECK(codec::zlibmt_block_bytes(std::size_t(16) << 20) == std::size_t(1) << 20);
    CHECK(codec::zlibmt_block_bytes(std::size_t(1) << 30) == std::size_t(4) << 20);

    // Adler-32 in 4 MiB pieces on threads
    const Bytes big = noise(std::size_t(9) << 20, 31);
    CHECK(codec::adler32_parallel(big.data(), big.size(), 3) == codec::adler32(big.data(), big.size()));

    const std::size_t old = codec::set_parallel_inflate_min(std::size_t(64) << 10);

    // a parallel inflate over the limit
    codec::ParallelOptions o;
    o.level = 1;
    o.blocksize = std::size_t(512) << 10;
    const Bytes data = mixed(std::size_t(6) << 20, 8);
    const Bytes z = codec::zlib_compress(data.data(), data.size(), o);
    CHECK(raw_bad(Bytes(z.begin() + 2, z.end()), std::size_t(2) << 20));
    CHECK(codec::zlib_decompress(z.data(), z.size()) == data);

    // a shuffled payload whose pieces do not line up with the element ranges
    std::vector<double> x(std::size_t(1) << 19);

    for (std::size_t k = 0; k < x.size(); ++k) {
        x[k] = static_cast<double>(k % 777) * 0.125;
    }

    const std::size_t nb = x.size() * 8;
    Bytes sh(nb);
    codec::shuffle_bytes(reinterpret_cast<const std::uint8_t*>(x.data()), sh.data(), x.size(), 8);
    o.blocksize = 300000;
    const Bytes zs = codec::zlib_compress(sh.data(), nb, o);
    std::vector<double> y(x.size());
    CHECK(codec::zlib_decompress_into(zs.data(), zs.size(), reinterpret_cast<std::uint8_t*>(y.data()), nb, 8));
    CHECK(y == x);

    codec::set_parallel_inflate_min(old);
    jdai::set_threads(0);
}

// ----------------------------------------------------------------------
// LZ4, .lzma, .lzip, .xz
// ----------------------------------------------------------------------

TEST(lz_family_errors) {
    if (!codec::has_method("lz4")) {
        std::fprintf(stderr, "  (skipped: lz4 is not in this build)\n");
        return;
    }

    const Bytes data = mixed(100000, 5);
    std::uint8_t one = 0;                              // (not const: GCC 4.8 and 5 then take it for a constant in the lambdas)
    const std::size_t huge = std::size_t(0x7F000000);   // above LZ4_MAX_INPUT_SIZE: refused before reading
    CHECK(throws([&] {
        codec::lz4_compress(&one, huge);
    }));
    CHECK(throws([&] {
        codec::lz4_decompress(&one, huge);
    }));

    // LZ4: a block that decodes to far more than 4 times its size (found by growing), and junk
    const Bytes zeros(200000, 0);
    const Bytes l4 = codec::lz4_compress(zeros.data(), zeros.size());
    CHECK(codec::lz4_decompress(l4.data(), l4.size()) == zeros);
    const Bytes junk = {0xF0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(throws([&] {
        codec::lz4_decompress(junk.data(), junk.size());
    }));
    (void)data;
}

TEST(lzma_family_errors) {
    if (!codec::has_method("lzma")) {
        std::fprintf(stderr, "  (skipped: lzma is not in this build)\n");
        return;
    }

    const Bytes data = mixed(100000, 5);
    const Bytes junk = {0xF0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    // .lzma
    CHECK(throws([&] {
        codec::lzma_decompress(junk.data(), 12);
    }));
    Bytes hdr = {0x5D, 0, 0, 1, 0};
    le(hdr, std::uint64_t(1) << 40, 8);
    CHECK(throws([&] {
        codec::lzma_decompress(cat(hdr, Bytes(8, 0)).data(), 21);
    }));
    const Bytes la = codec::lzma_compress(data.data(), data.size());
    Bytes lbad = la;
    lbad[0] = 0xFF;                                          // properties out of range
    CHECK(throws([&] {
        codec::lzma_decompress(lbad.data(), lbad.size());
    }));
    lbad = la;
    lbad[13] = 0x80;                                         // the range coder's first byte must be 0
    CHECK(throws([&] {
        codec::lzma_decompress(lbad.data(), lbad.size());
    }));
    CHECK(throws([&] {
        codec::lzma_decompress(la.data(), la.size() / 2);
    }));

    // .lzip
    const Bytes lz = codec::lzip_compress(data.data(), data.size());
    CHECK(codec::lzip_decompress(lz.data(), lz.size()) == data);
    CHECK(throws([&] {
        codec::lzip_decompress(lz.data(), lz.size(), 1000);
    }));
    Bytes zbad1 = lz;
    zbad1[0] = 'X';
    CHECK(throws([&] {
        codec::lzip_decompress(zbad1.data(), zbad1.size());
    }));
    Bytes zbad2 = lz;
    zbad2[zbad2.size() - 20] ^= 1;                           // the CRC in the trailer
    CHECK(throws([&] {
        codec::lzip_decompress(zbad2.data(), zbad2.size());
    }));
    const Bytes two = cat(lz, zbad1);                        // a bad second member
    CHECK(throws([&] {
        codec::lzip_decompress(two.data(), two.size());
    }));

    // .xz
    const Bytes xz = codec::xz_compress(data.data(), data.size());
    CHECK(throws([&] {
        codec::xz_decompress(xz.data(), xz.size(), 1000);
    }));
    CHECK(throws([&] {
        codec::xz_decompress(xz.data(), xz.size() / 2);
    }));
}

Value parse_bj(const std::string& b) {
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
}

TEST(labelac_labels) {
    if (!codec::has_method("labelac")) {
        std::fprintf(stderr, "  (skipped: labelac is not in this build)\n");
        return;
    }

    // a synthetic segmentation: nested spheres in a 40 x 48 x 56 volume (z, y, x; x fastest)
    const int nz = 40, ny = 48, nx = 56;
    std::vector<std::uint8_t> v(static_cast<std::size_t>(nz * ny * nx));

    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const double r = std::sqrt((z - 20.0) * (z - 20.0) + (y - 24.0) * (y - 24.0) + (x - 28.0) * (x - 28.0));
                v[static_cast<std::size_t>((z * ny + y) * nx + x)] = static_cast<std::uint8_t>(r < 8 ? 3 : r < 14 ? 2 : r < 19 ? 1 : 0);
            }
        }
    }

    // the stream every implementation writes (jsonlab, pyjdata, zmat): MATLAB's magic(6) > 18
    // in its memory order
    {
        const int m6[36] = {35, 3, 31, 8, 30, 4, 1, 32, 9, 28, 5, 36, 6, 7, 2, 33, 34, 29, 26, 21, 22, 17, 12, 13,
                            19, 23, 27, 10, 14, 18, 24, 25, 20, 15, 16, 11
                           };
        std::vector<std::uint8_t> mk(36);

        for (int k = 0; k < 36; ++k) {
            mk[static_cast<std::size_t>(k)] = m6[k] > 18;
        }

        const codec::Bytes want = {1, 1, 6, 6, 36, 2, 0, 1, 1, 200, 255, 211, 93, 57, 173, 181, 220};
        CHECK(codec::labelac_compress(mk.data(), mk.size(), 1, 6, 6) == want);
    }

    const codec::Bytes z = codec::labelac_compress(v.data(), v.size(), 1, nx, ny);
    CHECK(codec::labelac_decompress(z.data(), z.size()) == codec::Bytes(v.begin(), v.end()));
    const std::size_t xz = codec::has_method("xz") ? codec::compress("xz", v.data(), v.size()).size() : 0;
    std::fprintf(stderr, "  labelac: spheres %zu bytes -> %zu (xz %zu)\n", v.size(), z.size(), xz);
    CHECK(xz == 0 || z.size() < xz);                 // (xz == 0: no xz in this build)
    CHECK(codec::decompress("labelac", z.data(), z.size()) == codec::Bytes(v.begin(), v.end()));

    // other element sizes, values that are not small (the table maps them), 1-D, one value, empty
    std::mt19937 rng(7);
    const std::uint32_t big[] = {7u, 70000u, 4000000000u, 12u};

    for (std::size_t es : {
                2u, 4u, 8u
            }) {
        std::vector<std::uint8_t> w(v.size() * es, 0);

        for (std::size_t k = 0; k < v.size(); ++k) {
            const std::uint64_t val = big[v[k]] & (es == 2 ? 0xFFFFu : 0xFFFFFFFFu);
            std::memcpy(&w[k * es], &val, es);
        }

        const codec::Bytes zw = codec::labelac_compress(w.data(), w.size(), es, nx, ny);
        CHECK(codec::labelac_decompress(zw.data(), zw.size()) == codec::Bytes(w.begin(), w.end()));
    }

    std::vector<std::uint8_t> one(1000, 9), noise(5000);

    for (std::size_t k = 0; k < noise.size(); ++k) {
        noise[k] = static_cast<std::uint8_t>(rng() % 5);
    }

    for (const std::vector<std::uint8_t>* t : {
                &one, &noise
            }) {
        const codec::Bytes zt = codec::labelac_compress(t->data(), t->size(), 1, 0, 0);
        CHECK(codec::labelac_decompress(zt.data(), zt.size()) == codec::Bytes(t->begin(), t->end()));
    }

    CHECK(codec::labelac_decompress(codec::labelac_compress(nullptr, 0, 1, 0, 0).data(), 6).empty());
    bool refused = false;

    try {
        codec::labelac_compress(v.data(), 3, 2, 1, 1);                                // not whole elements
    } catch (const std::invalid_argument&) {
        refused = true;
    }

    CHECK(refused);
    CHECK(throws([&] { codec::labelac_decompress(z.data(), 3); }));                    // a cut header

    // damaged data: decoded to something or refused, never a crash or a read past the end
    codec::Bytes bad = z;
    bad[bad.size() / 2] ^= 0x5A;

    try {
        codec::labelac_decompress(bad.data(), bad.size());
    } catch (const codec::BadData&) {
    }

    // through JData: whole arrays and 3-D tiles, row-major and column-major
    NDArray a = NDArray::make(DType::UInt8, {static_cast<std::uint64_t>(nz), static_cast<std::uint64_t>(ny), static_cast<std::uint64_t>(nx)});
    std::memcpy(a.buf.data, v.data(), v.size());
    EncodeOptions eo;
    eo.compression = "labelac";
    eo.shuffle = -1;                        // (not applied to labelac)
    const Value enc = jdata_encode(Value(a), eo);
    CHECK(jdata_field(enc, "_ArrayShuffle_") == nullptr);
    CHECK(jdata_field(enc, "_ArrayZipData_")->nd().numel() == z.size());
    CHECK(jdata_decode(parse_bj(dump_bjdata(enc))) == Value(a));
    eo.chunks = {16, 16, 16};
    CHECK(jdata_decode(parse_bj(dump_bjdata(jdata_encode(Value(a), eo)))) == Value(a));
    eo.chunks.clear();
    eo.keep_order = true;
    const NDArray cm = a.to_order(Order::ColMajor);
    CHECK(jdata_decode(parse_bj(dump_bjdata(jdata_encode(Value(cm), eo)))) == Value(a));
}

TEST(slabelac_labels) {
    if (!codec::has_method("slabelac")) {
        std::fprintf(stderr, "  (skipped: slabelac is not in this build)\n");
        return;
    }

    // the stream, pinned: a 4 x 8 x 8 array (z, y, x) with single-label blocks of 0 and of 1, a row
    // of mixed blocks, and one element of 2 in a block of 0s
    {
        std::vector<std::uint8_t> s(256);

        for (int z = 0; z < 4; ++z) {
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    s[static_cast<std::size_t>((z * 8 + y) * 8 + x)] = static_cast<std::uint8_t>((x >= 4 && y >= 2) + 2 * (z == 3 && x == 0 && y == 0));
                }
            }
        }

        const codec::Bytes want = {2, 1, 8, 8, 128, 2, 3, 0, 1, 2, 2, 1, 170, 255, 174, 46, 18, 5, 192, 118, 133, 178};
        CHECK(codec::slabelac_compress(s.data(), s.size(), 1, 8, 8) == want);
        CHECK(codec::slabelac_decompress(want.data(), want.size()) == s);
        CHECK(codec::labelac_decompress(want.data(), want.size()) == s);    // (labelac reads version 2)
        CHECK(throws([&] { codec::slabelac_decompress(codec::labelac_compress(s.data(), s.size(), 1, 8, 8).data(), 20); }));
        codec::Bytes badb = want;            // a block size past 2^6
        badb[11] = 7;
        CHECK(throws([&] { codec::slabelac_decompress(badb.data(), badb.size()); }));
    }

    // nested spheres, as for labelac, in shapes that do not fill whole blocks
    std::mt19937 rng(11);

    for (int shape = 0; shape < 4; ++shape) {
        const int nz = 40 - 3 * shape, ny = 48 - shape, nx = 56 - 5 * shape;
        std::vector<std::uint8_t> v(static_cast<std::size_t>(nz * ny * nx));

        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const double r = std::sqrt((z - 20.0) * (z - 20.0) + (y - 24.0) * (y - 24.0) + (x - 28.0) * (x - 28.0));
                    v[static_cast<std::size_t>((z * ny + y) * nx + x)] = static_cast<std::uint8_t>(r < 8 ? 3 : r < 14 ? 2 : r < 19 ? 1 : 0);
                }
            }
        }

        if (shape == 3) {
            for (std::size_t k = 0; k < 200; ++k) {                              // some noise
                v[rng() % v.size()] = static_cast<std::uint8_t>(rng() % 6);
            }
        }

        const codec::Bytes z = codec::slabelac_compress(v.data(), v.size(), 1, nx, ny);
        CHECK(codec::slabelac_decompress(z.data(), z.size()) == codec::Bytes(v.begin(), v.end()));
        CHECK(codec::decompress("slabelac", z.data(), z.size()) == codec::Bytes(v.begin(), v.end()));
        const std::size_t lz = codec::labelac_compress(v.data(), v.size(), 1, nx, ny).size();

        if (shape == 0) {
            std::fprintf(stderr, "  slabelac: spheres %zu bytes -> %zu (labelac %zu)\n", v.size(), z.size(), lz);
        }

        CHECK(z.size() < lz + lz / 10);                                          // (about as small)

        // other element sizes
        for (std::size_t es : {
                    2u, 4u, 8u
                }) {
            std::vector<std::uint8_t> w(v.size() * es, 0);

            for (std::size_t k = 0; k < v.size(); ++k) {
                const std::uint64_t val = (v[k] * 0x9E3779B97F4A7C15ull) >> (64 - 8 * es);
                std::memcpy(&w[k * es], &val, es);
            }

            const codec::Bytes zw = codec::slabelac_compress(w.data(), w.size(), es, nx, ny);
            CHECK(codec::slabelac_decompress(zw.data(), zw.size()) == codec::Bytes(w.begin(), w.end()));
        }

        // cut and damaged streams: refused or decoded to something, never a crash or a read past the end
        for (std::size_t cut = 0; cut < z.size(); cut += 1 + z.size() / 13) {
            try {
                codec::slabelac_decompress(z.data(), cut);
            } catch (const codec::BadData&) {
            }
        }

        codec::Bytes bad = z;
        bad[bad.size() / 3] ^= 0x5A;

        try {
            codec::slabelac_decompress(bad.data(), bad.size());
        } catch (const codec::BadData&) {
        }
    }

    // 1-D, 2-D, one value, empty, too many distinct values
    std::vector<std::uint8_t> one(1000, 9), noise(5000), plane(30 * 22);

    for (std::size_t k = 0; k < noise.size(); ++k) {
        noise[k] = static_cast<std::uint8_t>(rng() % 5);
    }

    for (std::size_t k = 0; k < plane.size(); ++k) {
        plane[k] = static_cast<std::uint8_t>((k % 30) / 7 + (k / 30) / 9);
    }

    for (const std::vector<std::uint8_t>* t : {
                &one, &noise
            }) {
        const codec::Bytes zt = codec::slabelac_compress(t->data(), t->size(), 1, 0, 0);
        CHECK(codec::slabelac_decompress(zt.data(), zt.size()) == codec::Bytes(t->begin(), t->end()));
    }

    const codec::Bytes zp = codec::slabelac_compress(plane.data(), plane.size(), 1, 30, 22);
    CHECK(codec::slabelac_decompress(zp.data(), zp.size()) == codec::Bytes(plane.begin(), plane.end()));
    CHECK(codec::slabelac_decompress(codec::slabelac_compress(nullptr, 0, 1, 0, 0).data(), 6).empty());
    std::vector<std::uint32_t> many(70000);

    for (std::size_t k = 0; k < many.size(); ++k) {
        many[k] = static_cast<std::uint32_t>(k);
    }

    bool refused = false;

    try {
        codec::slabelac_compress(reinterpret_cast<const std::uint8_t*>(many.data()), many.size() * 4, 4, 0, 0);
    } catch (const std::invalid_argument&) {
        refused = true;
    }

    CHECK(refused);

    // through JData: whole arrays and 3-D tiles, row-major and column-major
    const int nz = 40, ny = 48, nx = 56;
    std::vector<std::uint8_t> v(static_cast<std::size_t>(nz * ny * nx));

    for (std::size_t k = 0; k < v.size(); ++k) {
        const std::size_t x = k % nx, y = k / nx % ny, z = k / (nx * ny);
        v[k] = static_cast<std::uint8_t>((x / 9 + y / 13 + z / 7) % 4);
    }

    NDArray a = NDArray::make(DType::UInt8, {static_cast<std::uint64_t>(nz), static_cast<std::uint64_t>(ny), static_cast<std::uint64_t>(nx)});
    std::memcpy(a.buf.data, v.data(), v.size());
    EncodeOptions eo;
    eo.compression = "slabelac";
    eo.shuffle = -1;                        // (not applied to slabelac)
    const Value enc = jdata_encode(Value(a), eo);
    CHECK(jdata_field(enc, "_ArrayShuffle_") == nullptr);
    CHECK(jdata_field(enc, "_ArrayZipData_")->nd().numel() == codec::slabelac_compress(v.data(), v.size(), 1, nx, ny).size());
    CHECK(jdata_decode(parse_bj(dump_bjdata(enc))) == Value(a));
    eo.chunks = {16, 16, 16};
    CHECK(jdata_decode(parse_bj(dump_bjdata(jdata_encode(Value(a), eo)))) == Value(a));
    eo.chunks.clear();
    eo.keep_order = true;
    const NDArray cm = a.to_order(Order::ColMajor);
    CHECK(jdata_decode(parse_bj(dump_bjdata(jdata_encode(Value(cm), eo)))) == Value(a));
}

TEST(slabelac_65536_labels) {
    if (!codec::has_method("slabelac")) {
        std::fprintf(stderr, "  (skipped: slabelac is not in this build)\n");
        return;
    }

    // 65536 distinct labels, each twice, shuffled: slabelac's block pass would need 65537 symbols,
    // which do not fit; 0.2.1 wrote a stream that decoded to zeros, now it is refused both ways
    std::vector<std::uint32_t> v(131072);

    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = static_cast<std::uint32_t>(k % 65536);
    }

    std::mt19937 rng(5);
    std::shuffle(v.begin(), v.end(), rng);
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(v.data());
    const std::size_t n = v.size() * 4;
    const codec::Bytes want(p, p + n);
    bool refused = false;

    try {
        codec::slabelac_compress(p, n, 4, 512, 16);
    } catch (const std::invalid_argument&) {
        refused = true;
    }

    CHECK(refused);
    NDArray a = NDArray::make(DType::UInt32, {256, 512});
    std::memcpy(a.buf.data, p, n);
    EncodeOptions eo;
    eo.compression = "slabelac";
    CHECK_THROWS(jdata_encode(Value(a), eo));               // (what a save with slabelac meets)

    // labelac takes them, and round trips
    const codec::Bytes z = codec::labelac_compress(p, n, 4, 512, 16);
    CHECK(codec::labelac_decompress(z.data(), z.size()) == want);

    // a version-2 stream that names 65536 values is refused, not decoded to zeros
    codec::Bytes v2 = z;
    v2[0] = 2;
    CHECK(throws([&] { codec::slabelac_decompress(v2.data(), v2.size()); }));
    CHECK(throws([&] { codec::labelac_decompress(v2.data(), v2.size()); }));

    // 65535 labels still fit slabelac, and round trip
    std::vector<std::uint32_t> w(v);

    for (std::uint32_t& x : w) {
        x = std::min<std::uint32_t>(x, 65534);
    }

    const std::uint8_t* q = reinterpret_cast<const std::uint8_t*>(w.data());
    const codec::Bytes zs = codec::slabelac_compress(q, n, 4, 512, 16);
    CHECK(codec::slabelac_decompress(zs.data(), zs.size()) == codec::Bytes(q, q + n));
}

JDAI_TEST_MAIN

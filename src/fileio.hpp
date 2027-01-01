// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file fileio.hpp  @brief File input and output (internal) */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace jdai {

/** @brief A file's bytes: mapped privately where possible, else read; owner keeps them alive */
struct MappedFile {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::shared_ptr<void> owner;
};

MappedFile map_file(const std::string& path);

/** @brief Move the file from over the file to, replacing it (std::rename cannot replace on Windows);
 *  false when it fails */
bool replace_file(const std::string& from, const std::string& to);

/** @brief A piece of output: bytes that live elsewhere (an array's memory, an encode buffer) */
struct Piece {
    const std::uint8_t* data;
    std::size_t size;
    Piece(const std::uint8_t* d, std::size_t n) : data(d), size(n) {}
};

/** @brief Write the pieces one after another to a file. An existing file is replaced once the new one is
 *  complete (not on Windows): the pieces may be views of it, and it survives a save that fails */
void write_pieces(const std::string& path, const std::vector<Piece>& pieces);

class Value;
struct WriteOptions;

/** @brief The BJData of v as pieces: big array payloads point at the arrays' memory, not copied; hold
 *  keeps the rest (and the arrays) alive while the pieces are used. Returns the total size */
std::size_t bjdata_pieces(const Value& v, const WriteOptions& o, std::vector<Piece>& pieces, std::shared_ptr<void>& hold);

} // namespace jdai

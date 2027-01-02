// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdai.hpp
 * @brief   jdai's interface: load and save JSON, BJData, UBJSON, MessagePack and YAML files and bytes,
 *          with the JData annotations decoded and encoded; neurojson::jdata (at the end of this
 *          file) is the nlohmann/json-style value class to use them with
 *
 * \code
 *   using neurojson::jdata;
 *   jdata v = jdata::load("data.bjd");                 // format from the extension, JData decoded
 *   v["note"] = "checked";
 *   neurojson::SaveOptions o;
 *   o.jdata.compression = "zstd";
 *   v.save("data.json", o);                            // annotated, compressed, base64 in JSON
 * \endcode
 *
 * The functions below are the lower layer that jdata's load(), save(), parse() and to_bjdata()
 * call; they also give partial and in-place access to files (keys, ChunkedArray, update, repack).
 */

#pragma once

#include <memory>
#include <string>

#include "jdai/bjdata.hpp"
#include "jdai/builder.hpp"
#include "jdai/codec.hpp"
#include "jdai/convert.hpp"
#include "jdai/jdata.hpp"
#include "jdai/json.hpp"
#include "jdai/mmap.hpp"
#include "jdai/value.hpp"
#include "jdai/yaml.hpp"

namespace jdai {

#define JDAI_VERSION_STRING "0.3.1"

/** @brief The library version ("major.minor.patch") */
const char* version();

/// YAML (experimental, yaml.hpp): read and written as text, with JSON's JData annotations
enum class Format { Auto, JSON, BJData, UBJSON, MessagePack, YAML };

/** @brief The format a file name suggests (.json .jdt .jnii .jmsh .jbids: JSON; .bjd .jdb .bnii .bmsh
 *  .pmat .jbat: BJData; .ubj: UBJSON; .msgpack .mpk: MessagePack; .yaml .yml: YAML); Auto when unknown */
Format format_of_path(const std::string& path);

/** @brief The format the bytes look like: MessagePack maps/arrays; YAML (a directive, "---", a
 *  comment, a "- " list item, a first line with "key: ", or a flow collection of plain scalars);
 *  JSON text; else BJData. A UTF-8 byte-order mark means JSON or YAML */
Format format_of_bytes(const std::uint8_t* p, std::size_t n);

/** @brief The name of a format ("json", "bjdata", "ubjson", "msgpack", "yaml") and back (false if unknown) */
const char* format_name(Format f);
bool format_from_name(const std::string& name, Format& f);

struct LoadOptions {
    Format format = Format::Auto;
    bool decode = true;                     ///< decode JData annotations
    ReadOptions binary;                     ///< BJData/UBJSON/MessagePack settings
    JsonReadOptions json;
    DecodeOptions jdata;
    /// read only these members of the top-level object (empty: everything); through the file's
    /// JSON-Mmap table when it has one (each value read alone), else from a full parse. Members
    /// that are absent are left out
    std::vector<std::string> keys;
    /// use a JSON-Mmap table that leads the data ([table]{document}, mmap.hpp): the result is the
    /// document (not [table, document]), with values moved by in-place updates put back
    bool mmap = true;
};

struct SaveOptions {
    Format format = Format::Auto;
    /// annotate arrays that need it: in BJData complex, N-D (> 2 dims) and compressed ones; in
    /// JSON, UBJSON and MessagePack every N-D array (they have no typed arrays of their own)
    bool encode = true;
    EncodeOptions jdata;                    ///< (base64 is turned on by itself for JSON)
    WriteOptions binary;
    JsonWriteOptions json;
    /// a JSON-Mmap table before the document (mmap.hpp; JSON and BJData): MmapAuto writes one for
    /// .pmat, .jmat, .bmmap and .jmmap files
    enum MmapMode { MmapAuto, MmapOff, MmapOn };
    MmapMode mmap = MmapAuto;
    /// with a table: this many blank bytes before the end of the top-level object, and as many in the
    /// table, where update() puts new members without writing the file again
    std::size_t member_room = 0;
};

/** @brief Parse bytes (format from the options, else sniffed) */
Value load_bytes(const std::uint8_t* p, std::size_t n, const LoadOptions& o = LoadOptions());

/** @brief Read a file (format from the options, else the extension, else the bytes) */
Value load(const std::string& path, const LoadOptions& o = LoadOptions());

/**
 * @brief One array member of a BJData file stored in N-D tiles (JData _ArrayChunks_), opened for
 *        reading regions: the member is found through the file's JSON-Mmap table, its annotation read
 *        without its chunks, and the chunks' places taken from its _ArrayChunkIndex_ (or from their
 *        headers); read() then parses and decompresses only the chunks a region meets, from the
 *        mapped file
 */
class ChunkedArray {
  public:
    /** @brief false when key is not such an array, or the file has no table that locates it */
    bool open(const std::string& path, const std::string& key, const LoadOptions& o = LoadOptions());

    /** @brief _ArraySize_ */
    const std::vector<std::uint64_t>& size() const;

    /** @brief The region [lo, hi) (0-based, in _ArraySize_ coordinates) */
    Value read(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi) const;

    /** @brief Whether the chunks' places came from _ArrayChunkIndex_ (else from their headers) */
    bool indexed() const;

    /** @brief The smallest box of whole tiles holding [lo, hi): [blo, bhi) */
    void tile_box(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi, std::vector<std::uint64_t>& blo,
                  std::vector<std::uint64_t>& bhi) const;

    /** @brief The stored layout as encode options: compression, level, shuffle, chunks, chunk_index */
    void layout(EncodeOptions& o) const;

    /**
     * @brief Rewrite the tiles of a box of whole tiles in place: box (in _ArraySize_ coordinates, its
     *        dimensions the box's) holds the new values from blo. Each tile is compressed as stored
     *        (o.chunk_constants: a tile of one value becomes a number) and written into its slot (its
     *        old chunk and the slack after it), the rest of the slot filled with no-ops; tiles whose
     *        chunk is unchanged are not written. A new chunk that does not fit its slot is appended
     *        after the document as a replacement record (JData _DataReplace_), its slot holding a stub
     *        that names it, as jdai::update moves members (repack puts them back); nothing is written,
     *        and false returned, when not even the stub fits a slot. The index does not change, and
     *        the table only its ReferenceFileBytes. Reopen before reading again. written: the number
     *        of chunks written
     */
    bool write_tiles(const std::vector<std::uint64_t>& blo, const NDArray& box, const EncodeOptions& o, std::size_t* written = nullptr);

    /** @brief The element type, and the tile shape as stored (it may be larger than the array) */
    DType dtype() const;
    const std::vector<std::uint64_t>& tile_shape() const;

    /**
     * @brief Change the extent along the slowest dimension of the memory (the first one; the last of a
     *        column-major array) without writing the array again. New tiles are null chunks, zeros until
     *        write_tiles gives them values; tiles past the new end are dropped, and a last layer of tiles
     *        that gets longer or shorter is written again. The first time, the annotation moves to a
     *        form that can grow: no index, sizes of fixed width, slots of 64 bytes for new chunks (which
     *        hold a small chunk or a stub that names its record) with room for as many again, so that
     *        later calls change a few bytes. o.jdata.chunks may give a longer tile along that dimension
     *        while the array has one layer of them. False, and nothing written, for another dimension, an
     *        empty array, and several codecs or big-endian data. Reopen before reading again. A crash
     *        between the writes of one call can leave the last layer of tiles unreadable
     */
    bool resize(const std::vector<std::uint64_t>& size, const SaveOptions& o = SaveOptions());

    struct Impl;

  private:
    friend struct ChunkedArrayAccess;
    bool attach(const std::shared_ptr<Impl>& d, const std::string& path, const std::string& key, const LoadOptions& o, std::size_t at);
    std::shared_ptr<Impl> d_;
};

/** @brief Serialize a value (format from the options, BJData when Auto) */
std::string save_bytes(const Value& v, const SaveOptions& o = SaveOptions());

/**
 * @brief load_bytes and load into a builder (builder.hpp): the document as events, its JData
 * annotations decoded on the way when o.decode (DecodingBuilder), with no Value tree for the rest;
 * several roots arrive one after another. The same values as the Value loaders give: files whose
 * first root may be a JSON-Mmap table, MessagePack, and loads with o.keys go through those and are
 * replayed as events
 */
void load_bytes(const std::uint8_t* p, std::size_t n, Builder& b, const LoadOptions& o = LoadOptions());
void load(const std::string& path, Builder& b, const LoadOptions& o = LoadOptions());

/** @brief Write a value to a file (format from the options, else the extension, else BJData) */
void save(const std::string& path, const Value& v, const SaveOptions& o = SaveOptions());

/**
 * @brief Replace or add one value of a file with a JSON-Mmap table (written by jdai, or of the same
 * fixed-width form), without rewriting the file. key: a top-level member's name, or the path of a value
 * at any depth ("$.a.b[2]"). The new value goes where the old one was when it fits there (with its white
 * space or no-op bytes; the rest padded), else it is appended as a replacement record and its old place
 * holds a stub (JData _DataReplace_); when not even the stub fits, the closest object or list around it
 * that has the bytes moves, if it is less than half of the file. A new member goes into the room before
 * its object's end (SaveOptions::member_room); an object below the top one without room moves, and gets
 * some. The table and its ReferenceFileBytes are updated in place. When none of this can be done (no
 * room in the top-level object, which then gets some; a stale table; a value inside a typed container),
 * the file is written again, with its table. Throws Error when the file has no JSON-Mmap table
 */
void update(const std::string& path, const std::string& key, const Value& v, const SaveOptions& o = SaveOptions());

/**
 * @brief The region [lo, hi) (0-based) of the array at key, a member's name or a path ("$.a.b"): from the
 *        tiles it meets, or copied from the mapped file when the elements lie in it as they are (BJData,
 *        uncompressed), else from the whole array
 */
Value load_region(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi,
                  const LoadOptions& o = LoadOptions());

/**
 * @brief Write values, converted to the array's element type, into the array at key from lo on: into the
 *        tiles they meet (write_tiles), or over the elements where they lie in the file; else the whole
 *        array is written again as it is stored, and false returned
 */
bool update_region(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& lo, const NDArray& values,
                   const SaveOptions& o = SaveOptions());

/**
 * @brief Change the size of the array at key; new elements are zero. In place (ChunkedArray::resize) for
 *        an array in tiles that changes along its slowest dimension; else the whole array is written
 *        again, with o's chunks and compression if it has none, and false returned
 */
bool resize(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& size, const SaveOptions& o = SaveOptions());

/**
 * @brief The roots of a file as the parsers return several (a list): when the first is a JSON-Mmap
 *        table and JData replacement records follow the document, the _DataReplace_ stubs in the
 *        document are replaced by the values of the records they name (each checked to name the
 *        stub's path back; an error otherwise) and the records dropped. For bindings that parse
 *        whole files themselves; jdai::load does this on its own. Returns whether anything was done
 */
bool jdata_replace(Value& roots);

/**
 * @brief Rewrite a file that has a JSON-Mmap table compactly (as h5repack does for HDF5): values and
 *        chunks moved by updates (JData _DataReplace_ stubs, and the bare "$k" of older files) put back
 *        in their places, the expired records and old copies left behind by updates dropped, chunk
 *        lists with an _ArrayChunkIndex_ written again with fresh slack (1/slack of each chunk, 0:
 *        none) and a new index. Nothing is decoded or recompressed. The new file is written beside the
 *        target and renamed over it. out: where to write (empty: replace path). Returns the file sizes
 *        before and after (equal, and nothing written, for a file without a table)
 */
std::pair<std::uint64_t, std::uint64_t> repack(const std::string& path, const std::string& out = std::string(), std::size_t slack = 16);

/** @brief The share of a file's bytes after its document (values and chunks moved by updates, and
 *  what they left behind): 0 for a file without a JSON-Mmap table or with nothing moved */
double moved_fraction(const std::string& path);

} // namespace jdai

/**
 * @brief The nlohmann/json-style interface: neurojson::jdata, a JSON/BJData value (jdai's Value),
 *        with the factories and views of N-D arrays, the errors, the options and the _jdata literal
 *
 * \code
 *   #include "jdai/jdai.hpp"
 *   using neurojson::jdata;
 *   using namespace neurojson::literals;
 *
 *   jdata j = {{"name", "scan"}, {"affine", neurojson::matrix({{1., 0.}, {0., 1.}})},
 *              {"img", neurojson::zeros<float>({64, 64, 64})}};
 *   jdata k = R"({"a": 1})"_jdata;
 * \endcode
 *
 * User types are converted by to_jdata(jdata&, const T&) and from_jdata(const jdata&, T&) in their
 * own namespace, or with JDAI_DEFINE_TYPE (convert.hpp)
 */
namespace neurojson {

typedef jdai::Value jdata;
using jdai::ndview;
using jdai::ndarray;
using jdai::matrix;
using jdai::zeros;
using jdai::wrap;
using jdai::Error;
using jdai::type_error;
using jdai::out_of_range;
using jdai::LoadOptions;
using jdai::SaveOptions;
using jdai::Order;
using jdai::DType;
using jdai::NDArray;

inline namespace literals {
using jdai::literals::operator"" _jdata;
} // namespace literals

} // namespace neurojson

// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    formats_min.cpp
 * @brief   For the smaller WebAssembly build (build.sh with FORMATS=min): stands in for
 *          src/yaml.cpp and src/msgpack.cpp, so YAML and MessagePack are left out; JSON, BJData and
 *          UBJSON remain. Each left-out format throws "not in this build"
 */

#include <string>
#include <vector>

#include "jdai/bjdata.hpp"
#include "jdai/builder.hpp"
#include "jdai/yaml.hpp"

namespace jdai {

namespace {

[[noreturn]] void absent(const char* f) {
    throw Error(std::string(f) + " is not in this build of jdai (built with JSON, BJData and UBJSON only)");
}

} // namespace

Value parse_yaml(const char*, std::size_t, const JsonReadOptions&) {
    absent("YAML");
}
Value parse_yaml(const std::string&, const JsonReadOptions&) {
    absent("YAML");
}
std::vector<Value> parse_yaml_documents(const char*, std::size_t, const JsonReadOptions&) {
    absent("YAML");
}
Value load_yaml(const std::string&, const JsonReadOptions&) {
    absent("YAML");
}
std::string dump_yaml(const Value&, const YamlWriteOptions&) {
    absent("YAML");
}
void save_yaml(const std::string&, const Value&, const YamlWriteOptions&) {
    absent("YAML");
}

Value parse_msgpack(const std::uint8_t*, std::size_t, std::size_t&, const ReadOptions&) {
    absent("MessagePack");
}
Value parse_msgpack(const std::uint8_t*, std::size_t, const ReadOptions&) {
    absent("MessagePack");
}
void parse_msgpack(const std::uint8_t*, std::size_t, Builder&, const ReadOptions&) {
    absent("MessagePack");
}
std::string dump_msgpack(const Value&, bool, bool) {
    absent("MessagePack");
}

} // namespace jdai

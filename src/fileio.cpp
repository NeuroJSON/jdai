// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file fileio.cpp  @brief Reading files whole (memory-mapped where possible) and writing them */

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "fileio.hpp"
#include "jdai/bjdata.hpp"

#if defined(__unix__) || defined(__APPLE__)
    #define JDAI_HAVE_MMAP 1
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace jdai {

namespace {

[[noreturn]] void io_error(const std::string& what, const std::string& path) {
    throw Error(what + " '" + path + "': " + std::strerror(errno));
}

} // namespace

bool replace_file(const std::string& from, const std::string& to) {
#ifdef _WIN32
    return MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}

MappedFile map_file(const std::string& path) {
    MappedFile m;
#ifdef JDAI_HAVE_MMAP
    const int fd = ::open(path.c_str(), O_RDONLY);

    if (fd < 0) {
        io_error("cannot open", path);
    }

    struct stat st;

    if (::fstat(fd, &st) != 0 || S_ISDIR(st.st_mode)) {
        // (a folder opens, but its size from ftell is huge and it reads nothing)
        ::close(fd);
        io_error("cannot read", path);
    }

    const std::size_t n = static_cast<std::size_t>(st.st_size);

    if (n > 0 && S_ISREG(st.st_mode)) {
        // private: writes into referenced arrays copy their pages instead of failing
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        ::close(fd);

        if (p == MAP_FAILED) {
            io_error("cannot map", path);
        }

#ifdef MADV_SEQUENTIAL
        ::madvise(p, n, MADV_SEQUENTIAL);
#endif
        m.data = static_cast<const std::uint8_t*>(p);
        m.size = n;
        m.owner = std::shared_ptr<void>(p, [n](void* q) {
            ::munmap(q, n);
        });
        return m;
    }

    // no mapping (an empty or special file): read from the descriptor already open; opening the
    // path again would lose a pipe's data (its writer sees no reader in between: SIGPIPE)
    std::FILE* f = ::fdopen(fd, "rb");

    if (!f) {
        ::close(fd);
        io_error("cannot open", path);
    }

#else
    // no mapping (Windows): read it into a 64-byte aligned buffer, so the arrays of a file written
    // with WriteOptions::align are aligned in memory as they are in a (page-aligned) mapping; a
    // std::string's heap block is only 16-byte aligned
    std::FILE* f = std::fopen(path.c_str(), "rb");

    if (!f) {
        io_error("cannot open", path);
    }

#endif

#ifdef _WIN32
    const long long len = _fseeki64(f, 0, SEEK_END) == 0 ? _ftelli64(f) : -1;
#else
    const long long len = std::fseek(f, 0, SEEK_END) == 0 ? static_cast<long long>(std::ftell(f)) : -1;
#endif
    std::string s;      // (a pipe, device or /proc file, sized 0 or not at all: read in pieces first)
    std::size_t bytes = len > 0 ? static_cast<std::size_t>(len) : 0;

    if (len <= 0) {
        char buf[1 << 16];
        std::size_t k;

        while ((k = std::fread(buf, 1, sizeof(buf), f)) > 0) {
            s.append(buf, k);
        }

        bytes = s.size();
    } else {
        std::rewind(f);
    }

    std::uint8_t* raw = static_cast<std::uint8_t*>(std::malloc(bytes + 64));

    if (!raw) {
        std::fclose(f);
        throw std::bad_alloc();
    }

    std::uint8_t* data = raw + (64 - (reinterpret_cast<std::uintptr_t>(raw) & 63));

    if (len <= 0) {
        std::memcpy(data, s.data(), bytes);
    } else if (bytes > 0 && std::fread(data, 1, bytes, f) != bytes) {
        std::fclose(f);
        std::free(raw);
        io_error("cannot read", path);
    }

    const bool err = std::ferror(f) != 0;
    std::fclose(f);

    if (err) {
        std::free(raw);
        io_error("cannot read", path);
    }

    m.data = data;
    m.size = bytes;
    m.owner = std::shared_ptr<void>(raw, std::free);
    return m;
}

std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");

    if (!f) {
        io_error("cannot open", path);
    }

    std::string s;
    char buf[1 << 16];
    std::size_t k;

    while ((k = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        s.append(buf, k);
    }

    const bool err = std::ferror(f) != 0;
    std::fclose(f);

    if (err) {
        io_error("cannot read", path);
    }

    return s;
}

void write_file(const std::string& path, const std::string& bytes) {
    write_pieces(path, std::vector<Piece>(1, Piece(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size())));
}

void write_pieces(const std::string& path, const std::vector<Piece>& pieces) {
    std::FILE* f = std::fopen(path.c_str(), "wb");

    if (!f) {
        io_error("cannot create", path);
    }

    for (std::size_t k = 0; k < pieces.size(); ++k) {
        if (pieces[k].size && std::fwrite(pieces[k].data, 1, pieces[k].size, f) != pieces[k].size) {
            std::fclose(f);
            io_error("cannot write", path);
        }
    }

    if (std::fclose(f) != 0) {
        io_error("cannot write", path);
    }
}

Value load_bjdata(const std::string& path, const ReadOptions& o) {
    const MappedFile m = map_file(path);

    if (!o.zero_copy) {
        return parse_bjdata(m.data, m.size, o);
    }

    ReadOptions z(o);
    z.input_owner = m.owner;
    return parse_bjdata(m.data, m.size, z);
}

} // namespace jdai

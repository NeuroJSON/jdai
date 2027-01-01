// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file fileio.cpp  @brief Reading files whole (memory-mapped where possible) and writing them */

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "fileio.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/codec.hpp"
#include "threads.hpp"

#if defined(__unix__) || defined(__APPLE__)
    #define JDAI_HAVE_MMAP 1
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #include <atomic>
#endif

#ifdef __linux__
    #include <sys/vfs.h>
    #include <sys/xattr.h>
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

namespace {

/** @brief Write the pieces to an open file and close it; false (errno set) when that fails */
bool put_pieces(std::FILE* f, const std::vector<Piece>& pieces) {
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        if (pieces[k].size && std::fwrite(pieces[k].data, 1, pieces[k].size, f) != pieces[k].size) {
            const int e = errno;
            std::fclose(f);
            errno = e;
            return false;
        }
    }

    return std::fclose(f) == 0;
}

#ifdef JDAI_HAVE_MMAP

/** @brief Does the file carry what a new file in its place would lose: an access control list, user attributes? */
bool has_attributes(const std::string& path) {
#ifdef __linux__
    char names[4096];
    const ssize_t n = ::listxattr(path.c_str(), names, sizeof(names));

    if (n < 0) {
        return errno == ERANGE;
    }

    for (ssize_t k = 0; k < n; k += static_cast<ssize_t>(std::strlen(names + k)) + 1) {
        if (std::strncmp(names + k, "user.", 5) == 0 || std::strcmp(names + k, "system.posix_acl_access") == 0) {
            return true;
        }
    }

#else
    (void)path;
#endif
    return false;
}

/** @brief The bytes of all pieces */
std::size_t total_size(const std::vector<Piece>& pieces) {
    std::size_t n = 0;

    for (std::size_t k = 0; k < pieces.size(); ++k) {
        n += pieces[k].size;
    }

    return n;
}

/** @brief Whether n bytes are written faster by several threads to the file system of fd. Writes to one file
 *  take turns in the kernel, but threads can fill a shared mapping together. That is safe only where
 *  fallocate sets aside the space (a page with no room left ends the program), and on a RAM disk it is slower */
bool fills_faster(int fd, std::size_t n) {
#ifdef __linux__
    struct statfs fs;
    return n >= (std::size_t(16) << 20) && threads() > 1 && ::fstatfs(fd, &fs) == 0 &&
           (static_cast<unsigned long>(fs.f_type) == 0xEF53ul || static_cast<unsigned long>(fs.f_type) == 0x58465342ul);     // ext4, XFS
#else
    (void)fd;
    (void)n;
    return false;
#endif
}

/** @brief Fill the new, empty file fd (open for reading and writing) with the pieces, on jdai's threads;
 *  false, the file empty again, when it has to be written the usual way */
bool fill_mapped(int fd, const std::vector<Piece>& pieces) {
#ifdef __linux__
    const std::size_t n = total_size(pieces), block = std::size_t(1) << 20;

    if (!fills_faster(fd, n)) {
        return false;
    }

    void* m = MAP_FAILED;
    bool ok = ::fallocate(fd, 0, 0, static_cast<off_t>(n)) == 0;

    if (ok) {
        m = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ok = m != MAP_FAILED;
    }

    if (ok) {
        try {
            std::vector<std::size_t> start(1, 0);       // of each piece in the file, and the end

            for (std::size_t k = 0; k < pieces.size(); ++k) {
                start.push_back(start.back() + pieces[k].size);
            }

            std::uint8_t* const dst = static_cast<std::uint8_t*>(m);
            parallel_jobs((n + block - 1) / block, [&](std::size_t j) {
                std::size_t at = j * block;
                const std::size_t end = std::min(n, at + block);
                std::size_t k = static_cast<std::size_t>(std::upper_bound(start.begin(), start.end(), at) - start.begin()) - 1;

                for (; at < end; ++k) {
                    const std::size_t len = std::min(end, start[k + 1]) - at;

                    if (len) {
                        std::memcpy(dst + at, pieces[k].data + (at - start[k]), len);
                        at += len;
                    }
                }
            });
        } catch (...) {
            ok = false;             // (no memory, no threads)
        }

        ::munmap(m, n);
    }

    if (!ok && ::ftruncate(fd, 0) != 0) {
        // (the file keeps its reserved size: writing it the usual way covers that)
    }

    return ok;
#else
    (void)fd;
    (void)pieces;
    return false;
#endif
}

/** @brief Write the pieces to a new file next to target, then rename it to target. old: the file there now, or
 *  nullptr: arrays viewing the old file keep their data, and a save that fails leaves it as it was.
 *  False when the file must be written in place instead (the folder takes no new files, another
 *  owner, hard links, ...); throws when writing fails */
bool write_replacing(const std::string& path, const std::string& target, const struct stat* old, const std::vector<Piece>& pieces) {
    if (old && (old->st_nlink > 1 || has_attributes(target))) {
        return false;
    }

    static std::atomic<unsigned> count(0);
    std::string tmp;
    int fd = -1;

    for (int k = 0; k < 100 && fd < 0; ++k) {
        tmp = target + ".tmp-" + std::to_string(static_cast<long>(::getpid())) + "-" + std::to_string(count++);
        fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL, old ? 0600 : 0666);

        if (fd < 0 && errno != EEXIST) {
            return false;
        }
    }

    if (fd < 0) {
        return false;
    }

    struct stat st;

    // the owner, the group and then the permissions (chown clears some of them) of the old file
    bool ok = ::fstat(fd, &st) == 0;

    if (ok && old && (st.st_uid != old->st_uid || st.st_gid != old->st_gid)) {
        ok = ::fchown(fd, st.st_uid != old->st_uid ? old->st_uid : static_cast<uid_t>(-1), old->st_gid) == 0;
    }

    ok = ok && (!old || ::fchmod(fd, old->st_mode & 07777) == 0);
    std::FILE* f = ok ? ::fdopen(fd, "wb") : nullptr;

    if (!f) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }

    if (!put_pieces(f, fill_mapped(fd, pieces) ? std::vector<Piece>() : pieces)) {
        const int e = errno;
        ::unlink(tmp.c_str());
        errno = e;
        io_error(old ? "cannot write (the file there before is unchanged)" : "cannot write", path);
    }

    if (!replace_file(tmp, target)) {
        ::unlink(tmp.c_str());      // (a mount point, a sticky folder)
        return false;
    }

    return true;
}

#endif

} // namespace

void write_pieces(const std::string& path, const std::vector<Piece>& pieces) {
    std::vector<Piece> ps(pieces);
    std::vector<std::uint8_t> copy;
#ifdef JDAI_HAVE_MMAP
    struct stat old;

    if (::stat(path.c_str(), &old) == 0 && S_ISREG(old.st_mode) && old.st_size > 0) {
        // (a file that may not be written stays an error, though it could be replaced)
        const int fd = ::open(path.c_str(), O_WRONLY);

        if (fd < 0) {
            io_error("cannot create", path);
        }

        ::close(fd);
        char* real = ::realpath(path.c_str(), nullptr);     // a symbolic link stays one
        const std::string target = real ? real : "";
        std::free(real);

        if (!target.empty() && write_replacing(path, target, &old, pieces)) {
            return;
        }

        // in place: opening empties the file, and the pieces may be views of it
        copy.reserve(total_size(pieces));

        for (std::size_t k = 0; k < pieces.size(); ++k) {
            copy.insert(copy.end(), pieces[k].data, pieces[k].data + pieces[k].size);
        }

        ps.assign(1, Piece(copy.data(), copy.size()));
    } else if (::lstat(path.c_str(), &old) != 0 && errno == ENOENT) {
        // a new file: under another name while threads fill it, as no one may shorten a mapped file
        const std::size_t slash = path.rfind('/');
        const int dir = ::open(slash == std::string::npos ? "." : path.substr(0, slash + 1).c_str(), O_RDONLY);
        const bool fast = dir >= 0 && fills_faster(dir, total_size(pieces));

        if (dir >= 0) {
            ::close(dir);
        }

        if (fast && write_replacing(path, path, nullptr, pieces)) {
            return;
        }
    }

#endif
    std::FILE* f = std::fopen(path.c_str(), "wb");

    if (!f) {
        io_error("cannot create", path);
    }

    if (!put_pieces(f, ps)) {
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

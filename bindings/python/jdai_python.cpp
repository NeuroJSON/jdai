// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdai_python.cpp
 * @brief   jdai for Python: JSON / BJData / UBJSON / MessagePack with JData annotations (pybind11)
 *
 *   import jdai
 *   obj = jdai.load('data.bjd')              # or .json, .ubj, .msgpack; a file object works too
 *   jdai.save(obj, 'out.json', compression='zlib')
 *   b = jdai.dumps(obj)                      # BJData bytes (format='json' gives str)
 *   obj = jdai.loads(b)
 *   ann = jdai.encode(obj); obj = jdai.decode(ann)
 *
 * Values map as JSON does in Python (None, bool, int, float, str, list, dict), with:
 *  - typed N-D arrays (and decoded JData arrays) as numpy arrays that use jdai's buffers without
 *    a copy; column-major data keeps its memory and gets Fortran strides; complex arrays are
 *    complex64/complex128
 *  - byte arrays (BJData 'B', _ByteStream_) as bytes; char arrays ('C') as str
 *  - numbers beyond 64 bits (BJData 'H') as int, or decimal.Decimal when not whole
 *  - extensions (BJData 'E') as jdai.Extension(type, data)
 *  - text as str; bytes that are not UTF-8 survive as surrogate escapes (and are written back)
 * numpy arrays and scalars keep their element type when saved; Python ints take the smallest
 * integer type that holds them. The GIL is released while jdai parses, compresses and writes.
 */

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "jdai/jdai.hpp"
#include "jdai/stream.hpp"
#include "threads.hpp"                       // jdai's stack guard (internal)

namespace py = pybind11;
using namespace jdai;

namespace {

/** @brief A BJData extension value */
struct PyExtension {
    std::uint64_t type = 0;
    py::bytes data;
};

const int kMaxDepth = 1024;

/** @brief A path argument's text: str, bytes or an os.PathLike (whose __fspath__ may return
 *  bytes; str() of those gave "b'...'", a path that is not there) */
std::string path_text(py::handle path) {
    const py::object p = py::module_::import("os").attr("fspath")(path);
    return p.cast<std::string>();               // (str: UTF-8; bytes: as they are)
}

/**
 * @brief The GIL across jdai's stack hops (jdai::on_new_stack: a nested document continues on a
 *  new thread when the calling thread's stack runs low, also inside the readers while this
 *  module's builder makes Python objects): a caller holding the GIL releases it, the new thread
 *  takes it with a thread state of its own (so it may call the C API), and a Python error left
 *  set there is carried back. Threads that do not hold the GIL hop as they are.
 */
struct PyHopState {
    PyThreadState* caller = nullptr;
    PyGILState_STATE gil = PyGILState_UNLOCKED;
    PyObject* et = nullptr, *ev = nullptr, *etb = nullptr;
};

void* py_hop_leave() {
    if (!Py_IsInitialized() || !PyGILState_Check()) {
        return nullptr;
    }

    PyHopState* s = new PyHopState();
    s->caller = PyEval_SaveThread();
    return s;
}

void* py_hop_enter(void* state) {
    if (state) {
        static_cast<PyHopState*>(state)->gil = PyGILState_Ensure();
    }

    return state;
}

void py_hop_exit(void*, void* state) {
    if (state) {
        PyHopState* s = static_cast<PyHopState*>(state);

        if (PyErr_Occurred()) {
            PyErr_Fetch(&s->et, &s->ev, &s->etb);
        }

        PyGILState_Release(s->gil);
    }
}

void py_hop_back(void* state) {
    if (state) {
        PyHopState* s = static_cast<PyHopState*>(state);
        PyEval_RestoreThread(s->caller);

        if (s->et) {
            PyErr_Restore(s->et, s->ev, s->etb);
        }

        delete s;
    }
}

const jdai::StackHopHooks kPyHopHooks = {py_hop_leave, py_hop_enter, py_hop_exit, py_hop_back};

/** @brief f() on a new 8 MiB stack (the GIL handed over by kPyHopHooks): for the conversions'
 *  own recursion past 32 levels when the thread's stack runs low */
template <typename F>
JDAI_COLD auto py_hop(F& f) -> decltype(f()) {
    return jdai::stack_hop(f);
}

inline bool py_stack_low(int depth) {
    return depth >= 32 && jdai::stack_low();
}

// ----------------------------------------------------------------------
// jdai values to Python
// ----------------------------------------------------------------------

py::object steal(PyObject* o) {
    if (!o) {
        throw py::error_already_set();
    }

    return py::reinterpret_steal<py::object>(o);
}

py::object text(const std::string& s) {
    return steal(PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "surrogateescape"));
}

const char* numpy_format(DType t, bool complex) {
    if (complex) {
        return t == DType::Single ? "complex64" : "complex128";
    }

    switch (t) {
        case DType::Int8:
            return "int8";

        case DType::UInt8:
        case DType::Byte:
            return "uint8";

        case DType::Int16:
            return "int16";

        case DType::UInt16:
            return "uint16";

        case DType::Int32:
            return "int32";

        case DType::UInt32:
            return "uint32";

        case DType::Int64:
            return "int64";

        case DType::UInt64:
            return "uint64";

        case DType::Half:
            return "float16";

        case DType::Single:
            return "float32";

        case DType::Bool:
            return "bool";

        case DType::Char:
            return "S1";

        default:
            return "float64";
    }
}

class ToPython {
    /** @brief numpy's dtype for an element type, made once */
    static const py::dtype& dtype_of(DType t, bool complex) {
        static py::dtype* cache[2][32] = {};
        const std::size_t k = static_cast<std::size_t>(t) & 31;

        if (!cache[complex][k]) {
            cache[complex][k] = new py::dtype(numpy_format(t, complex));   // kept for the process's life
        }

        return *cache[complex][k];
    }

  public:
    ~ToPython() {
        for (std::unordered_map<std::string, PyObject*>::iterator it = keys_.begin(); it != keys_.end(); ++it) {
            Py_DECREF(it->second);
        }

        for (std::size_t k = 0; k < strs_.size(); ++k) {
            Py_XDECREF(strs_[k].o);
        }
    }

    py::object operator()(const Value& v) {
        ++turn_;                            // strings of values converted before may be gone
        return steal(convert(v, 0));
    }

  private:
    std::unordered_map<std::string, PyObject*> keys_;   // member names made once (as json's memo)

    /** @brief A new reference (nullptr with a Python error set, or throws) */
    PyObject* convert(const Value& v, int depth) {
        if (JDAI_UNLIKELY(py_stack_low(depth))) {
            auto f = [&]() {
                return convert(v, depth);
            };
            return py_hop(f);
        }

        switch (v.kind()) {
            case Value::Null:
                Py_INCREF(Py_None);
                return Py_None;

            case Value::Bool:
                return PyBool_FromLong(v.as_bool() ? 1 : 0);

            case Value::Number:
                if (dtype_is_integer(v.dtype())) {
                    return dtype_is_signed(v.dtype()) ? PyLong_FromLongLong(v.as_int64()) : PyLong_FromUnsignedLongLong(v.as_uint64());
                }

                return PyFloat_FromDouble(v.as_double());

            case Value::String:
                return string(v.str());

            case Value::BigNum:
                return bignum(v.str()).release().ptr();

            case Value::Ext: {
                PyExtension e;
                e.type = v.ext().type;
                e.data = py::bytes(reinterpret_cast<const char*>(v.ext().bytes.data()), v.ext().bytes.size());
                return py::cast(e).release().ptr();
            }

            case Value::Array: {
                if (depth > kMaxDepth) {
                    throw Error("nesting deeper than " + std::to_string(kMaxDepth));
                }

                const std::vector<Value>& items = v.array_items();
                PyObject* list = PyList_New(static_cast<Py_ssize_t>(items.size()));

                if (!list) {
                    throw py::error_already_set();
                }

                for (std::size_t k = 0; k < items.size(); ++k) {
                    PyObject* x = nullptr;

                    try {
                        x = convert(items[k], depth + 1);
                    } catch (...) {
                        Py_DECREF(list);
                        throw;
                    }

                    if (!x) {
                        Py_DECREF(list);
                        throw py::error_already_set();
                    }

                    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(k), x);
                }

                return list;
            }

            case Value::Object: {
                if (depth > kMaxDepth) {
                    throw Error("nesting deeper than " + std::to_string(kMaxDepth));
                }

                PyObject* dict = PyDict_New();

                if (!dict) {
                    throw py::error_already_set();
                }

                const Members& m = v.members();

                for (std::size_t k = 0; k < m.size(); ++k) {
                    PyObject* key = name(m[k].first);
                    PyObject* x = nullptr;

                    try {
                        x = key ? convert(m[k].second, depth + 1) : nullptr;
                    } catch (...) {
                        Py_DECREF(dict);
                        throw;
                    }

                    const int bad = !x || PyDict_SetItem(dict, key, x) != 0;
                    Py_XDECREF(x);

                    if (bad) {
                        Py_DECREF(dict);
                        throw py::error_already_set();
                    }
                }

                return dict;
            }

            case Value::ND:
                return array(v.nd()).release().ptr();
        }

        Py_INCREF(Py_None);
        return Py_None;
    }

    /**
     * @brief A str for a string; copies of a Value share their string, so a list made of the same
     * few (an enumeration read back) gets the same few str objects: a small cache keyed by the
     * string's address (one compare per string, nothing kept for strings seen once). An address
     * tells a string only while its Value lives: the cache holds for one conversion (turn_)
     */
    PyObject* string(const std::string& t) {
        Str& s = strs_[(reinterpret_cast<std::uintptr_t>(&t) >> 4) & (kStrSlots - 1)];

        if (s.t == &t && s.turn == turn_) {
            Py_INCREF(s.o);
            return s.o;
        }

        PyObject* o = PyUnicode_DecodeUTF8(t.data(), static_cast<Py_ssize_t>(t.size()), "surrogateescape");

        if (o) {
            Py_XDECREF(s.o);
            Py_INCREF(o);
            s.t = &t;
            s.o = o;
            s.turn = turn_;
        }

        return o;
    }

    struct Str {
        const std::string* t = nullptr;
        PyObject* o = nullptr;
        std::uint64_t turn = 0;             ///< the conversion it was made in
    };

    static const std::size_t kStrSlots = 4096;
    std::vector<Str> strs_ = std::vector<Str>(kStrSlots);
    std::uint64_t turn_ = 0;

    /** @brief A member name: borrowed from the cache */
    PyObject* name(const std::string& k) {
        std::unordered_map<std::string, PyObject*>::iterator it = keys_.find(k);

        if (it != keys_.end()) {
            return it->second;
        }

        PyObject* s = PyUnicode_DecodeUTF8(k.data(), static_cast<Py_ssize_t>(k.size()), "surrogateescape");

        if (s) {
            keys_[k] = s;
        }

        return s;
    }

    py::object decimal_;

    py::object bignum(const std::string& s) {
        bool whole = !s.empty();

        for (std::size_t k = 0; k < s.size() && whole; ++k) {
            whole = (s[k] >= '0' && s[k] <= '9') || (k == 0 && (s[k] == '-' || s[k] == '+'));
        }

        if (whole) {
            return steal(PyLong_FromString(s.c_str(), nullptr, 10));
        }

        if (!decimal_) {
            decimal_ = py::module_::import("decimal").attr("Decimal");
        }

        return decimal_(s);
    }

  public:
    bool zero_copy_ = false;                ///< views of a mapped file: always shared, never copied

    py::object array(const NDArray& a) {
        const std::size_t n = static_cast<std::size_t>(a.numel());

        if ((a.dtype == DType::Byte || a.dtype == DType::Char) && a.dims.size() == 1 && !a.complex) {
            const char* p = reinterpret_cast<const char*>(a.bytes());

            if (a.dtype == DType::Byte) {
                return py::bytes(p, n);
            }

            return text(std::string(p, n));
        }

        std::vector<py::ssize_t> shape(a.dims.begin(), a.dims.end()), strides(a.dims.size());
        const std::size_t es = a.elem_size();
        py::ssize_t step = static_cast<py::ssize_t>(es);

        if (a.order == Order::RowMajor) {
            for (std::size_t k = a.dims.size(); k-- > 0;) {
                strides[k] = step;
                step *= std::max<py::ssize_t>(shape[k], 1);
            }
        } else {
            for (std::size_t k = 0; k < a.dims.size(); ++k) {
                strides[k] = step;
                step *= std::max<py::ssize_t>(shape[k], 1);
            }
        }

        if (a.dtype == DType::Half && a.complex) {
            // numpy has no complex half: widen to complex64, in the array's own memory order (a
            // float array of the shape held n values, not the 2n written: a heap overflow)
            std::vector<py::ssize_t> cstrides(a.dims.size());
            py::ssize_t cstep = 8;

            for (std::size_t j = 0; j < a.dims.size(); ++j) {
                const std::size_t k = a.order == Order::RowMajor ? a.dims.size() - 1 - j : j;
                cstrides[k] = cstep;
                cstep *= std::max<py::ssize_t>(shape[k], 1);
            }

            py::array out(py::dtype("complex64"), shape, cstrides);
            float* d = static_cast<float*>(out.mutable_data());
            const std::uint16_t* s = a.data<std::uint16_t>();

            for (std::size_t k = 0; k < 2 * n; ++k) {
                d[k] = half_to_float(s[k]);
            }

            return std::move(out);
        }

        const py::dtype& dt = dtype_of(a.dtype, a.complex);

        // small arrays: copied into numpy's own memory (cheaper than sharing jdai's buffer with a capsule)
        if (!a.buf.owner || n == 0 || (a.nbytes() <= (std::size_t(64) << 10) && !zero_copy_)) {
            py::array out(dt, shape, strides);

            if (n) {
                std::memcpy(out.mutable_data(), a.bytes(), a.nbytes());
            }

            return out;
        }

        // the numpy array holds a share of jdai's buffer
        std::shared_ptr<void>* keep = new std::shared_ptr<void>(a.buf.owner);
        py::capsule owner(keep, [](void* p) {
            delete static_cast<std::shared_ptr<void>*>(p);
        });
        return py::array(dt, shape, strides, a.bytes(), owner);
    }
};

// ----------------------------------------------------------------------
// documents straight to Python objects (a jdai::Builder): no jdai::Value tree in between
// ----------------------------------------------------------------------

class PyBuilder : public Builder {
  public:
    ~PyBuilder() {
        for (std::size_t k = 0; k < stack_.size(); ++k) {
            Py_XDECREF(stack_[k].dict);
        }

        for (PyObject* o : items_) {
            Py_XDECREF(o);
        }

        for (PyObject* o : roots_) {
            Py_XDECREF(o);
        }

        for (std::size_t k = 0; k < slots_.size(); ++k) {
            Py_XDECREF(slots_[k].box);
            Py_XDECREF(slots_[k].key);
        }

        for (std::unordered_map<std::string, PyObject*>::iterator it = names_.begin(); it != names_.end(); ++it) {
            Py_DECREF(it->second);
        }

        for (std::size_t k = 0; k < strs_.size(); ++k) {
            Py_XDECREF(strs_[k].second);
        }
    }

    /** @brief The document: its one root, or a list of its roots */
    py::object result() {
        if (roots_.size() == 1) {
            PyObject* r = roots_[0];
            roots_.clear();
            return steal(r);
        }

        PyObject* l = PyList_New(static_cast<Py_ssize_t>(roots_.size()));

        if (!l) {
            throw py::error_already_set();
        }

        for (std::size_t k = 0; k < roots_.size(); ++k) {
            PyList_SET_ITEM(l, static_cast<Py_ssize_t>(k), roots_[k]);
        }

        roots_.clear();
        return steal(l);
    }

    void null() {
        Py_INCREF(Py_None);
        put(Py_None);
    }

    void boolean(bool b) {
        put(PyBool_FromLong(b ? 1 : 0));
    }

    void integer(std::int64_t v, DType) {
        put(PyLong_FromLongLong(v));
    }

    void uinteger(std::uint64_t v, DType) {
        put(PyLong_FromUnsignedLongLong(v));
    }

    void real(double v, DType) {
        put(PyFloat_FromDouble(v));
    }

    void string(const char* p, std::size_t n) {
        // the same string again (an enumeration's keys, replayed) gets the same str
        const std::size_t slot = (reinterpret_cast<std::uintptr_t>(p) >> 3) & (kSlots - 1);

        // an address can be used again for other text (a scratch buffer, freed keys): the bytes decide
        if (strs_[slot].first == p && lens_[slot] == n && strs_[slot].second) {
            Py_ssize_t m = 0;
            const char* u = PyUnicode_AsUTF8AndSize(strs_[slot].second, &m);

            if (u && static_cast<std::size_t>(m) == n && std::memcmp(u, p, n) == 0) {
                Py_INCREF(strs_[slot].second);
                put(strs_[slot].second);
                return;
            }

            PyErr_Clear();
        }

        PyObject* o = PyUnicode_DecodeUTF8(p, static_cast<Py_ssize_t>(n), "surrogateescape");

        if (o && n <= 64) {
            Py_XDECREF(strs_[slot].second);
            Py_INCREF(o);
            strs_[slot] = std::make_pair(p, o);
            lens_[slot] = n;
        }

        put(o);
    }

    void bignum(const char* p, std::size_t n) {
        put(tp_(Value::bignum(std::string(p, n))).release().ptr());
    }

    void begin_array(std::size_t) {
        Frame f;
        f.first = items_.size();
        f.waits = waiting_.size();
        stack_.push_back(f);
    }

    void end_array() {
        const Frame f = stack_.back();
        const std::size_t n = items_.size() - f.first;
        PyObject* l = PyList_New(static_cast<Py_ssize_t>(n));

        if (!l) {
            throw py::error_already_set();
        }

        stack_.pop_back();

        for (std::size_t k = 0; k < n; ++k) {
            PyList_SET_ITEM(l, static_cast<Py_ssize_t>(k), items_[f.first + k]);
        }

        items_.resize(f.first);

        for (std::size_t k = f.waits; k < waiting_.size(); ++k) {   // placeholders: now in a list
            Slot& t = slot(waiting_[k].second);
            Py_INCREF(l);
            t.box = l;
            t.index = static_cast<Py_ssize_t>(waiting_[k].first - f.first);
        }

        waiting_.resize(f.waits);
        put(l);
    }

    void begin_object(std::size_t) {
        Frame f;
        f.dict = PyDict_New();

        if (!f.dict) {
            throw py::error_already_set();
        }

        stack_.push_back(f);
    }

    void key(const char* p, std::size_t n) {
        // the names seen lately, by their length and end bytes: no string made, nothing hashed
        std::uint64_t h = n;

        if (n >= 8) {
            std::uint64_t a, b;
            std::memcpy(&a, p, 8);
            std::memcpy(&b, p + n - 8, 8);
            h ^= a ^ (b * 0x9E3779B97F4A7C15ULL);
        } else {
            for (std::size_t j = 0; j < n; ++j) {
                h = (h << 8) ^ static_cast<unsigned char>(p[j]);
            }
        }

        Recent& r = recent_[static_cast<std::size_t>((h * 0x9E3779B97F4A7C15ULL) >> 54)];   // 1024 of them

        if (r.name && r.n == n && std::memcmp(r.text, p, n) == 0) {
            stack_.back().key = r.name;
            return;
        }

        std::string k(p, n);
        std::unordered_map<std::string, PyObject*>::iterator it = names_.find(k);

        if (it == names_.end()) {
            PyObject* s = PyUnicode_DecodeUTF8(p, static_cast<Py_ssize_t>(n), "surrogateescape");

            if (!s) {
                throw py::error_already_set();
            }

            it = names_.insert(std::make_pair(k, s)).first;
        }

        r.text = it->first.data();          // (a map's nodes stay where they are)
        r.n = n;
        r.name = it->second;
        stack_.back().key = it->second;     // borrowed from the cache
    }

    void end_object() {
        PyObject* d = stack_.back().dict;
        stack_.back().dict = nullptr;
        stack_.pop_back();
        put(d);
    }

    void ndarray(NDArray&& a) {
        put(tp_.array(a).release().ptr());  // straight to numpy, no Value around it
    }

    /** @brief Arrays as views of the mapped file (load(view=True)) */
    void views(bool on) {
        tp_.zero_copy_ = on;
    }

    void value(Value&& v) {
        put(tp_(v).release().ptr());
    }

    void heavy(const std::function<void()>& work) {
        py::gil_scoped_release nogil;      // decoding and decompression need no Python
        work();
    }

    bool fills() const {
        return true;
    }

    /** @brief None for now: in a dict, its name kept; in a list, its index once the list is made */
    void placeholder(std::size_t id) {
        Slot& t = slot(id);

        if (stack_.empty()) {
            t.index = static_cast<Py_ssize_t>(roots_.size());
        } else if (stack_.back().dict) {
            Py_INCREF(stack_.back().dict);
            Py_INCREF(stack_.back().key);
            t.box = stack_.back().dict;
            t.key = stack_.back().key;
        } else {
            waiting_.push_back(std::make_pair(items_.size(), id));
        }

        Py_INCREF(Py_None);
        put(Py_None);
    }

    void fill(std::size_t id, Value&& v) {
        Slot t = slot(id);
        slots_[id] = Slot();
        PyObject* o = tp_(v).release().ptr();
        int bad = 0;

        if (t.key) {
            bad = PyDict_SetItem(t.box, t.key, o);   // the same name: its place in the dict kept
            Py_DECREF(o);
        } else if (t.box) {
            bad = PyList_SetItem(t.box, t.index, o);   // takes o, lets None go
        } else {
            std::swap(roots_[static_cast<std::size_t>(t.index)], o);
            Py_DECREF(o);
        }

        Py_XDECREF(t.box);
        Py_XDECREF(t.key);

        if (bad) {
            throw py::error_already_set();
        }
    }

  private:
    struct Frame {
        PyObject* dict = nullptr;           ///< an object being built
        PyObject* key = nullptr;            ///< its next member's name (borrowed)
        std::size_t first = 0;              ///< a list: where its items begin in items_
        std::size_t waits = 0;              ///< and its placeholders in waiting_
    };

    /** @brief Where a placeholder stands: a dict and name, a list and index, or roots_[index] */
    struct Slot {
        PyObject* box = nullptr;            ///< owned
        PyObject* key = nullptr;            ///< owned
        Py_ssize_t index = 0;
    };

    std::vector<Slot> slots_;

    Slot& slot(std::size_t id) {
        if (id >= slots_.size()) {
            slots_.resize(id + 1);
        }

        return slots_[id];
    }

    static const std::size_t kSlots = 1024;
    std::vector<Frame> stack_;
    std::vector<PyObject*> items_;          ///< the items so far of the open lists, outer ones first (owned)
    std::vector<std::pair<std::size_t, std::size_t>> waiting_;   ///< their placeholders: (place in items_, id)
    std::vector<PyObject*> roots_;
    std::unordered_map<std::string, PyObject*> names_;

    /** @brief A name of names_ and its text */
    struct Recent {
        const char* text = nullptr;
        std::size_t n = 0;
        PyObject* name = nullptr;
    };

    std::vector<Recent> recent_ = std::vector<Recent>(1024);
    std::vector<std::pair<const char*, PyObject*>> strs_ = std::vector<std::pair<const char*, PyObject*>>(kSlots, std::make_pair(nullptr, nullptr));
    std::vector<std::size_t> lens_ = std::vector<std::size_t>(kSlots, 0);
    ToPython tp_;

    /** @brief A new reference into the open container (or as a root) */
    void put(PyObject* o) {
        if (!o) {
            throw py::error_already_set();
        }

        if (stack_.empty()) {
            roots_.push_back(o);
            return;
        }

        Frame& f = stack_.back();

        if (f.dict) {
            const int bad = PyDict_SetItem(f.dict, f.key, o);
            Py_DECREF(o);

            if (bad) {
                throw py::error_already_set();
            }
        } else {
            items_.push_back(o);
        }
    }
};

// ----------------------------------------------------------------------
// Python objects to jdai values
// ----------------------------------------------------------------------

class PyBjdataWriter;

class FromPython {
  public:
    friend class PyBjdataWriter;           // its UTF-8 rules, for the same bytes

    FromPython() {
        py::module_ np = py::module_::import("numpy");
        generic_ = np.attr("generic");
        ascontiguous_ = np.attr("ascontiguousarray");
        decimal_ = py::module_::import("decimal").attr("Decimal");
    }

    /** @brief The arrays whose memory the values use: alive until the values are gone */
    std::vector<py::object> keep;

    Value operator()(py::handle o, int depth = 0) {
        if (JDAI_UNLIKELY(py_stack_low(depth))) {
            auto f = [&]() {
                return (*this)(o, depth);
            };
            return py_hop(f);
        }

        PyObject* p = o.ptr();

        if (p == Py_None) {
            return Value();
        }

        if (PyBool_Check(p)) {
            return Value(p == Py_True);
        }

        if (PyLong_Check(p)) {
            return integer(p);
        }

        if (PyFloat_Check(p)) {
            return Value(PyFloat_AS_DOUBLE(p));
        }

        if (PyUnicode_Check(p)) {
            return Value(utf8(p));
        }

        if (PyDict_Check(p)) {
            deeper(depth);
            Value obj = Value::object();
            Members& m = obj.members_mut();
            m.reserve(static_cast<std::size_t>(PyDict_Size(p)));
            PyObject* k, *val;
            Py_ssize_t pos = 0;

            while (PyDict_Next(p, &pos, &k, &val)) {
                m.push_back(std::make_pair(key(k), (*this)(val, depth + 1)));
            }

            return obj;
        }

        if (PyList_Check(p) || PyTuple_Check(p)) {
            deeper(depth);
            const bool list = PyList_Check(p) != 0;
            const Py_ssize_t n = list ? PyList_GET_SIZE(p) : PyTuple_GET_SIZE(p);
            std::vector<Value> items;
            items.reserve(static_cast<std::size_t>(n));

            for (Py_ssize_t k = 0; k < n; ++k) {
                items.push_back((*this)(list ? PyList_GET_ITEM(p, k) : PyTuple_GET_ITEM(p, k), depth + 1));
            }

            return Value::array(std::move(items));
        }

        if (py::isinstance<py::array>(o)) {
            return array(py::reinterpret_borrow<py::array>(o), depth);
        }

        if (PyObject_IsInstance(p, generic_.ptr()) == 1) {
            return array(py::array(py::reinterpret_borrow<py::object>(o)), depth);
        }

        if (PyBytes_Check(p) || PyByteArray_Check(p) || PyMemoryView_Check(p)) {
            std::string b;

            if (PyBytes_Check(p)) {
                b.assign(PyBytes_AS_STRING(p), static_cast<std::size_t>(PyBytes_GET_SIZE(p)));
            } else {
                py::buffer_info info = py::reinterpret_borrow<py::buffer>(o).request();
                b.assign(static_cast<const char*>(info.ptr), static_cast<std::size_t>(info.size * info.itemsize));
            }

            NDArray a = NDArray::make(DType::Byte, std::vector<std::uint64_t>(1, b.size()));

            if (!b.empty()) {
                std::memcpy(a.mutable_bytes(), b.data(), b.size());
            }

            return Value(std::move(a));
        }

        if (py::isinstance<PyExtension>(o)) {
            const PyExtension& e = o.cast<const PyExtension&>();
            const std::string b = e.data;
            return Value::extension(e.type, std::vector<std::uint8_t>(b.begin(), b.end()));
        }

        if (PyObject_IsInstance(p, decimal_.ptr()) == 1) {
            return Value::bignum(py::str(o).cast<std::string>());
        }

        if (PyObject_HasAttrString(p, "__dlpack__")) {
            // PyTorch, JAX, CuPy ... tensors in host memory: a numpy view of them (no copy); others
            // (on a GPU) through __array__ below, where the library copies them to the host
            try {
                return (*this)(py::module_::import("numpy").attr("from_dlpack")(o), depth);
            } catch (const py::error_already_set&) {
                if (!PyObject_HasAttrString(p, "__array__")) {
                    throw;
                }
            }
        }

        if (PyObject_HasAttrString(p, "__array__")) {
            return (*this)(py::module_::import("numpy").attr("asarray")(o), depth);
        }

        if (PyObject_HasAttrString(p, "tolist")) {
            return (*this)(o.attr("tolist")(), depth);
        }

        throw py::type_error(std::string("jdai cannot store values of type ") + Py_TYPE(p)->tp_name);
    }

  private:
    py::object generic_, ascontiguous_, decimal_;

    static void deeper(int depth) {
        if (depth > kMaxDepth) {
            throw py::value_error("nesting deeper than " + std::to_string(kMaxDepth) + " (a circular reference?)");
        }
    }

    static std::string utf8(PyObject* s) {
        Py_ssize_t n = 0;
        const char* c = PyUnicode_AsUTF8AndSize(s, &n);

        if (c) {
            return std::string(c, static_cast<std::size_t>(n));
        }

        PyErr_Clear();                      // lone surrogates (bytes that were not UTF-8)
        py::object b = steal(PyUnicode_AsEncodedString(s, "utf-8", "surrogateescape"));
        return std::string(PyBytes_AS_STRING(b.ptr()), static_cast<std::size_t>(PyBytes_GET_SIZE(b.ptr())));
    }

    static std::string key(PyObject* k) {
        if (PyUnicode_Check(k)) {
            return utf8(k);
        }

        if (PyBool_Check(k)) {
            return k == Py_True ? "true" : "false";
        }

        if (k == Py_None) {
            return "null";
        }

        if (PyLong_Check(k) || PyFloat_Check(k)) {
            return py::str(k).cast<std::string>();   // as the json module does
        }

        throw py::type_error(std::string("dict keys must be str, int, float, bool or None, not ") + Py_TYPE(k)->tp_name);
    }

    static Value integer(PyObject* p) {
        int overflow = 0;
        const long long i = PyLong_AsLongLongAndOverflow(p, &overflow);

        if (overflow == 0) {
            if (i == -1 && PyErr_Occurred()) {
                throw py::error_already_set();
            }

            // the smallest integer type that holds it (signed first: UBJSON has no unsigned types
            // beyond uint8)
            if (i >= 0) {
                return Value::integer(i, i < 256 ? DType::UInt8
                                      : i < 32768 ? DType::Int16
                                      : i < 65536 ? DType::UInt16
                                      : i <= 2147483647LL ? DType::Int32
                                      : i <= 4294967295LL ? DType::UInt32 : DType::Int64);
            }

            return Value::integer(i, i >= -128 ? DType::Int8 : i >= -32768 ? DType::Int16 : i >= -2147483647LL - 1 ? DType::Int32 : DType::Int64);
        }

        if (overflow > 0) {
            const unsigned long long u = PyLong_AsUnsignedLongLong(p);

            if (!PyErr_Occurred()) {
                return Value::uinteger(u, DType::UInt64);
            }

            PyErr_Clear();
        }

        return Value::bignum(py::str(p).cast<std::string>());
    }

    static bool dtype_of(const py::dtype& d, DType& t, bool& complex) {
        const char k = d.kind();
        const py::ssize_t s = d.itemsize();
        complex = false;

        switch (k) {
            case 'b':
                t = DType::Bool;
                return true;

            case 'i':
                t = s == 1 ? DType::Int8 : s == 2 ? DType::Int16 : s == 4 ? DType::Int32 : DType::Int64;
                return s == 1 || s == 2 || s == 4 || s == 8;

            case 'u':
                t = s == 1 ? DType::UInt8 : s == 2 ? DType::UInt16 : s == 4 ? DType::UInt32 : DType::UInt64;
                return s == 1 || s == 2 || s == 4 || s == 8;

            case 'f':
                t = s == 2 ? DType::Half : s == 4 ? DType::Single : DType::Double;
                return s == 2 || s == 4 || s == 8;

            case 'c':
                complex = true;
                t = s == 8 ? DType::Single : DType::Double;
                return s == 8 || s == 16;

            default:
                return false;
        }
    }

    Value array(py::array a, int depth) {
        DType t;
        bool complex;

        if (!dtype_of(a.dtype(), t, complex)) {
            // strings, objects, ...: as the nested lists they hold
            return (*this)(a.attr("tolist")(), depth);
        }

        const char bo = a.dtype().attr("byteorder").cast<std::string>()[0];
        const std::uint16_t one = 1;
        const bool little = *reinterpret_cast<const std::uint8_t*>(&one) == 1;

        if ((bo == '>' && little) || (bo == '<' && !little)) {
            a = py::array(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
        }

        if (a.ndim() == 0) {
            if (complex) {
                a = py::array(a.attr("reshape")(1));
            } else {
                const void* d = a.data();

                switch (t) {
                    case DType::Bool:
                        return Value(*static_cast<const bool*>(d));

                    case DType::Int8:
                        return Value::integer(*static_cast<const std::int8_t*>(d), t);

                    case DType::UInt8:
                        return Value::integer(*static_cast<const std::uint8_t*>(d), t);

                    case DType::Int16:
                        return Value::integer(*static_cast<const std::int16_t*>(d), t);

                    case DType::UInt16:
                        return Value::integer(*static_cast<const std::uint16_t*>(d), t);

                    case DType::Int32:
                        return Value::integer(*static_cast<const std::int32_t*>(d), t);

                    case DType::UInt32:
                        return Value::integer(*static_cast<const std::uint32_t*>(d), t);

                    case DType::Int64:
                        return Value::integer(*static_cast<const std::int64_t*>(d), t);

                    case DType::UInt64:
                        return Value::uinteger(*static_cast<const std::uint64_t*>(d), t);

                    case DType::Half:
                        return Value::number(t, half_to_float(*static_cast<const std::uint16_t*>(d)));

                    case DType::Single:
                        return Value::number(t, *static_cast<const float*>(d));

                    default:
                        return Value::number(t, *static_cast<const double*>(d));
                }
            }
        }

        const int flags = a.flags();
        Order order = Order::RowMajor;

        if (!(flags & py::array::c_style)) {
            if (flags & py::array::f_style) {
                order = Order::ColMajor;
            } else {
                a = py::array(ascontiguous_(a));
            }
        }

        NDArray nd;
        nd.dtype = t;
        nd.complex = complex;
        nd.order = order;

        for (py::ssize_t k = 0; k < a.ndim(); ++k) {
            nd.dims.push_back(static_cast<std::uint64_t>(a.shape(k)));
        }

        // the array's own memory, kept alive by `keep` for as long as the values live
        nd.buf.data = static_cast<std::uint8_t*>(const_cast<void*>(a.data()));
        nd.buf.size = static_cast<std::size_t>(a.nbytes());
        nd.buf.owner = std::shared_ptr<void>(nd.buf.data, [](void*) {});
        keep.push_back(a);
        return Value(std::move(nd));
    }
};

// ----------------------------------------------------------------------
// options
// ----------------------------------------------------------------------

Format format_arg(const std::string& s) {
    Format f = Format::Auto;

    if (s.empty()) {
        return f;
    }

    if (s == "mp" || s == "msgpk") {
        return Format::MessagePack;
    }

    if (!format_from_name(s, f)) {
        throw py::value_error("unknown format '" + s + "' (json, bjdata, ubjson, msgpack, yaml or auto)");
    }

    return f;
}

LoadOptions load_options(const std::string& format, bool decode, const std::string& order, const std::string& soa, bool zero_copy) {
    LoadOptions o;
    o.format = format_arg(format);
    o.decode = decode;

    if (order == "C" || order == "c" || order == "row") {
        o.jdata.order = DecodeOptions::RowMajor;
    } else if (order == "F" || order == "f" || order == "col" || order == "column") {
        o.jdata.order = DecodeOptions::ColMajor;
    } else if (!(order.empty() || order == "keep" || order == "K")) {
        throw py::value_error("order must be 'keep', 'C' or 'F'");
    }

    if (soa == "columns") {
        o.binary.soa_columns = true;
    } else if (!(soa.empty() || soa == "records")) {
        throw py::value_error("soa must be 'records' or 'columns'");
    }

    o.binary.zero_copy = zero_copy;
    o.json.integers = true;                 // 1 is an int, as json.loads reads it
    return o;
}

SaveOptions save_options(const std::string& format, bool encode, py::object compression, int level, std::uint64_t compress_min,
                         bool annotate, py::object shuffle, py::object chunks, py::object indent, int float_digits,
                         const std::string& nonfinite, py::object soa, double soa_threshold, bool compact, py::object mmap = py::none(), bool enums = true,
                         std::size_t align = 0) {
    SaveOptions o;
    o.format = format_arg(format);
    o.encode = encode;

    if (!compression.is_none()) {
        // a codec, or a list of several (applied from the last to the first; stored as given)
        std::vector<std::string> names;

        if (py::isinstance<py::str>(compression)) {
            names.push_back(compression.cast<std::string>());
        } else {
            for (py::handle h : compression) {
                names.push_back(py::str(h).cast<std::string>());
            }

            if (names.empty()) {
                throw py::value_error("compression: an empty list of codecs");
            }
        }

        o.jdata.compression.clear();

        for (std::size_t k = 0; k < names.size(); ++k) {
            if (names.size() > 1 && (names[k].empty() || names[k].find(',') != std::string::npos)) {
                throw py::value_error("compression: a codec name '" + names[k] + "'");
            }

            if (!names[k].empty() && !codec::has_method(names[k].c_str())) {
                throw py::value_error("unknown compression '" + names[k] + "'");
            }

            o.jdata.compression += (k ? "," : "") + names[k];
        }
    }

    o.jdata.level = level;
    // BJData holds N-D arrays natively (in either memory order): no annotation needed for them
    o.jdata.annotate_nd = false;
    o.jdata.keep_order = true;
    o.jdata.compress_min = compress_min;
    o.jdata.annotate = annotate;
    // True: by the element size (as -1); False: none; an int: as given (-1, or a byte count)
    o.jdata.shuffle = py::isinstance<py::bool_>(shuffle) ? (shuffle.cast<bool>() ? -1 : 0) : shuffle.cast<int>();

    if (!chunks.is_none()) {
        // "auto", a shape, or {"shape": "auto" or [...], "index": bool, "slack": int, "constants": bool}
        py::object shape = chunks;

        if (py::isinstance<py::dict>(chunks)) {
            py::dict d = chunks.cast<py::dict>();
            shape = d.contains("shape") ? py::object(d["shape"]) : py::object(py::none());
            o.jdata.chunk_index = d.contains("index") && d["index"].cast<bool>();
            o.jdata.chunk_constants = d.contains("constants") && d["constants"].cast<bool>();
            o.binary.chunk_slack = d.contains("slack") ? d["slack"].cast<std::size_t>() : 0;
        }

        if (py::isinstance<py::str>(shape)) {
            if (shape.cast<std::string>() != "auto") {
                throw py::value_error("chunks must be 'auto', a shape, or a dict with 'shape'");
            }

            o.jdata.chunk_auto = true;
        } else if (py::isinstance<py::bool_>(shape)) {
            if (shape.cast<bool>()) {
                throw py::value_error("chunks must be 'auto', a shape, False (one payload), or a dict with 'shape'");
            }

            o.jdata.block_bytes = 0;
        } else if (py::isinstance<py::int_>(shape)) {
            o.jdata.chunks.push_back(shape.cast<std::uint64_t>());
        } else if (!shape.is_none()) {
            for (py::handle c : shape) {
                o.jdata.chunks.push_back(c.cast<std::uint64_t>());
            }
        }
    }

    if (!indent.is_none()) {
        if (py::isinstance<py::str>(indent)) {
            o.json.indent = indent.cast<std::string>();
        } else {
            o.json.indent = std::string(static_cast<std::size_t>(std::max(0, indent.cast<int>())), ' ');

            if (o.json.indent.empty()) {
                o.json.indent = "\n";       // indent=0: newlines without indentation, as json.dumps
            }
        }
    }

    o.json.float_digits = float_digits;

    if (nonfinite == "null") {
        o.json.nonfinite = JsonWriteOptions::NonFiniteNull;
    } else if (nonfinite == "literal") {
        o.json.nonfinite = JsonWriteOptions::NonFiniteLiteral;
    } else if (nonfinite == "jdata") {
        o.json.nonfinite = JsonWriteOptions::NonFiniteJData;
    } else {
        throw py::value_error("nonfinite must be 'jdata', 'null' or 'literal'");
    }

    if (soa.is_none() || (py::isinstance<py::bool_>(soa) && !soa.cast<bool>())) {
        o.binary.soa = WriteOptions::SoAOff;
    } else {
        const std::string s = py::isinstance<py::bool_>(soa) ? std::string("col") : soa.cast<std::string>();

        if (s == "row" || s == "r") {
            o.binary.soa = WriteOptions::SoARow;
        } else if (s == "col" || s == "c" || s == "column") {
            o.binary.soa = WriteOptions::SoAColumn;
        } else {
            throw py::value_error("soa must be None, 'col' or 'row'");
        }
    }

    o.binary.soa_threshold = soa_threshold;
    o.binary.compact = compact;
    o.binary.typed_list_min = 0;            // a list stays a list (numpy arrays are the typed ones)
    o.json.float_point = true;              // 1.0 stays a float, as json.dumps writes it

    if (!mmap.is_none()) {
        o.mmap = mmap.cast<bool>() ? SaveOptions::MmapOn : SaveOptions::MmapOff;
    }

    o.jdata.enums = enums;
    o.binary.align = align;
    return o;
}

DecodeOptions decode_options(const std::string& order) {
    return load_options("auto", true, order, "", false).jdata;
}

// ----------------------------------------------------------------------
// the functions
// ----------------------------------------------------------------------

/** @brief keys: None, a name or path, or several; single: one was given as a str */
std::vector<std::string> key_list(py::object keys, bool& single) {
    std::vector<std::string> k;
    single = py::isinstance<py::str>(keys);

    if (keys.is_none()) {
        return k;
    }

    if (single) {
        k.push_back(keys.cast<std::string>());
        return k;
    }

    for (py::handle x : keys) {
        k.push_back(py::str(x).cast<std::string>());
    }

    return k;
}

/** @brief The result of a load with keys: the value of a single key, or a dict; KeyError for absent ones */
py::object keyed(py::object r, const std::vector<std::string>& keys, bool single) {
    if (keys.empty()) {
        return r;
    }

    py::dict d = r.cast<py::dict>();
    std::vector<std::string> missing;

    for (const std::string& k : keys) {
        if (!d.contains(k)) {
            missing.push_back(k);
        }
    }

    if (!missing.empty()) {
        std::string m;

        for (std::size_t i = 0; i < missing.size(); ++i) {
            m += (i ? ", " : "") + missing[i];
        }

        throw py::key_error(m);
    }

    return single ? py::object(d[py::str(keys[0])]) : r;
}

py::object py_loads(py::object data, const std::string& format, bool decode, const std::string& order, const std::string& soa,
                    py::object keys, bool mmap) {
    LoadOptions o = load_options(format, decode, order, soa, false);
    bool single = false;
    o.keys = key_list(keys, single);
    o.mmap = mmap;
    std::string bytes;

    if (py::isinstance<py::str>(data)) {
        bytes = data.cast<std::string>();

        if (o.format == Format::Auto) {
            // text is JSON or YAML
            o.format = format_of_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()) == Format::YAML ? Format::YAML : Format::JSON;
        }
    } else {
        py::buffer_info info = py::buffer(data).request();
        bytes.assign(static_cast<const char*>(info.ptr), static_cast<std::size_t>(info.size * info.itemsize));
    }

    if (o.keys.empty()) {
        // straight to Python objects (the interpreter lock is let go while payloads are decoded)
        PyBuilder pb;
        load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), pb, o);
        return pb.result();
    }

    Value v;
    {
        py::gil_scoped_release nogil;
        v = load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), o);
    }
    return keyed(ToPython()(v), o.keys, single);
}

py::object py_load(py::object path, const std::string& format, bool decode, const std::string& order, const std::string& soa,
                   py::object keys, bool mmap, bool view) {
    if (py::hasattr(path, "read") && !py::isinstance<py::str>(path)) {
        py::object data = path.attr("read")();
        std::string fmt = format;

        if ((fmt.empty() || fmt == "auto") && py::isinstance<py::str>(data)) {
            fmt = "json";
        }

        return py_loads(data, fmt, decode, order, soa, keys, mmap);
    }

    const std::string p = path_text(path);
    LoadOptions o = load_options(format, decode, order, soa, view);
    bool single = false;
    o.keys = key_list(keys, single);
    o.mmap = mmap;

    if (o.keys.empty()) {
        PyBuilder pb;
        pb.views(view);
        jdai::load(p, pb, o);
        return pb.result();
    }

    Value v;
    {
        py::gil_scoped_release nogil;
        v = jdai::load(p, o);
    }
    ToPython tp;
    tp.zero_copy_ = view;
    return keyed(tp(v), o.keys, single);
}

/** @brief After an update: the file repacked when more than `share` of it is moved data (0: never) */
void repack_over(const std::string& p, double share) {
    if (share > 0) {
        py::gil_scoped_release nogil;

        if (jdai::moved_fraction(p) > share) {
            jdai::repack(p);
        }
    }
}

/** @brief A numpy-style region (ints and step-1 slices, fewer entries than axes allowed) of an array
 *  of dimensions size, as [lo, hi) and the axes ints drop; false for other indices (steps, ...) */
bool region_bounds(const py::tuple& idx, const std::vector<std::uint64_t>& size, std::vector<std::uint64_t>& lo,
                   std::vector<std::uint64_t>& hi, std::vector<int>& drop) {
    bool plain = !size.empty() && idx.size() <= size.size();

    for (std::size_t k = 0; plain && k < size.size(); ++k) {
        const py::ssize_t n = static_cast<py::ssize_t>(size[k]);

        if (k >= idx.size()) {
            lo.push_back(0);
            hi.push_back(size[k]);
        } else if (py::isinstance<py::slice>(idx[k])) {
            py::ssize_t a, b, st, len;

            if (!idx[k].cast<py::slice>().compute(n, &a, &b, &st, &len)) {
                throw py::error_already_set();
            }

            if (st != 1) {
                plain = false;
                break;
            }

            lo.push_back(static_cast<std::uint64_t>(a));
            hi.push_back(static_cast<std::uint64_t>(std::max(a, b)));
        } else if (py::isinstance<py::int_>(idx[k])) {
            py::ssize_t i = idx[k].cast<py::ssize_t>();
            i = i < 0 ? i + n : i;

            if (i < 0 || i >= n) {
                throw py::index_error("index out of range for axis " + std::to_string(k));
            }

            lo.push_back(static_cast<std::uint64_t>(i));
            hi.push_back(static_cast<std::uint64_t>(i + 1));
            drop.push_back(static_cast<int>(k));
        } else {
            plain = false;
        }
    }

    return plain;
}

/** @brief Write values into a region of an array member stored in N-D tiles: only the tiles the
 *  region meets are decoded, changed and rewritten, each in its slot (its chunk and the slack after
 *  it); when one no longer fits, the member is rewritten whole with the same layout. Returns whether
 *  the update was done in place */
py::object py_update_region_once(py::object path, const std::string& key, py::object region, py::object values, bool constants);

py::object py_update_region(py::object path, const std::string& key, py::object region, py::object values, bool constants, double repack_share) {
    py::object r = py_update_region_once(path, key, region, values, constants);
    repack_over(path_text(path), repack_share);
    return r;
}

py::object py_update_region_once(py::object path, const std::string& key, py::object region, py::object values, bool constants) {
    const std::string p = path_text(path);
    LoadOptions o = load_options("auto", false, "keep", "records", true);
    py::tuple idx = py::isinstance<py::tuple>(region) ? region.cast<py::tuple>() : py::make_tuple(region);
    ChunkedArray ca;
    bool tiled;
    {
        py::gil_scoped_release nogil;
        tiled = ca.open(p, key, o);
    }

    std::vector<std::uint64_t> lo, hi, blo, bhi;
    std::vector<int> drop;

    if (!tiled) {
        // uncompressed elements are written where they lie in the file; any other array whole
        o.keys.assign(1, key);
        o.binary.zero_copy = true;          // (looked at for its shape and type: nothing copied)
        Value v;
        {
            py::gil_scoped_release nogil;
            v = jdai::load(p, o);
            v = jdata_decode(v, o.jdata);
        }
        const Value* m = v.is_object() ? v.find(key) : nullptr;

        if (!m) {
            throw py::key_error(key);
        }

        if (!m->is_ndarray()) {
            throw py::value_error(key + " is not an array");
        }

        if (!region_bounds(idx, m->nd().dims, lo, hi, drop)) {
            throw py::index_error("update_region takes ints and step-1 slices");
        }

        py::tuple shape(lo.size());

        for (std::size_t k = 0; k < lo.size(); ++k) {
            if (hi[k] <= lo[k]) {
                return py::bool_(true);
            }

            shape[k] = py::int_(hi[k] - lo[k]);
        }

        // (broadcast as v[region] = values does, the axes that ints drop put back)
        const py::object np = py::module_::import("numpy");
        py::object box = np.attr("empty")(shape, py::arg("dtype") = ToPython()(*m).attr("dtype"));
        py::tuple sub(lo.size());

        for (std::size_t k = 0, di = 0; k < lo.size(); ++k) {
            const bool one = di < drop.size() && drop[di] == static_cast<int>(k);
            sub[k] = one ? py::object(py::int_(0)) : py::object(py::slice(0, static_cast<py::ssize_t>(hi[k] - lo[k]), 1));
            di += one;
        }

        box.attr("__setitem__")(sub, values);
        FromPython conv;
        const Value nb = conv(box);
        v = Value();
        bool inplace;
        {
            py::gil_scoped_release nogil;
            inplace = jdai::update_region(p, key, lo, nb.nd());
        }
        return py::bool_(inplace);
    }

    if (!region_bounds(idx, ca.size(), lo, hi, drop)) {
        throw py::index_error("update_region takes ints and step-1 slices");
    }

    for (std::size_t k = 0; k < lo.size(); ++k) {
        if (hi[k] <= lo[k]) {
            return py::bool_(true);         // an empty region: nothing to write
        }
    }

    EncodeOptions eo;
    ca.layout(eo);
    eo.chunk_constants = constants;
    ca.tile_box(lo, hi, blo, bhi);
    Value boxv;
    {
        py::gil_scoped_release nogil;
        boxv = ca.read(blo, bhi);
    }
    py::object box = ToPython()(boxv);

    if (!box.attr("flags").attr("writeable").cast<bool>()) {
        box = box.attr("copy")();
    }

    // the region inside the box, numpy-style (ints as ints, so values broadcast as for v[region] = values)
    py::tuple sub(lo.size());
    std::size_t di = 0;

    for (std::size_t k = 0; k < lo.size(); ++k) {
        if (di < drop.size() && drop[di] == static_cast<int>(k)) {
            sub[k] = py::int_(lo[k] - blo[k]);
            ++di;
        } else {
            sub[k] = py::slice(static_cast<py::ssize_t>(lo[k] - blo[k]), static_cast<py::ssize_t>(hi[k] - blo[k]), 1);
        }
    }

    box.attr("__setitem__")(sub, values);
    FromPython conv;
    Value nb = conv(box);
    bool inplace;
    {
        py::gil_scoped_release nogil;
        inplace = nb.is_ndarray() && ca.write_tiles(blo, nb.nd(), eo);
    }

    if (inplace) {
        return py::bool_(true);
    }

    // a chunk outgrew its slot: the whole array, rewritten with the same layout
    ChunkedArray again;
    std::vector<std::uint64_t> zero;
    Value whole;
    {
        py::gil_scoped_release nogil;

        if (!again.open(p, key, o)) {
            throw Error("jdai: the member changed during the update");
        }

        zero.assign(again.size().size(), 0);
        whole = again.read(zero, again.size());
    }
    py::object a = ToPython()(whole);

    if (!a.attr("flags").attr("writeable").cast<bool>()) {
        a = a.attr("copy")();
    }

    a.attr("__setitem__")(idx, values);
    SaveOptions so;
    so.jdata = eo;
    so.jdata.compress_min = 0;
    so.jdata.annotate_nd = false;
    so.jdata.keep_order = true;
    so.binary.chunk_slack = eo.chunk_index ? 16 : 0;
    Value nv = conv(a);
    {
        py::gil_scoped_release nogil;
        jdai::update(p, key, nv, so);
    }
    return py::bool_(false);
}

/** @brief A region of one array member, numpy-style (ints and step-1 slices; ints drop their axis):
 *  through the file's JSON-Mmap table, decoding only the tiles of a chunked array the region meets;
 *  other arrays are decoded whole and indexed */
py::object py_load_region(py::object path, const std::string& key, py::object region, const std::string& order) {
    const std::string p = path_text(path);
    LoadOptions o = load_options("auto", false, order, "records", true);
    o.keys.assign(1, key);
    py::tuple idx = py::isinstance<py::tuple>(region) ? region.cast<py::tuple>() : py::make_tuple(region);
    // an array in N-D tiles, found through the table: only the chunks the region meets are read
    ChunkedArray ca;
    bool tiled;
    {
        py::gil_scoped_release nogil;
        tiled = ca.open(p, key, o);
    }
    Value v;
    const Value* m = nullptr;
    std::vector<std::uint64_t> size;

    if (tiled) {
        size = ca.size();
    } else {
        o.binary.zero_copy = true;          // (uncompressed elements stay in the file until they are asked for)
        {
            py::gil_scoped_release nogil;
            v = jdai::load(p, o);
        }
        m = v.is_object() ? v.find(key) : nullptr;

        if (!m) {
            throw py::key_error(key);
        }

        if (const Value* sz = m->is_object() ? jdata_field(*m, "_ArraySize_") : nullptr) {
            Value s = jdata_decode(*sz, o.jdata);
            py::object so = ToPython()(s);

            for (py::handle d : py::iterable(so)) {
                size.push_back(d.cast<std::uint64_t>());
            }
        }
    }

    // the region in the array's coordinates
    std::vector<std::uint64_t> lo, hi;
    std::vector<int> drop;
    const bool plain = region_bounds(idx, size, lo, hi, drop);

    Value r;
    bool done = false;

    if (plain) {
        py::gil_scoped_release nogil;

        if (tiled) {
            r = ca.read(lo, hi);
            done = true;
        } else {
            done = jdata_decode_region(*m, lo, hi, r, o.jdata);
        }
    }

    if (!done) {
        // not stored in tiles (or a stepped region): the whole array, indexed by numpy
        Value whole;
        {
            py::gil_scoped_release nogil;

            if (!m) {
                v = jdai::load(p, o);
                m = v.is_object() ? v.find(key) : nullptr;

                if (!m) {
                    throw Error("jdai: the member disappeared");
                }
            }

            whole = jdata_decode(*m, o.jdata);
        }
        return ToPython()(whole).attr("__getitem__")(idx).attr("copy")();     // (not a view of the file)
    }

    py::object a = ToPython()(r);

    if (!drop.empty()) {
        py::tuple ax(drop.size());

        for (std::size_t k = 0; k < drop.size(); ++k) {
            ax[k] = py::int_(drop[k]);
        }

        a = a.attr("squeeze")(ax);
    }

    return a;
}

/** @brief The JSON-Mmap table of a file (inline or standalone); scan: one made from its content when
 *  it has none (else None) */
py::object py_mmap(py::object path, bool scan) {
    const std::string p = path_text(path);
    MmapTable t;
    bool found;
    {
        py::gil_scoped_release nogil;
        found = read_mmap(p, t);

        if (!found && scan) {
            const std::string bytes = read_file(p);
            const std::uint8_t* b = reinterpret_cast<const std::uint8_t*>(bytes.data());
            Format f = format_of_path(p);

            if (f == Format::Auto) {
                f = format_of_bytes(b, bytes.size());
            }

            t = scan_mmap(b, bytes.size(), f == Format::JSON, f == Format::UBJSON);
            found = true;
        }
    }

    if (!found) {
        return py::none();
    }

    return ToPython()(t.to_value());
}

#define JDAI_SAVE_ARGS                                                                                                    \
    py::object compression, int level, std::uint64_t compress_min, bool annotate, py::object shuffle, py::object chunks,       \
    py::object indent, int float_digits, const std::string &nonfinite, py::object soa, double soa_threshold, bool compact, \
    py::object mmap, bool enums, std::size_t align

#define JDAI_SAVE_PASS compression, level, compress_min, annotate, shuffle, chunks, indent, float_digits, nonfinite, soa, soa_threshold, compact, mmap, enums, align

// ----------------------------------------------------------------------
// Python objects straight to BJData (a jdai::BjdataStream): no jdai::Value tree for plain values
// ----------------------------------------------------------------------

/** @brief Writes dicts, lists, str, int, float, bool and None directly, as the Value path would write
 *  them; hands everything else (numpy arrays, structures of arrays with more than plain values,
 *  unusual types) over as a Value, so the bytes are the same either way */
class PyBjdataWriter {
  public:
    PyBjdataWriter(BjdataStream& s, FromPython& fp, const SaveOptions& o, bool table)
        : s_(s), fp_(fp), o_(o), table_(table) {}

    void root(PyObject* p) {
        document(p);
        flush();
    }

  private:
    void document(PyObject* p) {
        if (PyDict_CheckExact(p) && str_keys(p) && !chunk_indexed(p)) {
            // the members the Value path writes (arrays, enumerations ...): converted first and
            // encoded together, their arrays side by side on the threads (as save() encodes a tree)
            std::vector<PyObject*> given;
            std::vector<Value> vals;
            PyObject* k, *v;
            Py_ssize_t pos = 0;

            std::vector<std::pair<PyObject*, Value>> enums;   // members made enumerations here
            std::vector<PyObject*> lists;   // lists written here

            while (PyDict_Next(p, &pos, &k, &v)) {
                Value e;
                const bool list = PyList_CheckExact(v) != 0;
                const bool isenum = list && enum_candidate(v) && enumerated(v, &e);

                if (isenum && !e.is_null()) {
                    enums.push_back(std::make_pair(v, std::move(e)));
                } else if (list && !isenum && !holds_arrays(v)) {
                    lists.push_back(v);
                } else if (isenum || list || !writes_itself(v)) {
                    given.push_back(v);
                    vals.push_back(fp_(py::handle(v), 1));
                }
            }

            std::size_t nextenum = 0, nextlist = 0;

            Value enc;
            std::size_t next = 0;

            if (vals.size() > 1) {
                enc = s_.encode_all(vals);

                if (!enc.is_array() || enc.size() != vals.size()) {
                    enc = Value();          // the list itself encoded (an enumeration): one by one instead
                }
            }

            pos = 0;
            put('{');

            while (PyDict_Next(p, &pos, &k, &v)) {
                const std::string name = text_key(k);
                key(name.data(), name.size());
                const std::string path = table_ ? mmap_member("$", name) : std::string();
                const std::size_t a = at();

                if (nextenum < enums.size() && enums[nextenum].first == v) {
                    flush();
                    s_.encoded_value(enums[nextenum].second, path);   // already as jdata_encode makes it
                    ++nextenum;
                } else if (next < given.size() && given[next] == v) {
                    if (enc.is_array()) {
                        flush();
                        s_.encoded_value(enc.array_items()[next], path);
                    } else {
                        flush();
                        s_.value(vals[next], path);
                    }

                    ++next;
                } else if (nextlist < lists.size() && lists[nextlist] == v) {
                    list(v, 1, true, path);
                    ++nextlist;
                } else {
                    any(v, 1, &path);
                }

                s_.locate(path, a, at());
            }

            put('}');
            return;
        }

        Records t;
        const Form f = PyList_CheckExact(p) ? form(p, false, t) : Given;

        if (f == Table) {
            write_table(t);
            return;
        }

        if (f == Items) {
            const Py_ssize_t n = PyList_GET_SIZE(p);
            put('[');

            for (Py_ssize_t k = 0; k < n; ++k) {
                PyObject* x = PyList_GET_ITEM(p, k);

                // the containers in a root list get locators (as the Value path's writer gives them)
                if (!table_ || plain_scalar(x)) {
                    any(x, 1, nullptr);
                } else if (PyDict_CheckExact(x) || PyList_CheckExact(x)) {
                    const std::string path = mmap_item("$", static_cast<std::uint64_t>(k));
                    const std::size_t a = at();
                    any(x, 1, &path);
                    s_.locate(path, a, at());
                } else {
                    // anything else: converted first, located when it is a container
                    const std::string path = mmap_item("$", static_cast<std::uint64_t>(k));
                    Value v = fp_(py::handle(x), 1);
                    const bool box = v.is_array() || v.is_object() || v.is_ndarray();
                    const std::size_t a = at();
                    flush();
                    s_.value(v, box ? path : std::string());

                    if (box) {
                        s_.locate(path, a, at());
                    }
                }
            }

            put(']');
            return;
        }

        give(p, 0, "$");
    }

    BjdataStream& s_;
    char buf_[1 << 14];                     ///< the bytes not yet in the stream
    std::size_t used_ = 0;
    FromPython& fp_;
    const SaveOptions& o_;
    bool table_;

    /** @brief The bytes so far given to the stream (before it writes something itself) */
    void flush() {
        if (used_) {
            s_.append(buf_, used_);
            used_ = 0;
        }
    }

    std::size_t at() const {
        return s_.pos() + used_;
    }

    void put(char c) {
        if (used_ == sizeof(buf_)) {
            flush();
        }

        buf_[used_++] = c;
    }

    void put(const char* c, std::size_t n) {
        if (n > sizeof(buf_) - used_ || n >= 2048) {
            flush();

            if (n >= 2048) {                // long text: copied once
                s_.append(c, n);
                return;
            }
        }

        std::memcpy(buf_ + used_, c, n);
        used_ += n;
    }

    /** @brief A marker and nb little-endian bytes of v, in one append */
    void marked(char m, std::uint64_t v, int nb) {
        if (sizeof(buf_) - used_ < 9) {
            flush();
        }

        char* b = buf_ + used_;
        b[0] = m;

        for (int k = 0; k < nb; ++k) {
            b[1 + k] = static_cast<char>((v >> (8 * k)) & 0xFF);
        }

        used_ += static_cast<std::size_t>(nb + 1);
    }

    void count(std::uint64_t c) {
        if (c <= 255) {
            marked('U', c, 1);
        } else if (c <= 65535) {
            marked('u', c, 2);
        } else if (c <= 4294967295ULL) {
            marked('m', c, 4);
        } else {
            marked('M', c, 8);
        }
    }

    void key(const char* c, std::size_t n) {
        if (n <= 255 && sizeof(buf_) - used_ >= n + 2) {
            char* b = buf_ + used_;
            b[0] = 'U';
            b[1] = static_cast<char>(n);
            std::memcpy(b + 2, c, n);
            used_ += n + 2;
            return;
        }

        count(n);
        put(c, n);
    }

    /** @brief A str's UTF-8 as FromPython makes it (lone surrogates escaped), written as a key */
    void key(PyObject* k) {
        if (!PyUnicode_CheckExact(k)) {
            const std::string t = FromPython::key(k);   // a number's text ...
            key(t.data(), t.size());
            return;
        }

        Py_ssize_t n = 0;
        const char* c = text_of(k, &n);

        if (c) {
            key(c, static_cast<std::size_t>(n));
        } else {
            PyErr_Clear();
            const std::string u = FromPython::utf8(k);
            key(u.data(), u.size());
        }
    }

    /** @brief A str's UTF-8 (nullptr: lone surrogates, an exception set) */
    static const char* text_of(PyObject* s, Py_ssize_t* n) {
        if (PyUnicode_IS_COMPACT_ASCII(s)) {
            *n = PyUnicode_GET_LENGTH(s);
            return static_cast<const char*>(PyUnicode_DATA(s));
        }

        return PyUnicode_AsUTF8AndSize(s, n);
    }

    static std::string text_key(PyObject* k) {
        return FromPython::utf8(k);
    }

    /** @brief A value the Value path writes (member: its top-level path, for the locators inside) */
    void give(PyObject* p, int depth, const std::string& member) {
        Value v = fp_(py::handle(p), depth);
        flush();
        s_.value(v, member);
    }

    /** @brief Whether any() writes p, no list, itself at the top level (else it gives it to the Value path) */
    bool writes_itself(PyObject* p) const {
        if (plain_scalar(p)) {
            if (PyLong_CheckExact(p)) {
                int overflow = 0;
                const long long i = PyLong_AsLongLongAndOverflow(p, &overflow);
                (void)i;

                if (overflow || PyErr_Occurred()) {
                    PyErr_Clear();
                    return false;
                }
            }

            return true;
        }

        return PyDict_CheckExact(p);
    }

    /** @brief Whether a dict is an annotation with an _ArrayChunkIndex_, which the Value path fills in
     *  with the places it writes the chunks at (looked for where the first name starts with _) */
    static bool chunk_indexed(PyObject* p) {
        PyObject* k, *v;
        Py_ssize_t pos = 0;

        if (!PyDict_Next(p, &pos, &k, &v) || !PyUnicode_Check(k) || PyUnicode_GET_LENGTH(k) == 0 || PyUnicode_READ_CHAR(k, 0) != '_') {
            return false;
        }

        return PyDict_GetItemString(p, "_ArrayChunkIndex_") != nullptr;
    }

    /** @brief Whether a list (no enumeration) is for the Value path, told from its first item where that
     *  is plain: list() has the last word */
    bool holds_arrays(PyObject* l) const {
        if (PyList_GET_SIZE(l) > 0 && PyDict_CheckExact(PyList_GET_ITEM(l, 0))) {
            PyObject* k, *v;
            Py_ssize_t pos = 0;
            bool plain = true;

            while (plain && PyDict_Next(PyList_GET_ITEM(l, 0), &pos, &k, &v)) {
                plain = plain_scalar(v) || PyDict_CheckExact(v) || PyList_CheckExact(v);
            }

            if (plain) {
                return false;
            }
        }

        Records t;
        return form(l, true, t) == Given;
    }

    /** @brief None, bool, int, float or str (exactly those types) */
    static bool plain_scalar(PyObject* x) {
        return x == Py_None || x == Py_True || x == Py_False || PyLong_CheckExact(x) || PyFloat_CheckExact(x) || PyUnicode_CheckExact(x);
    }

    static bool str_keys(PyObject* d) {
        PyObject* k, *v;
        Py_ssize_t pos = 0;

        while (PyDict_Next(d, &pos, &k, &v)) {
            if (!PyUnicode_CheckExact(k)) {
                return false;               // other keys: the Value path's conversion
            }
        }

        return true;
    }

    /** @brief Whether jdata_encode makes the list an enumeration (its test, done on the str objects);
     *  out (optional): that enumeration, as jdata_encode makes it (the distinct strings in first-seen
     *  order, codes from 1, 0 for None) */
    bool enumerated(PyObject* l, Value* out = nullptr) const {
        const Py_ssize_t n = PyList_GET_SIZE(l);

        if (!o_.encode || !o_.jdata.enums || static_cast<std::size_t>(n) < o_.jdata.enum_min || n == 0) {
            return false;
        }

        const std::size_t limit = static_cast<std::size_t>(static_cast<double>(n) * o_.jdata.enum_ratio);

        for (Py_ssize_t k = 0; k < n; ++k) {   // only str and None
            PyObject* x = PyList_GET_ITEM(l, k);

            if (x != Py_None && !PyUnicode_Check(x)) {
                return false;
            }
        }

        if (out) {
            return enumeration(l, limit, *out);
        }

        py::object seen = steal(PySet_New(nullptr));

        for (Py_ssize_t k = 0; k < n; ++k) {
            PyObject* x = PyList_GET_ITEM(l, k);

            if (x == Py_None) {
                continue;
            }

            const Py_ssize_t before = PySet_GET_SIZE(seen.ptr());

            if (PySet_Add(seen.ptr(), x) != 0) {
                PyErr_Clear();
                return true;                // the Value path decides
            }

            if (PySet_GET_SIZE(seen.ptr()) > before && static_cast<std::size_t>(before) >= limit) {
                return false;               // too many distinct strings
            }
        }

        return PySet_GET_SIZE(seen.ptr()) > 0;
    }

    /** @brief The enumeration of a list of str and None (false: not one; out empty when the Value
     *  path must decide) */
    bool enumeration(PyObject* l, std::size_t limit, Value& out) const {
        const Py_ssize_t n = PyList_GET_SIZE(l);
        py::object index = steal(PyDict_New());
        std::vector<PyObject*> keys;
        std::vector<std::uint32_t> codes(static_cast<std::size_t>(n));

        for (Py_ssize_t k = 0; k < n; ++k) {
            PyObject* x = PyList_GET_ITEM(l, k);

            if (x == Py_None) {
                codes[static_cast<std::size_t>(k)] = 0;
                continue;
            }

            PyObject* c = PyDict_GetItemWithError(index.ptr(), x);

            if (!c) {
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    out = Value();
                    return true;            // the Value path decides
                }

                if (keys.size() >= limit) {
                    return false;           // too many distinct strings
                }

                keys.push_back(x);
                py::object code = steal(PyLong_FromSize_t(keys.size()));

                if (PyDict_SetItem(index.ptr(), x, code.ptr()) != 0) {
                    PyErr_Clear();
                    out = Value();
                    return true;
                }

                codes[static_cast<std::size_t>(k)] = static_cast<std::uint32_t>(keys.size());
            } else {
                codes[static_cast<std::size_t>(k)] = static_cast<std::uint32_t>(PyLong_AsUnsignedLong(c));
            }
        }

        if (keys.empty()) {
            return false;
        }

        // as Encoder::enumerate: the smallest unsigned code type; the codes annotated when compressed
        const DType t = keys.size() < 256 ? DType::UInt8 : keys.size() < 65536 ? DType::UInt16 : DType::UInt32;
        NDArray c = NDArray::make(t, std::vector<std::uint64_t>(1, static_cast<std::uint64_t>(n)));

        for (std::size_t k = 0; k < codes.size(); ++k) {
            if (t == DType::UInt8) {
                c.mutable_data<std::uint8_t>()[k] = static_cast<std::uint8_t>(codes[k]);
            } else if (t == DType::UInt16) {
                c.mutable_data<std::uint16_t>()[k] = static_cast<std::uint16_t>(codes[k]);
            } else {
                c.mutable_data<std::uint32_t>()[k] = codes[k];
            }
        }

        std::vector<Value> kv;
        kv.reserve(keys.size());

        for (std::size_t k = 0; k < keys.size(); ++k) {
            kv.push_back(Value(FromPython::utf8(keys[k])));
        }

        const bool zip = !o_.jdata.compression.empty() && c.numel() > o_.jdata.compress_min;
        Members m;
        m.push_back(std::make_pair(std::string("_EnumKey_"), Value::array(std::move(kv))));
        m.push_back(std::make_pair(std::string("_EnumValue_"), zip ? jdata_encode(Value(std::move(c)), o_.jdata) : Value(std::move(c))));
        out = Value::object(std::move(m));
        return true;
    }

    /** @brief A list that is an enumeration written as one (true); false: not one, written as a list */
    bool enum_or_give(PyObject* l, int depth, const std::string* member) {
        Value e;

        if (!enumerated(l, &e)) {
            return false;
        }

        if (e.is_null()) {
            give(l, depth, member ? *member : std::string());   // the Value path decides
        } else {
            flush();
            s_.encoded_value(e, member ? *member : std::string());
        }

        return true;
    }

    /** @brief Whether a list starts as an enumeration would (a str, or None) */
    static bool enum_candidate(PyObject* l) {
        if (PyList_GET_SIZE(l) < 2) {
            return false;
        }

        PyObject* x = PyList_GET_ITEM(l, 0);
        return PyUnicode_Check(x) || x == Py_None;
    }

    /** @brief How a list is written */
    enum Form {
        Items,                              ///< as a list of its items
        Table,                              ///< as a structure of arrays, by write_table
        Given                               ///< as the Value path decides
    };

    struct Field;

    /** @brief Records of the same members: a field each; the values record by record (borrowed) */
    struct Records {
        std::size_t n = 0;                  ///< records
        std::vector<PyObject*> cells;
        std::vector<Field> fields;
    };

    /** @brief A column of a structure of arrays, of the kinds the writer's soa_fields makes from plain
     *  values */
    struct Field {
        enum Kind { Bool, Int, Float, FixedText, DictText, OffsetText, Sub } kind = Bool;
        PyObject* name = nullptr;
        char marker = 'U';                  ///< Int: its type; DictText, OffsetText: the index type
        int width = 1;                      ///< bytes of a value or index
        std::size_t fixed = 0;              ///< FixedText: the bytes of each
        std::vector<PyObject*> dict;        ///< DictText: the distinct strings, in first-seen order
        std::vector<std::uint32_t> codes;   ///< DictText: each record's
        std::unique_ptr<Records> sub;
    };

    /** @brief Whether the Value path may write a list differently than as its items: an enumeration,
     *  or a structure of arrays (records with the same keys); t: the latter, when it is made of plain
     *  values */
    Form form(PyObject* l, bool enums_checked, Records& t) const {
        const Py_ssize_t n = PyList_GET_SIZE(l);

        if (!enums_checked && enum_candidate(l) && enumerated(l)) {
            return Given;
        }

        if (o_.binary.soa == WriteOptions::SoAOff || o_.binary.soa_records_only || n < 2) {
            return Items;
        }

        PyObject* first = PyList_GET_ITEM(l, 0);

        if (PyList_Check(first) || PyTuple_Check(first)) {
            // a grid of records? follow the first items down
            PyObject* x = first;

            while ((PyList_Check(x) && PyList_GET_SIZE(x) >= 2) || (PyTuple_Check(x) && PyTuple_GET_SIZE(x) >= 2)) {
                x = PyList_Check(x) ? PyList_GET_ITEM(x, 0) : PyTuple_GET_ITEM(x, 0);
            }

            // records, or what may encode as one
            return !plain_scalar(x) && !PyList_Check(x) && !PyTuple_Check(x) ? Given : Items;
        }

        if (!PyDict_Check(first)) {
            return plain_scalar(first) ? Items : Given;   // an array (an annotation once encoded) or other: the Value path
        }

        // a list in the first record (most lists of nested records end here)
        PyObject* k, *v;
        Py_ssize_t pos = 0;

        while (PyDict_Next(first, &pos, &k, &v)) {
            if (PyList_CheckExact(v) && !(enum_candidate(v) && enumerated(v))) {
                return Items;
            }
        }

        // then the first records, then all of them
        std::vector<PyObject*> recs;

        if (n > 8) {
            for (Py_ssize_t r = 0; r < 4; ++r) {
                recs.push_back(PyList_GET_ITEM(l, r));
            }

            Records few;
            const Form q = records(recs, 0, true, few);

            if (q != Table) {
                return q;
            }
        }

        recs.resize(static_cast<std::size_t>(n));

        for (Py_ssize_t r = 0; r < n; ++r) {
            recs[static_cast<std::size_t>(r)] = PyList_GET_ITEM(l, r);
        }

        const Form q = records(recs, 0, false, t);
        return q == Table && o_.binary.soa == WriteOptions::SoARow ? Given : q;   // (row by row: the Value path)
    }

    /** @brief What dicts are together, as the writer's soa() decides it: Items when they certainly are
     *  no structure of arrays; Given when only the Value path knows (arrays, subclasses ...). part:
     *  more records follow these (nothing but the Form is found) */
    Form records(const std::vector<PyObject*>& recs, int depth, bool part, Records& t) const {
        if (depth > 16) {
            return Given;
        }

        PyObject* k, *v;
        t.n = recs.size();

        if (PyDict_CheckExact(recs[0])) {
            t.fields.reserve(static_cast<std::size_t>(PyDict_Size(recs[0])));
        }

        for (std::size_t r = 0; r < recs.size(); ++r) {
            if (!PyDict_CheckExact(recs[r])) {
                return Given;
            }

            if (r == 1) {
                t.cells.reserve(recs.size() * t.fields.size());
            }

            Py_ssize_t pos = 0;
            std::size_t i = 0;

            while (PyDict_Next(recs[r], &pos, &k, &v)) {
                if (!PyUnicode_CheckExact(k)) {
                    return Given;           // a name made from it
                }

                if (r == 0) {
                    t.fields.emplace_back();
                    t.fields.back().name = k;
                } else if (i >= t.fields.size() || (k != t.fields[i].name && PyUnicode_Compare(k, t.fields[i].name) != 0)) {
                    return Items;
                }

                t.cells.push_back(v);
                ++i;
            }

            if (i != t.fields.size() || i == 0) {
                return Items;
            }
        }

        Form all = Table;

        for (std::size_t f = 0; f < t.fields.size(); ++f) {
            const Form q = column(&t.cells[f], t.n, t.fields.size(), depth, part, t.fields[f]);

            if (q == Items) {
                return Items;
            }

            all = q == Given ? Given : all;
        }

        return all;
    }

    /** @brief records() for one member's values */
    Form column(PyObject* const* col, std::size_t n, std::size_t step, int depth, bool part, Field& f) const {
        PyObject* first = nullptr;          // the first that is not None
        bool none = false;

        for (std::size_t r = 0; r < n; ++r) {
            PyObject* x = col[r * step];

            if (x == Py_None) {
                none = true;
            } else if (first && Py_TYPE(x) == Py_TYPE(first)) {
                continue;
            } else if (PyList_CheckExact(x)) {
                // a list stays one, and no field holds it; an enumeration is an object once encoded
                return enum_candidate(x) && enumerated(x) ? Given : Items;
            } else if (!plain_scalar(x) && !PyDict_CheckExact(x)) {
                return Given;
            } else if (first) {
                return Items;               // of two kinds (an int beside a float, too)
            } else {
                first = x;
            }
        }

        if (!first) {
            return part ? Table : Items;    // only None: no field, but the records to come may have values
        }

        if (none && (PyUnicode_CheckExact(first) || PyDict_CheckExact(first))) {
            return Items;                   // these have no null
        }

        if (PyDict_CheckExact(first)) {
            std::vector<PyObject*> recs(n);

            for (std::size_t r = 0; r < n; ++r) {
                recs[r] = col[r * step];
            }

            f.kind = Field::Sub;
            f.sub.reset(new Records());
            return records(recs, depth + 1, part, *f.sub);
        }

        if (part) {
            return Table;
        }

        if (PyUnicode_CheckExact(first)) {
            return text_column(col, n, step, f);
        }

        if (PyLong_CheckExact(first)) {
            return int_column(col, n, step, f);
        }

        f.kind = PyFloat_CheckExact(first) ? Field::Float : Field::Bool;
        return Table;
    }

    /** @brief The smallest type that holds all the integers (the writer's int_column) */
    static Form int_column(PyObject* const* col, std::size_t n, std::size_t step, Field& f) {
        long long lo = 0, hi = 0;

        for (std::size_t r = 0; r < n; ++r) {
            if (col[r * step] == Py_None) {
                continue;
            }

            int overflow = 0;
            const long long i = PyLong_AsLongLongAndOverflow(col[r * step], &overflow);

            if (overflow || (i == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                return Given;               // beyond int64
            }

            lo = std::min(lo, i);
            hi = std::max(hi, i);
        }

        f.kind = Field::Int;

        if (lo < 0) {
            f.width = lo >= -128 && hi <= 127 ? 1 : lo >= -32768 && hi <= 32767 ? 2 : lo >= -2147483647LL - 1 && hi <= 2147483647LL ? 4 : 8;
            f.marker = f.width == 1 ? 'i' : f.width == 2 ? 'I' : f.width == 4 ? 'l' : 'L';
        } else {
            f.width = hi < 256 ? 1 : hi < 65536 ? 2 : hi <= 4294967295LL ? 4 : 8;
            f.marker = hi < 256 ? 'U' : hi < 32768 ? 'I' : hi < 65536 ? 'u' : hi <= 2147483647LL ? 'l' : hi <= 4294967295LL ? 'm' : 'L';
        }

        return Table;
    }

    static void index_type(std::uint64_t most, Field& f) {
        f.width = most <= 255 ? 1 : most <= 65535 ? 2 : most <= 4294967295ULL ? 4 : 8;
        f.marker = f.width == 1 ? 'U' : f.width == 2 ? 'u' : f.width == 4 ? 'm' : 'M';
    }

    /** @brief Text of a fixed length, a dictionary's, or with offsets: chosen as the writer's soa_fields
     *  chooses */
    Form text_column(PyObject* const* col, std::size_t n, std::size_t step, Field& f) const {
        const double ratio_max = o_.binary.soa_threshold * static_cast<double>(n);
        const std::size_t dict_max = ratio_max >= 65535.0 ? 65535 : ratio_max > 0 ? static_cast<std::size_t>(ratio_max) : 0;
        std::uint64_t maxlen = 0, total = 0;
        bool few = true;                    // no more distinct strings than a dictionary may have
        py::object index;                   // of a longer dictionary: string -> code

        for (std::size_t r = 0; r < n; ++r) {
            PyObject* x = col[r * step];
            Py_ssize_t len = 0;
            const char* c = text_of(x, &len);

            if (!c) {
                PyErr_Clear();
                return Given;               // lone surrogates
            }

            maxlen = std::max(maxlen, static_cast<std::uint64_t>(len));
            total += static_cast<std::uint64_t>(len);

            if (!few) {
                continue;
            }

            std::size_t code = f.dict.size();

            if (index) {
                PyObject* i = PyDict_GetItemWithError(index.ptr(), x);

                if (i) {
                    code = PyLong_AsSize_t(i);
                }
            } else {
                for (std::size_t d = 0; d < f.dict.size() && code == f.dict.size(); ++d) {
                    if (f.dict[d] == x || PyUnicode_Compare(f.dict[d], x) == 0) {
                        code = d;
                    }
                }
            }

            if (code == f.dict.size()) {    // a new one
                f.dict.push_back(x);
                few = f.dict.size() <= dict_max;

                if (few && f.dict.size() == 12) {
                    index = steal(PyDict_New());

                    for (std::size_t d = 0; d < f.dict.size(); ++d) {
                        add_code(index.ptr(), f.dict[d], d);
                    }
                } else if (few && index) {
                    add_code(index.ptr(), x, code);
                }
            }

            f.codes.push_back(static_cast<std::uint32_t>(code));
        }

        const bool force_offset = o_.binary.soa_threshold == 0;

        if (!force_offset && few && static_cast<double>(f.dict.size()) / static_cast<double>(n) <= o_.binary.soa_threshold) {
            f.kind = Field::DictText;
            index_type(f.dict.size(), f);
        } else if (!force_offset && maxlen <= 255) {
            f.kind = Field::FixedText;
            f.fixed = static_cast<std::size_t>(std::max<std::uint64_t>(maxlen, 1));
        } else {
            f.kind = Field::OffsetText;
            index_type(std::max<std::uint64_t>(total, n), f);
        }

        return Table;
    }

    static void add_code(PyObject* index, PyObject* text, std::size_t code) {
        if (PyDict_SetItem(index, text, steal(PyLong_FromSize_t(code)).ptr()) != 0) {
            throw py::error_already_set();
        }
    }

    /** @brief nb little-endian bytes of v */
    void raw(std::uint64_t v, int nb) {
        if (sizeof(buf_) - used_ < 8) {
            flush();
        }

        char* b = buf_ + used_;

        for (int k = 0; k < nb; ++k) {
            b[k] = static_cast<char>((v >> (8 * k)) & 0xFF);
        }

        used_ += static_cast<std::size_t>(nb);
    }

    /** @brief A structure of arrays, a column after the other, as the writer's soa() makes it */
    void write_table(const Records& t) {
        put("{$", 2);
        schema(t);
        put('#');
        count(t.n);
        write_columns(t);
        write_texts(t);
    }

    void schema(const Records& t) {
        put('{');

        for (const Field& f : t.fields) {
            key(f.name);

            switch (f.kind) {
                case Field::Bool:
                    put('T');
                    break;

                case Field::Int:
                    put(f.marker);
                    break;

                case Field::Float:
                    put('D');
                    break;

                case Field::FixedText:
                    put('S');
                    count(f.fixed);
                    break;

                case Field::DictText:
                    put("[$S#", 4);
                    count(f.dict.size());

                    for (PyObject* d : f.dict) {
                        key(d);
                    }

                    break;

                case Field::OffsetText:
                    put("[$", 2);
                    put(f.marker);
                    put(']');
                    break;

                case Field::Sub:
                    schema(*f.sub);
                    break;
            }
        }

        put('}');
    }

    void write_columns(const Records& t) {
        const std::size_t step = t.fields.size();

        for (std::size_t k = 0; k < step; ++k) {
            const Field& f = t.fields[k];
            PyObject* const* col = &t.cells[k];

            switch (f.kind) {
                case Field::Bool:
                    for (std::size_t r = 0; r < t.n; ++r) {
                        put(col[r * step] == Py_True ? 'T' : 'F');
                    }

                    break;

                case Field::Int:
                    for (std::size_t r = 0; r < t.n; ++r) {
                        PyObject* x = col[r * step];
                        raw(x == Py_None ? 0 : static_cast<std::uint64_t>(PyLong_AsLongLong(x)), f.width);
                    }

                    break;

                case Field::Float:
                    for (std::size_t r = 0; r < t.n; ++r) {
                        PyObject* x = col[r * step];
                        const double d = x == Py_None ? 0.0 : PyFloat_AS_DOUBLE(x);
                        std::uint64_t u;
                        std::memcpy(&u, &d, 8);
                        raw(u, 8);
                    }

                    break;

                case Field::FixedText:
                    for (std::size_t r = 0; r < t.n; ++r) {   // (at most 255 bytes each)
                        Py_ssize_t len = 0;
                        const char* c = text_of(col[r * step], &len);

                        if (sizeof(buf_) - used_ < f.fixed) {
                            flush();
                        }

                        std::memcpy(buf_ + used_, c, static_cast<std::size_t>(len));
                        std::memset(buf_ + used_ + len, 0, f.fixed - static_cast<std::size_t>(len));
                        used_ += f.fixed;
                    }

                    break;

                case Field::DictText:
                    for (std::size_t r = 0; r < t.n; ++r) {
                        raw(f.codes[r], f.width);
                    }

                    break;

                case Field::OffsetText:
                    for (std::size_t r = 0; r < t.n; ++r) {
                        raw(r, f.width);
                    }

                    break;

                case Field::Sub:
                    write_columns(*f.sub);
                    break;
            }
        }
    }

    /** @brief The offsets and characters of the OffsetText columns, after all columns */
    void write_texts(const Records& t) {
        const std::size_t step = t.fields.size();

        for (std::size_t k = 0; k < step; ++k) {
            const Field& f = t.fields[k];

            if (f.kind == Field::Sub) {
                write_texts(*f.sub);
            } else if (f.kind == Field::OffsetText) {
                std::uint64_t at = 0;
                Py_ssize_t len = 0;
                raw(0, f.width);

                for (std::size_t r = 0; r < t.n; ++r) {
                    text_of(t.cells[r * step + k], &len);
                    raw(at += static_cast<std::uint64_t>(len), f.width);
                }

                for (std::size_t r = 0; r < t.n; ++r) {
                    const char* c = text_of(t.cells[r * step + k], &len);
                    put(c, static_cast<std::size_t>(len));
                }
            }
        }
    }

    /** @brief A list in the form it takes */
    void list(PyObject* p, int depth, bool enums_checked, const std::string& member) {
        Records t;

        switch (form(p, enums_checked, t)) {
            case Items:
                list_items(p, depth);
                break;

            case Table:
                write_table(t);
                break;

            case Given:
                give(p, depth, member);
                break;
        }
    }

    /** @brief A list written as one */
    void list_items(PyObject* p, int depth) {
        const Py_ssize_t n = PyList_GET_SIZE(p);
        put('[');

        for (Py_ssize_t k = 0; k < n; ++k) {
            any(PyList_GET_ITEM(p, k), depth + 1, nullptr);
        }

        put(']');
    }

    void any(PyObject* p, int depth, const std::string* member) {
        if (JDAI_UNLIKELY(py_stack_low(depth))) {
            auto f = [&]() {
                any(p, depth, member);
                return true;
            };
            py_hop(f);
            return;
        }

        if (p == Py_None) {
            put('Z');
        } else if (p == Py_True) {
            put('T');
        } else if (p == Py_False) {
            put('F');
        } else if (PyFloat_CheckExact(p)) {
            const double d = PyFloat_AS_DOUBLE(p);
            std::uint64_t u;
            std::memcpy(&u, &d, 8);
            marked('D', u, 8);
        } else if (PyLong_CheckExact(p)) {
            int overflow = 0;
            const long long i = PyLong_AsLongLongAndOverflow(p, &overflow);

            if (overflow || (i == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                give(p, depth, member ? *member : std::string());   // beyond int64: the Value path's types
                return;
            }

            const std::uint64_t u = static_cast<std::uint64_t>(i);

            // the types FromPython::integer gives, and their markers
            if (i >= 0) {
                if (i < 256) {
                    marked('U', u, 1);
                } else if (i < 32768) {
                    marked('I', u, 2);
                } else if (i < 65536) {
                    marked('u', u, 2);
                } else if (i <= 2147483647LL) {
                    marked('l', u, 4);
                } else if (i <= 4294967295LL) {
                    marked('m', u, 4);
                } else {
                    marked('L', u, 8);
                }
            } else if (i >= -128) {
                marked('i', u, 1);
            } else if (i >= -32768) {
                marked('I', u, 2);
            } else if (i >= -2147483647LL - 1) {
                marked('l', u, 4);
            } else {
                marked('L', u, 8);
            }
        } else if (PyUnicode_CheckExact(p)) {
            Py_ssize_t n = 0;
            const char* c = text_of(p, &n);
            std::string esc;

            if (!c) {
                PyErr_Clear();
                esc = FromPython::utf8(p);   // lone surrogates, escaped as the Value path does
                c = esc.data();
                n = static_cast<Py_ssize_t>(esc.size());
            }

            if (n == 1 && static_cast<unsigned char>(c[0]) < 128) {
                char b[2] = {'C', c[0]};
                put(b, 2);
            } else {
                put('S');
                key(c, static_cast<std::size_t>(n));
            }
        } else if (depth < 900 && PyDict_CheckExact(p) && !chunk_indexed(p)) {
            PyObject* k, *v;
            Py_ssize_t pos = 0;
            put('{');

            while (PyDict_Next(p, &pos, &k, &v)) {
                // a payload (_ArrayZipData_ ...) of a top-level member gets a locator in the Value path
                if (table_ && depth == 1 && member) {
                    const std::string name = FromPython::key(k);
                    key(name.data(), name.size());

                    if (name == "_ArrayZipData_" || name == "_ArrayData_") {
                        const std::size_t a = at();
                        any(v, depth + 1, nullptr);

                        if (at() - a >= 4096) {
                            s_.locate(mmap_member(*member, name), a, at());
                        }

                        continue;
                    }
                } else {
                    key(k);
                }

                any(v, depth + 1, nullptr);
            }

            put('}');
        } else if (depth < 900 && PyList_CheckExact(p) && enum_candidate(p) && enum_or_give(p, depth, member)) {
            // an enumeration, written as jdata_encode makes it (or given to the Value path)
        } else if (depth < 900 && PyList_CheckExact(p)) {
            if (PyList_GET_SIZE(p) < 2 || PyFloat_CheckExact(PyList_GET_ITEM(p, 0)) || PyLong_CheckExact(PyList_GET_ITEM(p, 0))) {
                list_items(p, depth);       // numbers (as form() would find)
            } else {
                list(p, depth, enum_candidate(p), member ? *member : std::string());
            }
        } else {
            give(p, depth, member ? *member : std::string());
        }
    }
};

/** @brief Whether a save goes through PyBjdataWriter: BJData with the options it writes as the Value
 *  path does */
bool g_direct = true;                       ///< jdai._set_direct(False): the Value path (for tests)

bool direct_bjdata(const SaveOptions& o) {
    return g_direct && o.format == Format::BJData && !o.binary.compact && !o.binary.ubjson && !o.binary.typed_objects && o.binary.typed_list_min == 0 &&
           o.binary.align < 2;   // aligned payloads: the Value path places the padding
}

bool wants_table(const SaveOptions& o, const std::string& path) {
    if (o.mmap != SaveOptions::MmapAuto) {
        return o.mmap == SaveOptions::MmapOn;
    }

    const std::size_t dot = path.find_last_of('.');
    std::string e = dot == std::string::npos ? std::string() : path.substr(dot + 1);
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return e == "pmat" || e == "jmat" || e == "bmmap" || e == "jmmap";
}

py::object py_dumps(py::object obj, const std::string& format, bool encode, JDAI_SAVE_ARGS) {
    SaveOptions o = save_options(format, encode, JDAI_SAVE_PASS);

    if (o.format == Format::Auto) {
        o.format = Format::BJData;
    }

    FromPython conv;

    if (direct_bjdata(o)) {
        BjdataStream st(o, o.mmap == SaveOptions::MmapOn);
        PyBjdataWriter(st, conv, o, o.mmap == SaveOptions::MmapOn).root(obj.ptr());
        py::object out;
        {
            py::gil_scoped_release nogil;
            st.bytes([&](std::size_t n) {   // straight into the bytes object
                py::gil_scoped_acquire gil;
                out = steal(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(n)));
                return PyBytes_AS_STRING(out.ptr());
            });
        }
        return out;
    }

    Value v = conv(obj);
    std::string out;
    {
        py::gil_scoped_release nogil;
        out = save_bytes(v, o);
        v = Value();
    }

    if (o.format == Format::JSON || o.format == Format::YAML) {
        return text(out);                   // text formats: str
    }

    return py::bytes(out);
}

void py_save(py::object obj, py::object path, const std::string& format, bool encode, JDAI_SAVE_ARGS) {
    if (py::hasattr(path, "write") && !py::isinstance<py::str>(path)) {
        std::string fmt = format;

        if (fmt.empty() || fmt == "auto") {
            // a text-mode file takes JSON, a binary one BJData
            const bool textmode = py::hasattr(path, "encoding") || py::isinstance(path, py::module_::import("io").attr("TextIOBase"));
            fmt = textmode ? "json" : "bjdata";
        }

        path.attr("write")(py_dumps(obj, fmt, encode, JDAI_SAVE_PASS));
        return;
    }

    const std::string p = path_text(path);
    SaveOptions o = save_options(format, encode, JDAI_SAVE_PASS);

    if (o.format == Format::Auto) {
        o.format = format_of_path(p);

        if (o.format == Format::Auto) {
            o.format = Format::BJData;
        }
    }

    FromPython conv;

    if (direct_bjdata(o)) {                 // straight from the Python objects
        const bool table = wants_table(o, p);
        BjdataStream st(o, table);
        PyBjdataWriter(st, conv, o, table).root(obj.ptr());
        py::gil_scoped_release nogil;
        st.save(p);
        return;
    }

    Value v = conv(obj);
    {
        py::gil_scoped_release nogil;
        jdai::save(p, v, o);
        v = Value();
    }
}

/** @brief Change an array's size in the file; whether that was done in place */
bool py_resize(py::object path, const std::string& key, py::tuple dims, py::object compression, py::object shuffle,
               py::object chunks, double repack_share) {
    const std::string p = path_text(path);
    std::vector<std::uint64_t> shape;

    for (py::handle d : dims) {
        shape.push_back(d.cast<std::uint64_t>());
    }

    SaveOptions o = save_options("auto", true, compression, 0, 0, false, shuffle, chunks, py::none(), 0,
                                 "jdata", py::none(), 0.5, false);
    bool r;
    {
        py::gil_scoped_release nogil;
        r = jdai::resize(p, key, shape, o);
    }
    repack_over(p, repack_share);
    return r;
}

void py_update(py::object path, const std::string& key, py::object obj, const std::string& format, bool encode, JDAI_SAVE_ARGS,
               double repack_share) {
    const std::string p = path_text(path);
    SaveOptions o = save_options(format, encode, JDAI_SAVE_PASS);
    FromPython conv;
    Value v = conv(obj);
    {
        py::gil_scoped_release nogil;
        jdai::update(p, key, v, o);
        v = Value();
    }
    repack_over(p, repack_share);
}

py::tuple py_repack(py::object path, py::object out, std::size_t slack) {
    const std::string p = path_text(path);
    const std::string q = out.is_none() ? std::string() : path_text(out);
    std::pair<std::uint64_t, std::uint64_t> r;
    {
        py::gil_scoped_release nogil;
        r = jdai::repack(p, q, slack);
    }
    return py::make_tuple(r.first, r.second);
}

py::object py_encode(py::object obj, py::object compression, int level, std::uint64_t compress_min, bool annotate, py::object shuffle,
                     py::object chunks, bool base64, bool enums) {
    SaveOptions o = save_options("bjdata", true, compression, level, compress_min, annotate, shuffle, chunks, py::none(), 0,
                                 "jdata", py::none(), 0.5, false);
    o.jdata.base64 = base64;
    o.jdata.enums = enums;
    FromPython conv;
    Value v = conv(obj), e;
    {
        py::gil_scoped_release nogil;
        e = jdata_encode(v, o.jdata);
        v = Value();
    }
    return ToPython()(e);
}

py::object py_decode(py::object obj, const std::string& order) {
    const DecodeOptions d = decode_options(order);
    FromPython conv;
    Value v = conv(obj), r;
    {
        py::gil_scoped_release nogil;
        r = jdata_decode(v, d);
        v = Value();
    }
    return ToPython()(r);
}

} // namespace

PYBIND11_MODULE(jdai, m) {
    m.doc() = "jdai: fast JSON, BJData, UBJSON, MessagePack and YAML I/O with JData annotations (numpy arrays, compression)";
    m.attr("__version__") = version();
    jdai::set_stack_hop_hooks(&kPyHopHooks);    // the GIL across jdai's stack hops

    static py::exception<Error> err(m, "JdaiError", PyExc_ValueError);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const Error& e) {
            PyErr_SetString(err.ptr(), e.what());
        }
    });

    py::class_<PyExtension>(m, "Extension", "A BJData extension value ('E'): an integer type id and its bytes")
    .def(py::init([](std::uint64_t type, py::bytes data) {
        PyExtension e;
        e.type = type;
        e.data = data;
        return e;
    }),
    py::arg("type"), py::arg("data"))
    .def_readwrite("type", &PyExtension::type)
    .def_readwrite("data", &PyExtension::data)
    .def("__eq__", [](const PyExtension & a, const PyExtension & b) {
        return a.type == b.type && std::string(a.data) == std::string(b.data);
    })
    .def("__repr__", [](const PyExtension & e) {
        return "jdai.Extension(type=" + std::to_string(e.type) + ", data=" + py::repr(e.data).cast<std::string>() + ")";
    });

    const char* load_doc =
        "Read a document. format: 'auto' (from the file name or the bytes), 'json', 'bjdata', 'ubjson', 'msgpack',\n"
        "'yaml' (experimental).\n"
        "decode: turn JData annotations into numpy arrays. order: 'keep' (the file's memory order), 'C' or 'F'.\n"
        "soa: structure-of-arrays records as 'records' (a list of dicts) or 'columns' (a dict of arrays).\n"
        "keys: read only these top-level members (a name, or a list of them; a name starting with '$' is a\n"
        "JSON-Mmap path such as '$.a.b[2]'): through the file's JSON-Mmap table when it has one, each value read\n"
        "alone; a single name gives its value, a list a dict; KeyError for absent ones.\n"
        "mmap: use a JSON-Mmap table that leads the file (the result is the document after it).\n"
        "view: uncompressed BJData arrays (little-endian, in the file's order) are numpy views of the memory-mapped\n"
        "file instead of copies: no time or memory for them until they are used. The mapping is private: writes\n"
        "to a view change the process's copy only, never the file (and later in-place updates of the file may\n"
        "or may not show in a view still held).";

    m.def("load", &py_load, load_doc, py::arg("path"), py::arg("format") = "auto", py::arg("decode") = true, py::arg("order") = "keep",
          py::arg("soa") = "records", py::arg("keys") = py::none(), py::arg("mmap") = true, py::arg("view") = false);
    m.def("loads", &py_loads, "Read a document from bytes (or str: JSON or YAML text). Options as for load().", py::arg("data"),
          py::arg("format") = "auto", py::arg("decode") = true, py::arg("order") = "keep", py::arg("soa") = "records",
          py::arg("keys") = py::none(), py::arg("mmap") = true);
    m.def("load_region", &py_load_region,
          "One region of an array member, numpy-style: jdai.load_region(path, 'img', (slice(None), 90, slice(10, 20))).\n"
          "Reads the member through the file's JSON-Mmap table and, for an array stored in N-D tiles (chunks=[...]),\n"
          "decompresses only the tiles the region meets. Of an uncompressed array, only the region is read from\n"
          "the file; other arrays are decoded whole and indexed.",
          py::arg("path"), py::arg("key"), py::arg("region"), py::arg("order") = "keep");
    m.def("update_region", &py_update_region,
          "Write values into a region of an array, numpy-style; key: a member, or the path of one (\"$.a.b\"):\n"
          "jdai.update_region(path, 'img', (slice(None), 90), new_slice). Only the tiles the region meets are\n"
          "decoded, changed, recompressed and written back, each into its slot (its old chunk and the slack after\n"
          "it) or after the document. An uncompressed array is written where it lies. Any other array is written\n"
          "again whole, and False returned. constants: store\n"
          "a tile of one value as that number. Returns True when the update was done in place.",
          py::arg("path"), py::arg("key"), py::arg("region"), py::arg("values"), py::arg("constants") = false, py::arg("repack") = 0.0);
    m.def("resize", &py_resize,
          "Change the shape of an array in the file: jdai.resize(path, 'x', (200, 50)); new elements are zero. An\n"
          "array in N-D tiles that changes along its first dimension (the last one when column-major) is resized\n"
          "in place, and room is left for later calls; fill it with update_region. Any other array is written again\n"
          "whole, with compression, shuffle and chunks if it has none. Returns True when it was done in place.",
          py::arg("path"), py::arg("key"), py::arg("shape"), py::arg("compression") = py::none(), py::arg("shuffle") = true,
          py::arg("chunks") = py::none(), py::arg("repack") = 0.0);
    m.def("repack", &py_repack,
          "Rewrite a file with a JSON-Mmap table compactly (as h5repack): values and chunks moved by updates put back\n"
          "in place, what updates left behind dropped, chunk lists written again with fresh slack (1/slack of each\n"
          "chunk; 0: none) and a new chunk index. Nothing is decoded or recompressed. out: write there instead of\n"
          "replacing path. Returns (bytes before, bytes after).",
          py::arg("path"), py::arg("out") = py::none(), py::arg("slack") = 16);
    m.def("moved_fraction", &moved_fraction,
          "The share of a file's bytes after its document: values and chunks moved by updates, and what they left\n"
          "behind (0: nothing moved). jdai.update(..., repack=0.25) repacks the file when this passes 0.25.",
          py::arg("path"));
    m.def("mmap", &py_mmap,
          "The JSON-Mmap table of a file, inline ([table]{document}) or standalone (file.jmmap / file.bmmap):\n"
          "a list of [name, value] records, the locators being [path, [start, length, before, after]]. With\n"
          "scan=True a file without one gets a table made from its content (every member and item); else None.",
          py::arg("path"), py::arg("scan") = false);
    m.def("update", &py_update,
          "Replace one top-level member of a file that has a JSON-Mmap table, in place: where the old value was\n"
          "when the new one fits there, else appended (the old place then holds a _DataReplace_ stub naming it). Options\n"
          "as for save(). repack: repack the file afterwards when more than this share of it is moved data (0: never).",
          py::arg("path"), py::arg("key"), py::arg("obj"), py::arg("format") = "auto", py::arg("encode") = true,
          py::arg("compression") = py::none(), py::arg("level") = 0, py::arg("compress_min") = 300, py::arg("annotate") = false,
          py::arg("shuffle") = 0, py::arg("chunks") = py::none(), py::arg("indent") = py::none(), py::arg("float_digits") = 0,
          py::arg("nonfinite") = "jdata", py::arg("soa") = "col", py::arg("soa_threshold") = 0.5, py::arg("compact") = false,
          py::arg("mmap") = py::none(), py::arg("enum") = true, py::arg("align") = 0, py::arg("repack") = 0.0);

    const char* save_doc =
        "Write a document. format: 'auto' (from the file name; BJData otherwise), 'json', 'bjdata', 'ubjson', 'msgpack',\n"
        "'yaml' (experimental).\n"
        "encode: store numpy arrays as JData annotations where the format needs them (always for JSON).\n"
        "compression: None, 'zlib', 'gzip', 'zstd', 'lz4', 'lz4hc', 'lzma', 'lzip', 'xz', 'labelac', 'slabelac' (label\n"
        "arrays; experimental), 'base64', 'identity', or a list of them (applied from the last to the first); level (0: the\n"
        "codec's default); compress_min: compress arrays of more elements than this. annotate: annotate every array.\n"
        "shuffle: byte-shuffle before compressing (True or -1: by the element size; N: N bytes; False or 0: none).\n"
        "chunks: compress in chunks of this shape; 'auto': N-D tiles of about 256 KiB-1 MiB for arrays of 2 MiB or more\n"
        "(jdai's auto_chunks), one payload for the rest; None: shuffled arrays of 1 MiB or more in blocks of about\n"
        "256 KiB (binary formats; faster), others in one payload; False: always one payload (the smallest files); or a\n"
        "dict {'shape': 'auto' or [...], 'index', 'slack', 'constants'}.\n"
        "JSON: indent (int or str), float_digits (0: shortest round trip),\n"
        "nonfinite ('jdata': \"_NaN_\"/\"_Inf_\", 'null', 'literal'). BJData: soa ('col', 'row' or None) for lists of\n"
        "same-shaped dicts, soa_threshold, compact (smallest integer types). mmap: a JSON-Mmap table before the\n"
        "document (None: for .pmat, .jmat, .bmmap and .jmmap files; JSON and BJData), for jdai.update and keys=.\n"
        "enum: lists of 16 or more strings with at most half as many distinct ones are stored as JData\n"
        "enumerations (_EnumKey_ / _EnumValue_: each distinct string once, and integer codes); read back as lists.\n"
        "align: BJData: uncompressed arrays start at multiples of this many bytes in the file (no-op padding), so\n"
        "that load(..., view=True) gives aligned zero-copy views (64 is a cache line; 0: none).";

    m.def("save", &py_save, save_doc, py::arg("obj"), py::arg("path"), py::arg("format") = "auto", py::arg("encode") = true,
          py::arg("compression") = py::none(), py::arg("level") = 0, py::arg("compress_min") = 300, py::arg("annotate") = false,
          py::arg("shuffle") = 0, py::arg("chunks") = py::none(), py::arg("indent") = py::none(), py::arg("float_digits") = 0,
          py::arg("nonfinite") = "jdata", py::arg("soa") = "col", py::arg("soa_threshold") = 0.5, py::arg("compact") = false,
          py::arg("mmap") = py::none(), py::arg("enum") = true, py::arg("align") = 0);
    m.def("dumps", &py_dumps, "Write a document to bytes (BJData by default; format='json' or 'yaml' gives str). Options as for save().",
          py::arg("obj"), py::arg("format") = "bjdata", py::arg("encode") = true, py::arg("compression") = py::none(),
          py::arg("level") = 0, py::arg("compress_min") = 300, py::arg("annotate") = false, py::arg("shuffle") = 0,
          py::arg("chunks") = py::none(), py::arg("indent") = py::none(), py::arg("float_digits") = 0,
          py::arg("nonfinite") = "jdata", py::arg("soa") = "col", py::arg("soa_threshold") = 0.5, py::arg("compact") = false,
          py::arg("mmap") = py::none(), py::arg("enum") = true, py::arg("align") = 0);

    m.def("encode", &py_encode,
          "JData-annotate the numpy arrays in a value (as save() would): N-D, complex and compressed arrays become\n"
          "dicts with _ArrayType_, _ArraySize_, _ArrayData_ / _ArrayZipData_ ... (base64: payloads as text, for JSON)",
          py::arg("obj"), py::arg("compression") = py::none(), py::arg("level") = 0, py::arg("compress_min") = 300,
          py::arg("annotate") = false, py::arg("shuffle") = 0, py::arg("chunks") = py::none(), py::arg("base64") = false,
          py::arg("enum") = true);
    m.def("decode", &py_decode, "Turn the JData annotations in a value back into numpy arrays (order: 'keep', 'C' or 'F')",
          py::arg("obj"), py::arg("order") = "keep");

    m.def("_set_direct", [](bool on) {
        g_direct = on;
    }, "Testing: save BJData straight from Python objects (True, the default) or through a jdai tree");
    m.def("threads", []() {
        return threads();
    }, "The number of threads jdai uses (compression, array decoding)");
    m.def("set_threads", [](int n) {
        set_threads(n);
    }, "Set the number of threads jdai uses (0: the default, at most 8)",
    py::arg("n"));
    m.def("set_buffer_cache", [](std::size_t bytes) {
        set_buffer_cache(bytes);
    }, "The most memory, in bytes, that freed large arrays keep for the next ones (default 256 MiB; 0: none)",
    py::arg("bytes"));
}

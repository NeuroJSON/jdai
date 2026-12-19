// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdai_mex.cpp
 * @brief   the jdai MEX file (built as jdai_mex.mex*): jdai as the compiled backend of jsonlab (MATLAB and GNU Octave)
 *
 * Called through the jdai class (jdai.m: jdai.loadbj(input, opt), ...) as jdai_mex(op, ...):
 *
 *   [data, needdecode] = jdai_mex('loadbj',     input, opt)   % BJData file name or bytes
 *   [data, needdecode] = jdai_mex('loadubjson', input, opt)
 *   [data, needdecode] = jdai_mex('loadjson',   input, opt)
 *   bytes              = jdai_mex('savebj',     rootname, obj, opt)
 *   text               = jdai_mex('savejson',   rootname, obj, opt)
 *   [data, needdecode] = jdai_mex('loadyaml',   input, opt)   % YAML file name or text (experimental)
 *   text               = jdai_mex('saveyaml',   rootname, obj, opt)
 *   [data, needdecode] = jdai_mex('loadmsgpack', input, opt)  % MessagePack file name or bytes
 *   bytes              = jdai_mex('savemsgpack', rootname, obj, opt)
 *   ver                = jdai_mex('version')
 *   n                  = jdai_mex('threads' [, n])
 *
 * The values follow jsonlab's loadbj.m exactly: typed scalars keep their class, strings are
 * their bytes as chars, lists of same-sized numbers are joined as loadbj joins them (row-major),
 * other lists are 1 x N cells (an empty list a 0 x 1 cell), objects are structs (names through
 * encodevarname; {} is []), structure-of-arrays records are N x 1 struct arrays. JData arrays are
 * decoded natively (in parallel); the other JData annotations (maps, tables, graphs, ...) are left
 * as structs and `needdecode` tells the caller to run jdatadecode on the result.
 *
 * Anything this backend does not do the way loadbj.m does (UseMap, NameIsString, ObjectID,
 * mmap output, names longer than 63 characters, datetime extensions, ...) raises the error
 * "jdai:unsupported", and the caller falls back to loadbj.m.
 *
 * YAML (experimental) follows loadyaml.m: lists are cells simplified as yaml_simplify_cell does
 * (numbers: a row vector; numeric vectors of one length: the rows of a matrix; structs with the
 * same fields: a struct array), numbers are doubles, {} is a struct with no fields, several
 * documents a cell of them; saveyaml writes the values savejson writes, as YAML.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "mex.h"

#include "jdai/jdai.hpp"
#include "../../src/ndops.hpp"

using namespace jdai;

namespace {

struct Unsupported {
    std::string what;
};

[[noreturn]] void unsupported(const std::string& what) {
    throw Unsupported{what};
}

/** @brief A usage or input error, raised with its id by mexFunction (mexErrMsgIdAndTxt inside its
 *  try would be caught there as a std::exception, in Octave, and lose the id) */
struct Usage {
    const char* id;
    std::string what;
};

[[noreturn]] void usage(const char* id, const std::string& what) {
    throw Usage{id, what};
}

// ----------------------------------------------------------------------
// Options from a MATLAB struct (jsonlab's lower-cased option names, case-insensitive)
// ----------------------------------------------------------------------

struct Opts {
    const mxArray* s = nullptr;

    const mxArray* get(const char* name) const {
        if (!s || !mxIsStruct(s) || mxGetNumberOfElements(s) != 1) {
            return nullptr;
        }

        const int n = mxGetNumberOfFields(s);

        for (int k = 0; k < n; ++k) {
            const char* f = mxGetFieldNameByNumber(s, k);

            if (f && strcasecmp(f, name) == 0) {
                return mxGetFieldByNumber(s, 0, k);
            }
        }

        return nullptr;
    }

    double num(const char* name, double def) const {
        const mxArray* v = get(name);

        if (!v || mxIsEmpty(v) || !(mxIsNumeric(v) || mxIsLogical(v))) {
            return def;
        }

        return mxGetScalar(v);
    }

    std::string str(const char* name, const std::string& def) const {
        const mxArray* v = get(name);

        if (!v || !mxIsChar(v)) {
            return def;
        }

        char* c = mxArrayToString(v);
        std::string r(c ? c : "");
        mxFree(c);
        return r;
    }
};

// ----------------------------------------------------------------------
// Values to mxArrays, as loadbj.m builds them
// ----------------------------------------------------------------------

mxClassID class_of(DType t) {
    switch (t) {
        case DType::Int8:
            return mxINT8_CLASS;

        case DType::UInt8:
            return mxUINT8_CLASS;

        case DType::Int16:
            return mxINT16_CLASS;

        case DType::UInt16:
            return mxUINT16_CLASS;

        case DType::Int32:
            return mxINT32_CLASS;

        case DType::UInt32:
            return mxUINT32_CLASS;

        case DType::Int64:
            return mxINT64_CLASS;

        case DType::UInt64:
            return mxUINT64_CLASS;

        case DType::Single:
        case DType::Half:                   // loadbj without a half class: the values as single
            return mxSINGLE_CLASS;

        case DType::Double:
            return mxDOUBLE_CLASS;

        case DType::Bool:
            return mxLOGICAL_CLASS;

        default:
            return mxUINT8_CLASS;
    }
}

/** @brief A char row whose codes are the bytes (loadbj reads its input as 'uint8=>char') */
mxArray* byte_chars(const char* p, std::size_t n, bool empty_0x0) {
    const mwSize dims[2] = {static_cast<mwSize>(empty_0x0&& n == 0 ? 0 : 1), static_cast<mwSize>(n)};
    mxArray* a = mxCreateCharArray(2, dims);
    mxChar* c = mxGetChars(a);

    for (std::size_t k = 0; k < n; ++k) {
        c[k] = static_cast<mxChar>(static_cast<unsigned char>(p[k]));
    }

    return a;
}

/** @brief An mxArray of an NDArray's class and MATLAB dims, its data column-major */
mxArray* array_of(const NDArray& a0) {
    const NDArray a = a0.order == Order::ColMajor || a0.order_free() ? a0 : a0.to_order(Order::ColMajor);
    std::vector<mwSize> dims;

    if (a.dims.size() == 1) {
        dims.push_back(1);                  // a 1-D typed array reads as a row (loadbj's typecast)
        dims.push_back(static_cast<mwSize>(a.dims[0]));
    } else {
        for (std::size_t k = 0; k < a.dims.size(); ++k) {
            dims.push_back(static_cast<mwSize>(a.dims[k]));
        }
    }

    const std::size_t n = static_cast<std::size_t>(a.numel());

    if (a.dtype == DType::Char) {             // (a byte, B, is a uint8 as the spec has it)
        mxArray* r = mxCreateCharArray(static_cast<mwSize>(dims.size()), dims.data());
        mxChar* c = mxGetChars(r);

        for (std::size_t k = 0; k < n; ++k) {
            c[k] = static_cast<mxChar>(a.bytes()[k]);
        }

        return r;
    }

    mxArray* r = mxCreateNumericArray(static_cast<mwSize>(dims.size()), dims.data(), class_of(a.dtype), a.complex ? mxCOMPLEX : mxREAL);
    const std::size_t es = dtype_size(a.dtype);

    if (a.dtype == DType::Bool) {
        mxLogical* l = mxGetLogicals(r);

        for (std::size_t k = 0; k < n; ++k) {
            l[k] = a.bytes()[k] != 0;
        }

        return r;
    }

    if (a.dtype == DType::Half) {
        // widened to single, the real and imaginary planes split as they go (split_complex
        // copied the 2-byte halves into the 4-byte planes: junk)
        float* f = static_cast<float*>(mxGetData(r));
        float* fi = a.complex ? static_cast<float*>(mxGetImagData(r)) : nullptr;
        const std::size_t step = a.complex ? 4 : 2;

        for (std::size_t k = 0; k < n; ++k) {
            std::uint16_t h;
            std::memcpy(&h, a.bytes() + step * k, 2);
            f[k] = half_to_float(h);

            if (fi) {
                std::memcpy(&h, a.bytes() + step * k + 2, 2);
                fi[k] = half_to_float(h);
            }
        }

        return r;
    }

    if (!a.complex) {
        if (n) {
            std::memcpy(mxGetData(r), a.bytes(), n * es);
        }

        return r;
    }

    // separate real and imaginary planes (the API both MATLAB and Octave offer)
    nd::split_complex(a.bytes(), static_cast<std::uint8_t*>(mxGetData(r)), static_cast<std::uint8_t*>(mxGetImagData(r)), n, es);
    return r;
}

mxArray* scalar_of(const Value& v) {
    const DType t = v.dtype();

    if (t == DType::Double) {
        return mxCreateDoubleScalar(v.as_double());
    }

    mxArray* r = mxCreateNumericMatrix(1, 1, class_of(t), mxREAL);
    void* d = mxGetData(r);

    switch (t) {
        case DType::Single: {
            const float f = static_cast<float>(v.as_double());
            std::memcpy(d, &f, 4);
            break;
        }

        case DType::Half: {                 // (a single, as loadbj gives it)
            const float f = static_cast<float>(v.as_double());
            std::memcpy(d, &f, 4);
            break;
        }

        default: {
            const std::uint64_t u = v.as_uint64();
            std::memcpy(d, &u, dtype_size(t));   // little-endian hosts
        }
    }

    return r;
}

/** @brief MATLAB's size of an mxArray, without trailing singleton dims beyond 2 */
std::vector<std::size_t> size_of(const mxArray* a) {
    const mwSize nd = mxGetNumberOfDimensions(a);
    const mwSize* d = mxGetDimensions(a);
    std::vector<std::size_t> r(d, d + nd);

    while (r.size() > 2 && r.back() == 1) {
        r.pop_back();
    }

    return r;
}

std::size_t elem_bytes(const mxArray* a) {
    return mxGetElementSize(a);
}

/** @brief Whether this runs in GNU Octave (whose cat keeps empty arrays) */
bool octave() {
    static int is = -1;

    if (is < 0) {
        mxArray* in[2] = {mxCreateString("OCTAVE_VERSION"), mxCreateString("builtin")};
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 2, in, "exist");
        is = mxGetScalar(out) != 0 ? 1 : 0;
        mxDestroyArray(in[0]);
        mxDestroyArray(in[1]);
        mxDestroyArray(out);
    }

    return is == 1;
}

mxArray* to_double(const mxArray* a) {
    mxArray* in = const_cast<mxArray*>(a);
    mxArray* out = nullptr;
    mexCallMATLAB(1, &out, 1, &in, "double");
    return out;
}

class Converter {
  public:
    explicit Converter(const Opts& o, bool json = false) : opt_(o), json_(json) {
        simplifycell_ = o.num("SimplifyCell", 1) != 0;
        simplifycellarray_ = o.num("SimplifyCellArray", json ? (simplifycell_ ? 1 : 0) : 0) != 0;
        fastarray_ = static_cast<int>(o.num("FastArrayParser", 1));
        // MATLAB: text decoded from UTF-8 (loadjson: fileread does it; loadbj.m: each string that is
        // valid UTF-8, else its bytes as they are); Octave keeps the bytes
        utf8_ = !octave();
    }

    /** @brief Annotated nodes decoded ahead (in parallel): the node, its value */
    std::map<const Value*, Value> decoded;
    bool needdecode = false;

    /** @brief Convert as loadyaml.m builds its values (lists, numbers, {}) */
    void yaml_mode() {
        yaml_ = true;
    }

    /** @brief Convert as loadmsgpack.m builds its values: loadbj's, with bin a uint8 row, an
     *  extension struct('type', int8, 'data', uint8 row), {} struct() */
    void msgpack_mode() {
        msgpack_ = true;
    }

    mxArray* convert(const Value& v, bool& numeric_origin) {
        numeric_origin = false;

        switch (v.kind()) {
            case Value::Null:
                numeric_origin = true;      // [] is numeric (and joins lists of nulls)
                return mxCreateDoubleMatrix(0, 0, mxREAL);

            case Value::Bool:
                return mxCreateLogicalScalar(v.as_bool());

            case Value::Number:
                numeric_origin = true;
                return scalar_of(v);

            case Value::String:
            case Value::BigNum:
                if (yaml_) {
                    return text(v.str());
                }

                if (json_) {
                    return json_string(v.str(), numeric_origin);
                }

                return v.is_string() ? text(v.str()) : byte_chars(v.str().data(), v.str().size(), false);

            case Value::ND:
                if (msgpack_ && v.nd().dtype == DType::Byte) {
                    numeric_origin = true;  // a bin: a uint8 row
                    const std::size_t n = static_cast<std::size_t>(v.nd().numel());
                    mxArray* r = mxCreateNumericMatrix(1, static_cast<mwSize>(n), mxUINT8_CLASS, mxREAL);

                    if (n) {
                        std::memcpy(mxGetData(r), v.nd().bytes(), n);
                    }

                    return r;
                }

                numeric_origin = v.nd().dtype != DType::Bool && v.nd().dtype != DType::Char;
                return array_of(v.nd());

            case Value::Ext:
                if (msgpack_) {
                    // struct('type', int8, 'data', uint8 row)
                    const Extension& e = v.ext();
                    const char* names[] = {"type", "data"};
                    mxArray* s = mxCreateStructMatrix(1, 1, 2, names);
                    mxArray* t = mxCreateNumericMatrix(1, 1, mxINT8_CLASS, mxREAL);
                    *static_cast<std::int8_t*>(mxGetData(t)) = static_cast<std::int8_t>(static_cast<std::int64_t>(e.type));
                    mxArray* d = mxCreateNumericMatrix(1, static_cast<mwSize>(e.bytes.size()), mxUINT8_CLASS, mxREAL);

                    if (!e.bytes.empty()) {
                        std::memcpy(mxGetData(d), e.bytes.data(), e.bytes.size());
                    }

                    mxSetFieldByNumber(s, 0, 0, t);
                    mxSetFieldByNumber(s, 0, 1, d);
                    return s;
                }

                return extension(v.ext(), numeric_origin);

            case Value::Array:
                if (yaml_) {
                    return yaml_list(v.array_items());
                }

                if (json_) {
                    return json_list(v, numeric_origin);
                }

                return list(v.array_items(), numeric_origin);

            case Value::Object:
                return object(v);
        }

        return mxCreateDoubleMatrix(0, 0, mxREAL);
    }

  private:
    const Opts& opt_;
    bool json_ = false, yaml_ = false, msgpack_ = false, utf8_ = false, simplifycellarray_ = false;
    int fastarray_ = 1, depth_ = 0;
    bool simplifycell_ = true;

    // ---- loadyaml's rules ----

    static bool real_double(const mxArray* a) {
        return mxIsDouble(a) && !mxIsComplex(a) && !mxIsSparse(a);
    }

    static std::vector<std::string> sorted_fields(const mxArray* a) {
        std::vector<std::string> f;

        for (int k = 0; k < mxGetNumberOfFields(a); ++k) {
            f.push_back(mxGetFieldNameByNumber(a, k));
        }

        std::sort(f.begin(), f.end());
        return f;
    }

    /** @brief A list as loadyaml.m builds it: a 1 x N cell, simplified as yaml_simplify_cell does
     *  (all numeric scalars: a row; numeric vectors of one length: the rows of a matrix; structs
     *  with the same fields: a struct array); [] is a 0 x 0 cell */
    mxArray* yaml_list(const std::vector<Value>& items) {
        const std::size_t n = items.size();

        if (n == 0) {
            return mxCreateCellMatrix(0, 0);
        }

        std::vector<mxArray*> mx(n);

        for (std::size_t k = 0; k < n; ++k) {
            bool numeric;
            mx[k] = convert(items[k], numeric);
        }

        if (simplifycell_) {
            bool scalars = true, vectors = true, structs = true;
            std::size_t len = 0;

            for (std::size_t k = 0; k < n; ++k) {
                const mxArray* a = mx[k];
                const std::size_t ne = mxGetNumberOfElements(a);
                const bool vec = mxGetNumberOfDimensions(a) == 2 && (mxGetM(a) == 1 || mxGetN(a) == 1) && ne > 0;
                scalars = scalars && mxIsNumeric(a) && ne == 1;
                vectors = vectors && mxIsNumeric(a) && vec && (k == 0 || ne == len);
                structs = structs && mxIsStruct(a);
                len = k == 0 ? ne : len;
            }

            if ((scalars || vectors) && !scalars) {
                // rows of a matrix (zeros(n, len) filled row by row: doubles); other classes: .m
                for (std::size_t k = 0; k < n && vectors; ++k) {
                    vectors = real_double(mx[k]);
                }
            }

            if (scalars) {
                bool dbl = true;

                for (std::size_t k = 0; k < n && dbl; ++k) {
                    dbl = real_double(mx[k]);
                }

                if (dbl) {
                    mxArray* r = mxCreateDoubleMatrix(1, n, mxREAL);
                    double* d = mxGetPr(r);

                    for (std::size_t k = 0; k < n; ++k) {
                        d[k] = mxGetPr(mx[k])[0];
                        mxDestroyArray(mx[k]);
                    }

                    return r;
                }

                return horzcat(mx);         // [c{:}] of other classes: MATLAB's own rules
            }

            if (vectors) {
                mxArray* r = mxCreateDoubleMatrix(n, len, mxREAL);
                double* d = mxGetPr(r);

                for (std::size_t k = 0; k < n; ++k) {
                    const double* x = mxGetPr(mx[k]);

                    for (std::size_t j = 0; j < len; ++j) {
                        d[k + j * n] = x[j];
                    }

                    mxDestroyArray(mx[k]);
                }

                return r;
            }

            if (structs) {
                const std::vector<std::string> f0 = sorted_fields(mx[0]);
                bool same = true;

                for (std::size_t k = 1; k < n && same; ++k) {
                    same = sorted_fields(mx[k]) == f0;
                }

                if (same) {
                    return horzcat(mx);     // [c{:}]: a struct array
                }
            }
        }

        mxArray* c = mxCreateCellMatrix(1, n);

        for (std::size_t k = 0; k < n; ++k) {
            mxSetCell(c, k, mx[k]);
        }

        return c;
    }

    /** @brief [mx{:}] by MATLAB's horzcat; the parts are destroyed */
    static mxArray* horzcat(std::vector<mxArray*>& mx) {
        mxArray* r = nullptr;

        if (mexCallMATLAB(1, &r, static_cast<int>(mx.size()), mx.data(), "horzcat") != 0) {
            unsupported("a list horzcat refuses");
        }

        for (std::size_t k = 0; k < mx.size(); ++k) {
            mxDestroyArray(mx[k]);
        }

        return r;
    }

    // ---- loadjson's rules ----

    static bool special(const std::string& s) {
        return s == "_NaN_" || s == "_Inf_" || s == "-_Inf_" || s == "+_Inf_";
    }

    static double special_value(const std::string& s) {
        return s == "_NaN_" ? mxGetNaN() : s == "-_Inf_" ? -mxGetInf() : mxGetInf();
    }

    /** @brief Text as loadjson/loadbj leave it: code points in MATLAB (UTF-8 decoded), bytes in Octave */
    mxArray* text(const std::string& s) {
        if (!utf8_) {
            return byte_chars(s.data(), s.size(), false);
        }

        std::vector<mxChar> u;
        u.reserve(s.size());

        for (std::size_t k = 0; k < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[k]);
            std::uint32_t cp = c;
            int extra = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;

            bool bad = extra < 0 || k + static_cast<std::size_t>(extra) >= s.size() + (extra ? 0 : 1);

            for (int b = 1; !bad && b <= extra; ++b) {
                bad = (static_cast<unsigned char>(s[k + static_cast<std::size_t>(b)]) & 0xC0) != 0x80;
            }

            if (bad && !json_) {
                return byte_chars(s.data(), s.size(), false);   // as loadbj.m: not UTF-8, the bytes
            }

            if (bad) {
                extra = 0;                  // not UTF-8: the byte as it is
            } else if (extra) {
                cp = c & (0x3F >> extra);

                for (int b = 1; b <= extra; ++b) {
                    cp = (cp << 6) | (static_cast<unsigned char>(s[k + static_cast<std::size_t>(b)]) & 0x3F);
                }
            }

            if (cp >= 0x10000) {
                cp -= 0x10000;
                u.push_back(static_cast<mxChar>(0xD800 + (cp >> 10)));
                u.push_back(static_cast<mxChar>(0xDC00 + (cp & 0x3FF)));
            } else {
                u.push_back(static_cast<mxChar>(cp));
            }

            k += 1 + static_cast<std::size_t>(extra);
        }

        const mwSize dims[2] = {1, static_cast<mwSize>(u.size())};
        mxArray* a = mxCreateCharArray(2, dims);

        if (!u.empty()) {
            std::memcpy(mxGetChars(a), u.data(), u.size() * sizeof(mxChar));
        }

        return a;
    }

    mxArray* json_string(const std::string& s, bool& numeric_origin) {
        if (special(s)) {
            numeric_origin = true;
            return mxCreateDoubleScalar(special_value(s));
        }

        return text(s);
    }

    /** @brief What loadjson's fast paths see in a list's text */
    struct Scan {
        bool quote = false;                 // a quote (a string other than _NaN_/_Inf_, or a name)
        bool colon = false;                 // ':' or '(' (an object, or such a character in a string)
        bool evalbad = false;               // null, or a string eval cannot take
        int depth = 0;                      // list nesting (1: flat)
    };

    static void scan(const Value& v, Scan& s, int level) {
        switch (v.kind()) {
            case Value::Array:
                s.depth = std::max(s.depth, level);

                for (std::size_t k = 0; k < v.size(); ++k) {
                    scan(v.array_items()[k], s, level + 1);
                }

                break;

            case Value::Object:
                s.quote = s.colon = true;
                break;

            case Value::Null:
                s.evalbad = true;
                break;

            case Value::String:
            case Value::BigNum:
                if (!special(v.str())) {
                    s.quote = true;

                    if (v.str().find_first_of(":(") != std::string::npos) {
                        s.colon = true;
                    }

                    // a quote ends the eval'd literal early; with escapes, sprintf in unescapejsonstring
                    // would also read a '%' as a format (mangling the text: such lists go item by item)
                    const std::string& t = v.str();
                    bool escaped = false;

                    for (std::size_t k = 0; k < t.size() && !escaped; ++k) {
                        escaped = t[k] == '\\' || static_cast<unsigned char>(t[k]) < 0x20;
                    }

                    if (t.find_first_of("'\"") != std::string::npos || (escaped && t.find('%') != std::string::npos)) {
                        s.evalbad = true;
                    }
                }

                break;

            default:
                break;
        }
    }

    /** @brief The extents of a rectangular nesting of numbers; false otherwise */
    static bool rectangular(const Value& v, std::size_t level, std::vector<std::size_t>& dims) {
        if (!v.is_array()) {
            if (level != dims.size()) {
                return false;
            }

            return v.is_number() || (v.is_string() && special(v.str()));
        }

        if (level == dims.size()) {
            dims.push_back(v.size());
        } else if (level > dims.size() || dims[level] != v.size()) {
            return false;
        }

        for (std::size_t k = 0; k < v.size(); ++k) {
            if (!rectangular(v.array_items()[k], level + 1, dims)) {
                return false;
            }
        }

        return true;
    }

    static double number_of(const Value& v) {
        return v.is_string() ? special_value(v.str()) : v.as_double();
    }

    static void flatten(const Value& v, std::vector<double>& out) {
        if (v.is_array()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                flatten(v.array_items()[k], out);
            }
        } else {
            out.push_back(number_of(v));
        }
    }

    /** @brief The eval'd cell of a list: lists as 1 x n cells ({} for an empty one), no joining */
    mxArray* eval_cell(const Value& v) {
        if (v.is_array()) {
            if (v.size() == 0) {
                return mxCreateCellMatrix(0, 0);
            }

            mxArray* c = mxCreateCellMatrix(1, static_cast<mwSize>(v.size()));

            for (std::size_t k = 0; k < v.size(); ++k) {
                mxSetCell(c, static_cast<mwIndex>(k), eval_cell(v.array_items()[k]));
            }

            return c;
        }

        if (v.is_bool()) {
            return mxCreateLogicalScalar(v.as_bool());
        }

        if (v.is_string() && !special(v.str())) {
            if (v.str().empty()) {
                return mxCreateCharMatrixFromStrings(0, nullptr);   // '' in the eval'd literal: 0 x 0
            }

            return text(v.str());
        }

        return mxCreateDoubleScalar(number_of(v));
    }

    /**
     * cell2mat as the running engine does it, for a row (1 x n) or column (n x 1) cell: its
     * elements concatenated along it (they must be of one class: numbers, char or logical; in
     * Octave also cells, which are concatenated as cells). An empty cell gives [] in MATLAB and a
     * 0 x 1 double in Octave. Returns nullptr where cell2mat errs.
     */
    mxArray* cell2mat(const mxArray* c) {
        const std::size_t n = mxGetNumberOfElements(c);
        const bool row = mxGetM(c) == 1;

        if (n == 0) {
            // zeros(size(c)) in Octave, [] in MATLAB
            return octave() ? mxCreateDoubleMatrix(mxGetM(c), mxGetN(c), mxREAL) : mxCreateDoubleMatrix(0, 0, mxREAL);
        }

        const mxArray* e0 = mxGetCell(c, 0);

        if (!e0 || mxIsStruct(e0) || mxIsSparse(e0) || mxIsComplex(e0) || mxGetNumberOfDimensions(e0) > 2) {
            return nullptr;
        }

        const bool cells = mxIsCell(e0);

        if (cells && !octave()) {
            return nullptr;
        }

        const mxClassID cls = mxGetClassID(e0);
        std::size_t fixed = row ? mxGetM(e0) : mxGetN(e0), total = 0;
        std::vector<const mxArray*> parts;

        for (std::size_t k = 0; k < n; ++k) {
            const mxArray* e = mxGetCell(c, static_cast<mwIndex>(k));

            if (!e || mxGetClassID(e) != cls || mxIsComplex(e) || mxIsSparse(e) || mxGetNumberOfDimensions(e) > 2) {
                return nullptr;
            }

            if (mxGetNumberOfElements(e) == 0 && (!cells || (mxGetM(e) == 0 && mxGetN(e) == 0))) {
                continue;                    // [] (and in Octave {}) adds nothing to a concatenation
            }

            const std::size_t f = row ? mxGetM(e) : mxGetN(e);

            if (parts.empty()) {
                fixed = f;
            } else if (f != fixed) {
                return nullptr;
            }

            total += row ? mxGetN(e) : mxGetM(e);
            parts.push_back(e);
        }

        if (parts.empty()) {
            if (cells) {
                return mxCreateCellMatrix(0, 0);
            }

            return mxCreateNumericMatrix(0, 0, cls == mxCHAR_CLASS || cls == mxLOGICAL_CLASS ? mxDOUBLE_CLASS : cls, mxREAL);
        }

        const std::size_t M = row ? fixed : total, N = row ? total : fixed;

        if (cells) {
            mxArray* r = mxCreateCellMatrix(static_cast<mwSize>(M), static_cast<mwSize>(N));
            std::size_t at = 0;

            for (const mxArray* e : parts) {
                const std::size_t em = mxGetM(e), en = mxGetN(e);

                for (std::size_t j = 0; j < en; ++j) {
                    for (std::size_t i = 0; i < em; ++i) {
                        const std::size_t ri = row ? i : at + i, rj = row ? at + j : j;
                        mxSetCell(r, static_cast<mwIndex>(ri + rj * M), mxDuplicateArray(mxGetCell(e, static_cast<mwIndex>(i + j * em))));
                    }
                }

                at += row ? en : em;
            }

            return r;
        }

        mxArray* r;

        if (cls == mxCHAR_CLASS) {
            const mwSize dims[2] = {static_cast<mwSize>(M), static_cast<mwSize>(N)};
            r = mxCreateCharArray(2, dims);
        } else if (cls == mxLOGICAL_CLASS) {
            r = mxCreateLogicalMatrix(static_cast<mwSize>(M), static_cast<mwSize>(N));
        } else {
            r = mxCreateNumericMatrix(static_cast<mwSize>(M), static_cast<mwSize>(N), cls, mxREAL);
        }

        const std::size_t es = mxGetElementSize(r);
        std::uint8_t* d = static_cast<std::uint8_t*>(mxGetData(r));
        std::size_t at = 0;

        for (const mxArray* e : parts) {
            const std::size_t em = mxGetM(e), en = mxGetN(e);
            const std::uint8_t* q = static_cast<const std::uint8_t*>(mxGetData(e));

            for (std::size_t j = 0; j < en; ++j) {
                for (std::size_t i = 0; i < em; ++i) {
                    const std::size_t ri = row ? i : at + i, rj = row ? at + j : j;
                    std::memcpy(d + (ri + rj * M) * es, q + (i + j * em) * es, es);
                }
            }

            at += row ? en : em;
        }

        return r;
    }

    /** @brief The bracket depth after each '[', ',' and ']' of a list (nestbracket2dim's count) */
    static void skeleton(const Value& v, std::vector<int>& cnt, int& level) {
        cnt.push_back(++level);
        const std::vector<Value>& items = v.array_items();

        for (std::size_t k = 0; k < items.size(); ++k) {
            if (k) {
                cnt.push_back(level);
            }

            if (items[k].is_array()) {
                skeleton(items[k], cnt, level);
            }
        }

        cnt.push_back(--level);
    }

    /** @brief The element count of nestbracket2dim's dims (from the histogram of the depths) */
    static double histc_numel(const std::vector<int>& cnt, int maxlevel) {
        std::vector<double> h(static_cast<std::size_t>(maxlevel), 0.0);

        for (std::size_t k = 0; k < cnt.size(); ++k) {
            if (cnt[k] >= 1 && cnt[k] <= maxlevel) {
                h[static_cast<std::size_t>(cnt[k] - 1)] += 1;
            }
        }

        for (std::size_t l = 0; l + 1 < h.size(); ++l) {
            h[l] *= 0.5;
        }

        double numel = h[0];

        for (std::size_t l = 1; l < h.size(); ++l) {
            numel *= h[l] / h[l - 1];
        }

        return numel;
    }

    static std::size_t leaf_count(const Value& v) {
        if (!v.is_array()) {
            return 1;
        }

        std::size_t n = 0;

        for (std::size_t k = 0; k < v.size(); ++k) {
            n += leaf_count(v.array_items()[k]);
        }

        return n;
    }

    /**
     * @brief nestbracket2dim's testuniform: whether loadjson takes the list as an N-D array.
     * hasval: the list holds a value (not only brackets); without one, the earlier rules apply
     * (the count of [[]] is that of [[7]])
     */
    static bool testuniform(const int* c, std::size_t len, int maxval, bool hasval) {
        if (hasval && len > 1) {
            // a flat list such as [1,2,3]: uniform, however many commas
            int mx = c[0];

            for (std::size_t i = 1; i + 1 < len; ++i) {
                mx = std::max(mx, c[i]);
            }

            if (mx == c[0]) {
                return true;
            }
        }

        if (len <= 2) {
            return false;
        }

        std::size_t idx = 0;                // find(count(2:end) == count(1), 1), 1-based

        for (std::size_t i = 1; i < len; ++i) {
            if (c[i] == c[0]) {
                idx = i;
                break;
            }
        }

        if (idx == 0) {
            return false;
        }

        if (idx == len - 2 && c[0] < maxval) {
            return testuniform(c + 1, len - 2, maxval, hasval);
        }

        const std::size_t rows = idx + 1;

        if ((len - 1) % rows != 0) {
            return false;
        }

        const std::size_t ncols = (len - 1) / rows;

        if (ncols == 1) {
            // count2d' is a row: diff runs along it
            for (std::size_t r = 0; r + 1 < rows; ++r) {
                if (c[r] != c[r + 1]) {
                    return false;
                }
            }
        } else {
            for (std::size_t col = 0; col + 1 < ncols; ++col) {
                for (std::size_t r = 0; r < rows; ++r) {
                    if (c[r + col * rows] != c[r + (col + 1) * rows]) {
                        return false;
                    }
                }
            }
        }

        // every element has the same bracket pattern; the first must also be uniform, or a
        // repeated ragged block such as [[[1,2,3],[4]],[[1,2,3],[4]]] passes
        if (!hasval || c[1] == c[0] || idx < 3) {
            return true;
        }

        std::vector<int> first(c + 1, c + idx + 1);

        for (std::size_t i = 0; i < first.size(); ++i) {
            --first[i];
        }

        return testuniform(first.data(), first.size(), maxval - 1, hasval);
    }

    /**
     * @brief nestbracket2dim's verdict on a list: uniform (an N-D array), or ragged (the earlier
     * rules took it for one and these do not; loadjson then reads it item by item)
     */
    static void bracket_verdict(const Value& v, int depth, bool& uniform, bool& ragged, double& want) {
        std::vector<int> cnt;
        int lev = 0;
        skeleton(v, cnt, lev);
        const bool hasval = leaf_count(v) > 0;
        uniform = testuniform(cnt.data(), cnt.size(), depth, hasval);
        ragged = !uniform && hasval && testuniform(cnt.data(), cnt.size(), depth, false);
        want = histc_numel(cnt, depth);
    }

    /**
     * loadjson runs unescapejsonstring on each item of the eval'd cell; for a cell item that is
     * cell2mat(cellfun(@(x) cell2mat(x), item(:), 'un', 0)) when that works (kept otherwise)
     */
    mxArray* unescape_item(mxArray* e) {
        if (!mxIsCell(e)) {
            return e;
        }

        const std::size_t m = mxGetNumberOfElements(e);
        mxArray* col = mxCreateCellMatrix(static_cast<mwSize>(m), 1);

        for (std::size_t k = 0; k < m; ++k) {
            const mxArray* x = mxGetCell(e, static_cast<mwIndex>(k));
            // cell2mat returns an empty input as an empty double before it checks for a cell
            mxArray* r = x && (mxIsCell(x) || mxIsEmpty(x)) ? cell2mat(x) : nullptr;

            if (!r) {
                mxDestroyArray(col);
                return e;
            }

            mxSetCell(col, static_cast<mwIndex>(k), r);
        }

        mxArray* out = cell2mat(col);
        mxDestroyArray(col);

        if (!out) {
            return e;
        }

        mxDestroyArray(e);
        return out;
    }

    /**
     * @brief Whether loadjson reads this list as one block (sscanf of numbers, the N-D path, or the
     * eval of a cell literal): its items then get no JSON-Mmap entries. The same decisions as
     * json_list, at the list nesting depth it would see
     */
    bool block_list(const Value& v, int depth) const {
        const std::vector<Value>& items = v.array_items();

        if (items.empty() || !(fastarray_ >= 1 && depth >= fastarray_) || has_big(v)) {
            return items.empty();
        }

        Scan sc;
        scan(v, sc, 1);
        bool noeval = false;

        if (!sc.quote) {
            if (sc.depth == 1) {
                bool numbers = true;

                for (std::size_t k = 0; k < items.size() && numbers; ++k) {
                    numbers = items[k].is_number() || (items[k].is_string() && special(items[k].str()));
                }

                if (numbers) {
                    return true;
                }
            }

            if (sc.depth >= 2 && items[0].is_array()) {
                std::vector<std::size_t> dims;
                bool uniform = false, ragged = false;
                double want = 0;
                bracket_verdict(v, sc.depth, uniform, ragged, want);

                if (ragged) {
                    noeval = true;
                } else if (uniform) {
                    if (!rectangular(v, 0, dims) || static_cast<double>(leaf_count(v)) != want) {
                        noeval = true;
                    } else {
                        return true;
                    }
                }
            }
        }

        return !sc.colon && !sc.evalbad && !noeval;
    }

    /** @brief Entries (members and items) a subtree has in a full JSON-Mmap table */
    static std::size_t mmap_count(const Value& v) {
        std::size_t n = 0;

        if (v.is_object()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                n += 1 + mmap_count(v.members()[k].second);
            }
        } else if (v.is_array()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                n += 1 + mmap_count(v.array_items()[k]);
            }
        }

        return n;
    }

  public:
    /** @brief The entries of a full table (in document order, from in[k]) that loadjson gives */
    void mmap_keep(const Value& v, int depth, const std::vector<MmapEntry>& in, std::size_t& k, std::vector<MmapEntry>& out) const {
        if (v.is_object()) {
            for (std::size_t j = 0; j < v.size(); ++j) {
                out.push_back(in[k++]);
                mmap_keep(v.members()[j].second, depth, in, k, out);
            }
        } else if (v.is_array()) {
            if (block_list(v, depth + 1)) {
                k += mmap_count(v);
                return;
            }

            for (std::size_t j = 0; j < v.size(); ++j) {
                out.push_back(in[k++]);
                mmap_keep(v.array_items()[j], depth + 1, in, k, out);
            }
        }
    }

  private:

    /** @brief Whether a JSON value holds an integer above 2^53 (read as uint64/int64) */
    static bool has_big(const Value& v) {
        if (v.is_number()) {
            return v.dtype() == DType::Int64 || v.dtype() == DType::UInt64;
        }

        if (v.is_array()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                if (has_big(v.array_items()[k])) {
                    return true;
                }
            }
        } else if (v.is_object()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                if (has_big(v.members()[k].second)) {
                    return true;
                }
            }
        }

        return false;
    }

    static mxArray* cast_to(const mxArray* a, const char* cls) {
        mxArray* in[2] = {const_cast<mxArray*>(a), mxCreateString(cls)};
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 2, in, "cast");
        mxDestroyArray(in[1]);
        return out;
    }

    /** @brief A 1 x n row of the scalars (all of one class) */
    static mxArray* scalar_row(const std::vector<mxArray*>& mx) {
        const std::size_t es = mxGetElementSize(mx[0]);
        mxArray* r = mxCreateNumericMatrix(1, static_cast<mwSize>(mx.size()), mxGetClassID(mx[0]), mxREAL);

        for (std::size_t k = 0; k < mx.size(); ++k) {
            std::memcpy(static_cast<std::uint8_t*>(mxGetData(r)) + k * es, mxGetData(mx[k]), es);
        }

        return r;
    }

    /**
     * loadjson's unifyints_: a list holding uint64/int64 items (integers above 2^53) and other
     * integer-valued numbers takes one integer class (int64 when there are negative values and the
     * uint64 ones fit it), all numbers: doubles again when a value has a fraction or no class holds
     * them all. Items are replaced in mx; returns a row when they all are scalars, else nullptr.
     */
    static mxArray* unify_ints(std::vector<mxArray*>& mx) {
        bool anybig = false, allnum = true, hasu = false, hasneg = false, ufits = true, whole = true;

        for (std::size_t k = 0; k < mx.size(); ++k) {
            const mxArray* a = mx[k];
            const bool big = mxIsInt64(a) || mxIsUint64(a);
            anybig = anybig || big;
            const bool num = mxIsNumeric(a) && !mxIsComplex(a) && !mxIsSparse(a) && mxGetNumberOfElements(a) > 0;
            allnum = allnum && num;

            if (!num) {
                continue;
            }

            const std::size_t n = mxGetNumberOfElements(a);

            if (mxIsUint64(a)) {
                hasu = true;
                const std::uint64_t* u = static_cast<const std::uint64_t*>(mxGetData(a));

                for (std::size_t i = 0; i < n; ++i) {
                    ufits = ufits && u[i] <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
                }
            } else if (mxIsInt64(a)) {
                const std::int64_t* q = static_cast<const std::int64_t*>(mxGetData(a));

                for (std::size_t i = 0; i < n; ++i) {
                    hasneg = hasneg || q[i] < 0;
                }
            } else if (mxIsDouble(a)) {
                const double* d = mxGetPr(a);

                for (std::size_t i = 0; i < n; ++i) {
                    hasneg = hasneg || d[i] < 0;
                    whole = whole && std::isfinite(d[i]) && d[i] == std::trunc(d[i]);
                }
            } else {
                whole = false;              // (another class: not one loadjson's numbers take)
            }
        }

        if (!anybig) {
            return nullptr;
        }

        if (hasu && hasneg && ufits) {
            hasu = false;
        }

        const bool scalars = std::all_of(mx.begin(), mx.end(), [](const mxArray * a) {
            return mxGetNumberOfElements(a) == 1;
        });
        const char* cls = hasu ? "uint64" : "int64";

        if (!allnum || (hasu && hasneg) || !whole) {
            if (!allnum) {
                return nullptr;
            }

            cls = "double";
        }

        for (std::size_t k = 0; k < mx.size(); ++k) {
            if (std::strcmp(mxGetClassName(mx[k]), cls) != 0) {
                mxArray* c = cast_to(mx[k], cls);
                mxDestroyArray(mx[k]);
                mx[k] = c;
            }
        }

        return scalars ? scalar_row(mx) : nullptr;
    }

    mxArray* json_list(const Value& v, bool& numeric_origin) {
        numeric_origin = false;
        const std::vector<Value>& items = v.array_items();

        if (items.empty()) {
            return mxCreateCellMatrix(0, 1);
        }

        ++depth_;
        struct Leave {
            int& d;
            ~Leave() {
                --d;
            }
        } leave = {depth_};

        bool noeval = false;
        // (an integer above 2^53 inside: loadjson reads the list item by item, to keep it exact)
        const bool big = has_big(v);

        if (!big && fastarray_ >= 1 && depth_ >= fastarray_) {
            Scan sc;
            scan(v, sc, 1);

            if (!sc.quote) {
                if (sc.depth == 1) {
                    bool numbers = true;

                    for (std::size_t k = 0; k < items.size() && numbers; ++k) {
                        numbers = items[k].is_number() || (items[k].is_string() && special(items[k].str()));
                    }

                    if (numbers) {
                        // sscanf of the flat list: a 1 x n row of doubles
                        mxArray* r = mxCreateDoubleMatrix(1, static_cast<mwSize>(items.size()), mxREAL);

                        for (std::size_t k = 0; k < items.size(); ++k) {
                            mxGetPr(r)[k] = number_of(items[k]);
                        }

                        numeric_origin = true;
                        return r;
                    }
                }

                std::vector<std::size_t> dims;
                bool uniform = false, ragged = false;
                double want = 0;

                if (sc.depth >= 2 && items[0].is_array()) {
                    bracket_verdict(v, sc.depth, uniform, ragged, want);
                }

                // parsendarray's reshape(obj, dims) needs as many numbers as the dims hold
                if (ragged) {
                    noeval = true;              // a ragged block: the item-by-item path
                } else if (uniform && (!rectangular(v, 0, dims) || static_cast<double>(leaf_count(v)) != want)) {
                    noeval = true;              // parsendarray's reshape fails: the item-by-item path
                } else if (uniform) {
                    // an N-D array: element (i, j, ...) is list[i][j]...
                    std::vector<double> flat;
                    flatten(v, flat);
                    // reshape(data, fliplr(dims)), then permute(ndims:-1:1): ndims drops the
                    // trailing singletons of the reversed dims, i.e. the leading ones of dims
                    std::vector<std::size_t> rev(dims.rbegin(), dims.rend());

                    while (rev.size() > 2 && rev.back() == 1) {
                        rev.pop_back();
                    }

                    dims.assign(rev.rbegin(), rev.rend());
                    std::vector<mwSize> md(dims.begin(), dims.end());

                    mxArray* r = mxCreateNumericArray(static_cast<mwSize>(md.size()), md.data(), mxDOUBLE_CLASS, mxREAL);

                    if (!flat.empty()) {
                        nd::rowmajor_to_colmajor(reinterpret_cast<const std::uint8_t*>(flat.data()), static_cast<std::uint8_t*>(mxGetData(r)),
                                                 std::vector<std::uint64_t>(dims.begin(), dims.end()), 8);
                    }

                    numeric_origin = true;
                    return r;
                }
            }

            if (!sc.colon && !sc.evalbad && !noeval) {
                // loadjson evaluates the list as a cell literal, then unescapes each item
                mxArray* c = eval_cell(v);

                for (std::size_t k = 0; k < mxGetNumberOfElements(c); ++k) {
                    mxArray* e = mxGetCell(c, static_cast<mwIndex>(k));
                    mxSetCell(c, static_cast<mwIndex>(k), nullptr);
                    mxSetCell(c, static_cast<mwIndex>(k), unescape_item(e));
                }

                // then SimplifyCell's join, as for any list
                const std::size_t ne = mxGetNumberOfElements(c);

                if (simplifycell_ && ne > 0) {
                    std::vector<mxArray*> mx(ne);

                    for (std::size_t k = 0; k < ne; ++k) {
                        mx[k] = mxGetCell(c, static_cast<mwIndex>(k));
                    }

                    mxArray* joined = json_join(mx);

                    if (joined) {
                        mxDestroyArray(c);
                        numeric_origin = mxIsDouble(joined);
                        return joined;
                    }
                }

                return c;
            }
        }

        // item by item, then joined when all are doubles, or all structs, of one size
        std::vector<mxArray*> mx(items.size());
        bool objects = true, annotations = true;

        for (std::size_t k = 0; k < items.size(); ++k) {
            bool n;
            mx[k] = convert(items[k], n);
            const bool obj = items[k].is_object() && items[k].size() > 0;
            objects = objects && obj;
            annotations = annotations && obj && decoded.count(&items[k]);
        }

        // objects are structs to loadjson's join, also those jdatadecode turns into arrays later
        if (simplifycell_ && objects) {
            mxArray* r = object_join(items, mx, annotations);

            if (r) {
                return r;
            }
        }

        bool anyobj = false;

        for (std::size_t k = 0; k < items.size(); ++k) {
            anyobj = anyobj || items[k].is_object();
        }

        if (simplifycell_ && big) {
            mxArray* row = unify_ints(mx);

            if (row) {
                for (std::size_t k = 0; k < mx.size(); ++k) {
                    mxDestroyArray(mx[k]);
                }

                numeric_origin = true;
                return row;
            }
        }

        mxArray* joined = simplifycell_ && !anyobj ? json_join(mx) : nullptr;

        if (joined) {
            for (std::size_t k = 0; k < mx.size(); ++k) {
                mxDestroyArray(mx[k]);
            }

            numeric_origin = mxIsDouble(joined) || mxIsInt64(joined) || mxIsUint64(joined);
            return joined;
        }

        mxArray* c = mxCreateCellMatrix(1, static_cast<mwSize>(mx.size()));

        for (std::size_t k = 0; k < mx.size(); ++k) {
            mxSetCell(c, static_cast<mwIndex>(k), mx[k]);
        }

        return c;
    }

    /**
     * loadjson's join (no last transpose, unlike loadbj's): all doubles or all structs of one
     * size; several items: cat along the next dimension (the second for columns), then all
     * dimensions reversed; one item: transposed (an N-D one stays in its cell). Struct arrays
     * only with SimplifyCellArray, and only from structs with the same names.
     */
    mxArray* json_join(std::vector<mxArray*>& mx) {
        const std::size_t n = mx.size();
        // (doubles, or the uint64/int64 of integers above 2^53: 8-byte numbers, one class)
        const mxClassID cls = mxGetClassID(mx[0]);
        const bool dbl = (cls == mxDOUBLE_CLASS || cls == mxINT64_CLASS || cls == mxUINT64_CLASS) && !mxIsSparse(mx[0]);
        const bool st = mxIsStruct(mx[0]);
        const std::vector<std::size_t> d0 = size_of(mx[0]);

        if (!dbl && !st) {
            return nullptr;
        }

        for (std::size_t k = 0; k < n; ++k) {
            if ((dbl ? !(mxGetClassID(mx[k]) == cls && !mxIsSparse(mx[k])) : !mxIsStruct(mx[k])) || size_of(mx[k]) != d0) {
                return nullptr;
            }
        }

        if (st) {
            for (std::size_t k = 1; k < n; ++k) {
                if (mxGetNumberOfFields(mx[k]) != mxGetNumberOfFields(mx[0])) {
                    return nullptr;
                }
            }

            mxArray* r = struct_join(mx, d0);

            if (r == mx[0]) {
                return mxDuplicateArray(r);
            }

            return r;
        }

        std::size_t numel = 1;

        for (std::size_t k = 0; k < d0.size(); ++k) {
            numel *= d0[k];
        }

        bool cpx = false;

        for (std::size_t k = 0; k < n; ++k) {
            cpx = cpx || mxIsComplex(mx[k]);
        }

        if (cpx) {
            return nullptr;
        }

        if (numel == 0) {
            if (d0.size() == 2 && d0[0] == 0 && d0[1] == 0) {
                if (n == 1) {
                    return mxCreateDoubleMatrix(0, 0, mxREAL);
                }

                const mwSize dd[3] = {static_cast<mwSize>(n), 0, 0};
                return mxCreateNumericArray(3, dd, mxDOUBLE_CLASS, mxREAL);
            }

            // other empties: the shape the join gives, without data
            if (n == 1) {
                return d0.size() == 2 ? mxCreateDoubleMatrix(static_cast<mwSize>(d0[1]), static_cast<mwSize>(d0[0]), mxREAL) : nullptr;
            }

            std::vector<std::size_t> de(d0);

            if (de.size() == 2 && de[1] == 1) {
                de[1] = n;
            } else {
                de.push_back(n);
            }

            while (de.size() > 2 && de.back() == 1) {
                de.pop_back();
            }

            std::vector<mwSize> me(de.rbegin(), de.rend());

            while (me.size() > 2 && me.back() == 1) {
                me.pop_back();
            }

            return mxCreateNumericArray(static_cast<mwSize>(me.size()), me.data(), mxDOUBLE_CLASS, mxREAL);
        }

        std::vector<std::uint64_t> dc(d0.begin(), d0.end());
        std::vector<std::uint8_t> perm(numel * n * 8);

        if (n == 1) {
            if (d0.size() != 2) {
                return nullptr;
            }

            nd::colmajor_to_rowmajor(static_cast<const std::uint8_t*>(mxGetData(mx[0])), perm.data(), dc, 8);
            mxArray* r = mxCreateNumericMatrix(static_cast<mwSize>(d0[1]), static_cast<mwSize>(d0[0]), cls, mxREAL);
            std::memcpy(mxGetData(r), perm.data(), perm.size());
            return r;
        }

        if (d0.size() == 2 && d0[1] == 1) {
            dc[1] = n;
        } else {
            dc.push_back(n);
        }

        std::vector<std::uint8_t> cat(perm.size());

        for (std::size_t k = 0; k < n; ++k) {
            std::memcpy(&cat[k * numel * 8], mxGetData(mx[k]), numel * 8);
        }

        while (dc.size() > 2 && dc.back() == 1) {
            dc.pop_back();
        }

        nd::colmajor_to_rowmajor(cat.data(), perm.data(), dc, 8);
        std::vector<mwSize> md(dc.rbegin(), dc.rend());

        while (md.size() > 2 && md.back() == 1) {
            md.pop_back();
        }

        mxArray* r = mxCreateNumericArray(static_cast<mwSize>(md.size()), md.data(), cls, mxREAL);
        std::memcpy(mxGetData(r), perm.data(), perm.size());
        return r;
    }

    /** @brief The names of an object (as set) */
    static std::vector<std::string> keyset(const Value& v) {
        std::vector<std::string> k;

        for (std::size_t i = 0; i < v.size(); ++i) {
            k.push_back(v.members()[i].first);
        }

        std::sort(k.begin(), k.end());
        k.erase(std::unique(k.begin(), k.end()), k.end());
        return k;
    }

    /**
     * Lists of objects: one is the item itself (cell2mat({s}.')'); several with the same names are
     * an n x 1 struct array, which jdatadecode turns into an n x 1 cell when they are annotations.
     * Returns nullptr to keep the 1 x n cell.
     */
    mxArray* object_join(const std::vector<Value>& items, std::vector<mxArray*>& mx, bool annotations) {
        const std::size_t n = items.size();

        if (n == 1) {
            return mx[0];
        }

        const std::vector<std::string> k0 = keyset(items[0]);

        for (std::size_t k = 1; k < n; ++k) {
            if (keyset(items[k]) != k0) {
                return nullptr;
            }
        }

        if (!simplifycellarray_) {
            return nullptr;
        }

        if (annotations) {
            mxArray* c = mxCreateCellMatrix(static_cast<mwSize>(n), 1);

            for (std::size_t k = 0; k < n; ++k) {
                mxSetCell(c, static_cast<mwIndex>(k), mx[k]);
            }

            return c;
        }

        for (std::size_t k = 0; k < n; ++k) {
            if (decoded.count(&items[k]) || !mxIsStruct(mx[k])) {
                return nullptr;              // a mixture: left as a cell
            }
        }

        mxArray* r = struct_join(mx, size_of(mx[0]));

        if (r) {
            for (std::size_t k = 0; k < n; ++k) {
                mxDestroyArray(mx[k]);
            }
        }

        return r;
    }

    /** @brief Structs of one size and the same names joined: n scalars give an n x 1 array */
    mxArray* struct_join(std::vector<mxArray*>& mx, const std::vector<std::size_t>& d0) {
        const std::size_t n = mx.size();

        const int nf = mxGetNumberOfFields(mx[0]);

        for (std::size_t k = 1; k < n; ++k) {
            if (mxGetNumberOfFields(mx[k]) != nf) {
                return nullptr;
            }

            for (int f = 0; f < nf; ++f) {
                if (mxGetFieldNumber(mx[k], mxGetFieldNameByNumber(mx[0], f)) < 0) {
                    return nullptr;
                }
            }
        }

        std::size_t numel = 1;

        for (std::size_t k = 0; k < d0.size(); ++k) {
            numel *= d0[k];
        }

        if (n == 1) {
            if (d0.size() != 2) {
                return nullptr;
            }

            if (numel == 1) {
                return mxDuplicateArray(mx[0]);   // s' is s
            }
        }

        if (!simplifycellarray_ || numel == 0) {
            return nullptr;
        }

        // the element order of the joined array: as for numbers (cat, then dims reversed), on indices
        std::vector<std::uint64_t> dc(d0.begin(), d0.end());
        std::vector<std::uint64_t> src(numel * n), perm(numel * n);
        std::vector<mwSize> md;

        for (std::size_t k = 0; k < src.size(); ++k) {
            src[k] = k;
        }

        if (n == 1) {
            nd::colmajor_to_rowmajor(reinterpret_cast<const std::uint8_t*>(src.data()), reinterpret_cast<std::uint8_t*>(perm.data()), dc, 8);
            md.push_back(static_cast<mwSize>(d0[1]));
            md.push_back(static_cast<mwSize>(d0[0]));
        } else {
            if (d0.size() == 2 && d0[1] == 1) {
                dc[1] = n;
            } else {
                dc.push_back(n);
            }

            while (dc.size() > 2 && dc.back() == 1) {
                dc.pop_back();
            }

            nd::colmajor_to_rowmajor(reinterpret_cast<const std::uint8_t*>(src.data()), reinterpret_cast<std::uint8_t*>(perm.data()), dc, 8);
            md.assign(dc.rbegin(), dc.rend());

            while (md.size() > 2 && md.back() == 1) {
                md.pop_back();
            }
        }

        std::vector<const char*> names(static_cast<std::size_t>(nf));

        for (int f = 0; f < nf; ++f) {
            names[static_cast<std::size_t>(f)] = mxGetFieldNameByNumber(mx[0], f);
        }

        mxArray* r = mxCreateStructArray(static_cast<mwSize>(md.size()), md.data(), nf, names.data());

        for (std::size_t e = 0; e < perm.size(); ++e) {
            const std::size_t g = static_cast<std::size_t>(perm[e]);   // element g of the concatenation
            const mxArray* from = mx[g / numel];

            for (int f = 0; f < nf; ++f) {
                const mxArray* x = mxGetField(from, static_cast<mwIndex>(g % numel), names[static_cast<std::size_t>(f)]);
                mxSetFieldByNumber(r, static_cast<mwIndex>(e), f, x ? mxDuplicateArray(x) : mxCreateDoubleMatrix(0, 0, mxREAL));
            }
        }

        return r;
    }

    mxArray* extension(const Extension& e, bool& numeric_origin) {
        // complex64 (type 8) loads as a single complex, complex128 (type 9) as a double complex
        if (e.type == 8 && e.bytes.size() == 8) {
            mxArray* r = mxCreateNumericMatrix(1, 1, mxSINGLE_CLASS, mxCOMPLEX);
            std::memcpy(mxGetData(r), &e.bytes[0], 4);
            std::memcpy(mxGetImagData(r), &e.bytes[4], 4);
            numeric_origin = true;
            return r;
        }

        if (e.type == 9 && e.bytes.size() == 16) {
            mxArray* r = mxCreateDoubleMatrix(1, 1, mxCOMPLEX);
            std::memcpy(mxGetPr(r), &e.bytes[0], 8);
            std::memcpy(mxGetPi(r), &e.bytes[8], 8);
            numeric_origin = true;
            return r;
        }

        unsupported("extension values other than complex numbers");
    }

    /** @brief A field name as loadbj sets it: the name, or encodevarname of it */
    std::string field_name(const std::string& key) {
        if (key.empty()) {
            return "x0x0_";
        }

        if (key.size() > 63) {
            unsupported("member names longer than 63 characters");
        }

        bool plain = (key[0] >= 'a' && key[0] <= 'z') || (key[0] >= 'A' && key[0] <= 'Z');

        for (std::size_t k = 1; k < key.size() && plain; ++k) {
            const char c = key[k];
            plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        }

        if (plain) {
            return key;
        }

        // anything else exactly as jsonlab's encodevarname gives it (MATLAB and Octave differ),
        // asked once per distinct name
        std::map<std::string, std::string>::const_iterator hit = names_.find(key);

        if (hit != names_.end()) {
            return hit->second;
        }

        mxArray* in = byte_chars(key.data(), key.size(), false);
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 1, &in, "encodevarname");
        mxDestroyArray(in);
        char* c = mxArrayToString(out);
        std::string r(c ? c : "");
        mxFree(c);
        mxDestroyArray(out);

        if (r.size() > 63) {
            unsupported("member names longer than 63 characters");
        }

        names_[key] = r;
        ++encodevarname_calls;
        return r;
    }

  public:
    std::size_t encodevarname_calls = 0;

  private:
    std::map<std::string, std::string> names_;

    static bool jdata_keyword(const std::string& k) {
        return k.size() > 2 && ((k[0] == '_' && k.back() == '_') || k.compare(0, 6, "x0x5F_") == 0);
    }

    mxArray* object(const Value& v) {
        const Members& m = v.members();

        if (!m.empty() && m[0].first == "\x01SoA") {
            return soa(v);
        }

        // an annotated array decoded ahead: a struct to loadbj, an array after jdatadecode
        std::map<const Value*, Value>::const_iterator d = decoded.find(&v);

        if (d != decoded.end()) {
            bool numeric;
            return convert_decoded(d->second, numeric);
        }

        if (m.empty()) {
            if (yaml_ || msgpack_) {
                return mxCreateStructMatrix(1, 1, 0, nullptr);   // loadyaml, loadmsgpack: struct()
            }

            return mxCreateDoubleMatrix(0, 0, mxREAL);   // {} leaves loadbj's object as []
        }

        // names in first-seen order, the last value of a repeated name winning (struct assignment)
        std::vector<std::string> names;
        std::vector<const Value*> vals;

        for (std::size_t k = 0; k < m.size(); ++k) {
            const std::string f = field_name(m[k].first);

            if (jdata_keyword(m[k].first)) {
                needdecode = true;
            }

            std::vector<std::string>::iterator it = std::find(names.begin(), names.end(), f);

            if (it == names.end()) {
                names.push_back(f);
                vals.push_back(&m[k].second);
            } else {
                vals[static_cast<std::size_t>(it - names.begin())] = &m[k].second;
            }
        }

        std::vector<const char*> cn(names.size());

        for (std::size_t k = 0; k < names.size(); ++k) {
            cn[k] = names[k].c_str();
        }

        mxArray* s = mxCreateStructMatrix(1, 1, static_cast<int>(cn.size()), cn.data());
        const std::string bytestream = field_name("_ByteStream_");

        for (std::size_t k = 0; k < vals.size(); ++k) {
            bool numeric;
            const Value& x = *vals[k];

            if (!json_ && !yaml_ && !msgpack_ && x.kind() == Value::BigNum && names[k] == bytestream) {
                // JData: a binary _ByteStream_ is an H value of raw bytes (a uint8 row, as loadbj.m)
                const std::string& b = x.str();
                mxArray* r = mxCreateNumericMatrix(1, static_cast<mwSize>(b.size()), mxUINT8_CLASS, mxREAL);

                if (!b.empty()) {
                    std::memcpy(mxGetData(r), b.data(), b.size());
                }

                mxSetFieldByNumber(s, 0, static_cast<int>(k), r);
                continue;
            }

            mxSetFieldByNumber(s, 0, static_cast<int>(k), convert(x, numeric));
        }

        return s;
    }

    /** @brief A decoded JData value as jdatadecode leaves it */
    mxArray* convert_decoded(const Value& v, bool& numeric) {
        numeric = false;

        if (v.is_object() && jdata_field(v, "_ArrayIsSparse_")) {
            return sparse(v);
        }

        if (v.is_ndarray()) {
            return array_of(v.nd());
        }

        if (v.is_string()) {
            // a char array of one row: its UTF-8 text back as code points
            return mxCreateString(v.str().c_str());
        }

        return convert(v, numeric);
    }

    mxArray* sparse(const Value& v) {
        SparseView s;

        if (!sparse_view(v, s)) {
            unsupported("this sparse array layout");
        }

        const bool logical = s.dtype == DType::Bool;
        const std::size_t nnz = s.i.size();

        if (logical && s.complex) {
            unsupported("complex logical sparse arrays");
        }

        // compressed sparse columns: sort by column, then row
        std::vector<std::size_t> order(nnz);

        for (std::size_t k = 0; k < nnz; ++k) {
            order[k] = k;
        }

        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return s.j[a] != s.j[b] ? s.j[a] < s.j[b] : s.i[a] < s.i[b];
        });

        mxArray* r = logical ? mxCreateSparseLogicalMatrix(static_cast<mwSize>(s.rows), static_cast<mwSize>(s.cols), static_cast<mwSize>(std::max<std::size_t>(nnz, 1)))
                     : mxCreateSparse(static_cast<mwSize>(s.rows), static_cast<mwSize>(s.cols), static_cast<mwSize>(std::max<std::size_t>(nnz, 1)), s.complex ? mxCOMPLEX : mxREAL);
        mwIndex* ir = mxGetIr(r);
        mwIndex* jc = mxGetJc(r);
        std::size_t out = 0;

        for (std::size_t c = 0, k = 0; c <= s.cols; ++c) {
            jc[c] = static_cast<mwIndex>(out);

            while (c < s.cols && k < nnz && s.j[order[k]] == c) {
                const std::size_t e = order[k++];

                // repeated (row, column) pairs add up, as MATLAB's sparse() does
                if (out > jc[c] && ir[out - 1] == static_cast<mwIndex>(s.i[e])) {
                    if (logical) {
                        mxGetLogicals(r)[out - 1] = mxGetLogicals(r)[out - 1] || s.re[e] != 0;
                    } else {
                        mxGetPr(r)[out - 1] += s.re[e];

                        if (s.complex) {
                            mxGetPi(r)[out - 1] += s.im[e];
                        }
                    }

                    continue;
                }

                ir[out] = static_cast<mwIndex>(s.i[e]);

                if (logical) {
                    mxGetLogicals(r)[out] = s.re[e] != 0;
                } else {
                    mxGetPr(r)[out] = s.re[e];

                    if (s.complex) {
                        mxGetPi(r)[out] = s.im[e];
                    }
                }

                ++out;
            }
        }

        return r;
    }

    /** @brief A list: items converted, then joined by loadbj's rule when they are numbers of one size */
    mxArray* list(const std::vector<Value>& items, bool& numeric_origin) {
        numeric_origin = false;

        if (items.empty()) {
            return mxCreateCellMatrix(0, 1);
        }

        std::vector<mxArray*> mx(items.size());
        std::vector<char> num(items.size());   // 1: a number; 2: char or logical (double() takes them)

        for (std::size_t k = 0; k < items.size(); ++k) {
            bool n;
            mx[k] = convert(items[k], n);
            const bool from_struct = items[k].is_object();   // a struct to loadbj, decoded or not
            num[k] = from_struct || mxIsSparse(mx[k]) ? 0 : mxIsNumeric(mx[k]) ? 1 : (mxIsChar(mx[k]) || mxIsLogical(mx[k])) ? 2 : 0;
        }

        // loadbj joins numbers that all have one size (a char or logical among them keeps the
        // cell); numbers of other classes are made double
        bool allnum = true;

        for (std::size_t k = 0; k < num.size(); ++k) {
            allnum = allnum && num[k] == 1;
        }

        if (simplifycell_ && allnum) {
            // the items are lists ('[', typed or not) or numbers, as loadbj.m tells them apart
            const bool itemarrays = items[0].is_array() || items[0].is_ndarray();
            mxArray* joined = complex_row(mx, itemarrays);

            if (!joined) {
                joined = join(mx, itemarrays);
            }

            if (joined) {
                for (std::size_t k = 0; k < mx.size(); ++k) {
                    mxDestroyArray(mx[k]);
                }

                numeric_origin = true;
                return joined;
            }
        }

        mxArray* c = mxCreateCellMatrix(1, static_cast<mwSize>(mx.size()));

        for (std::size_t k = 0; k < mx.size(); ++k) {
            mxSetCell(c, static_cast<mwIndex>(k), mx[k]);
        }

        return c;
    }

    /**
     * A list of number scalars with at least one complex (BJData complex extensions), as loadbj.m
     * joins them: a 1 x n complex row (n x 1 for one-number lists), single when all are single,
     * else double (mixed classes)
     */
    static mxArray* complex_row(const std::vector<mxArray*>& mx, bool column) {
        bool cpx = false, sgl = true;

        for (std::size_t k = 0; k < mx.size(); ++k) {
            if (!mxIsNumeric(mx[k]) || mxIsSparse(mx[k]) || mxGetNumberOfElements(mx[k]) != 1 || mxGetNumberOfDimensions(mx[k]) != 2) {
                return nullptr;
            }

            cpx = cpx || mxIsComplex(mx[k]);
            sgl = sgl && mxGetClassID(mx[k]) == mxSINGLE_CLASS;
        }

        if (!cpx) {
            return nullptr;
        }

        const mwSize n = static_cast<mwSize>(mx.size());
        mxArray* r = mxCreateNumericMatrix(column ? n : 1, column ? 1 : n, sgl ? mxSINGLE_CLASS : mxDOUBLE_CLASS, mxCOMPLEX);

        for (mwSize k = 0; k < n; ++k) {
            if (sgl) {
                static_cast<float*>(mxGetData(r))[k] = *static_cast<float*>(mxGetData(mx[k]));
                static_cast<float*>(mxGetImagData(r))[k] = mxIsComplex(mx[k]) ? *static_cast<float*>(mxGetImagData(mx[k])) : 0.0f;
            } else {
                mxArray* d = to_double(mx[k]);
                mxGetPr(r)[k] = mxGetPr(d)[0];
                mxGetPi(r)[k] = mxIsComplex(d) ? mxGetPi(d)[0] : 0.0;
                mxDestroyArray(d);
            }
        }

        return r;
    }

    /**
     * loadbj's join of same-sized numbers: arrays nest in row-major order, so n items of
     * shape [d1,...,dk] make an n-by-d1-by-...-by-dk array; items that are not lists (numbers)
     * make a row, one-number lists a column, and 1 x d rows an n x d matrix. Mixed classes are
     * joined as doubles. Returns nullptr when loadbj keeps the cell.
     */
    mxArray* join(std::vector<mxArray*>& mx, bool itemarrays) {
        const std::vector<std::size_t> d0 = size_of(mx[0]);
        const std::size_t n = mx.size();
        bool oneclass = true;

        for (std::size_t k = 0; k < n; ++k) {
            if (size_of(mx[k]) != d0 || mxIsComplex(mx[k]) != mxIsComplex(mx[0])) {
                return nullptr;
            }

            oneclass = oneclass && mxGetClassID(mx[k]) == mxGetClassID(mx[0]);
        }

        std::size_t numel = 1;

        for (std::size_t k = 0; k < d0.size(); ++k) {
            numel *= d0[k];
        }

        if (numel == 0) {
            // empty items are not joined (loadbj.m keeps them in a cell, as loadjson.m does:
            // joining n of them made one n x 0 x 0 array)
            return nullptr;
        }

        if (mxIsComplex(mx[0])) {
            return nullptr;                  // rare: left to loadbj.m's own result
        }

        std::vector<mxArray*> parts(mx);
        std::vector<mxArray*> made;

        if (!oneclass) {
            for (std::size_t k = 0; k < n; ++k) {
                if (mxGetClassID(parts[k]) != mxDOUBLE_CLASS) {
                    parts[k] = to_double(parts[k]);
                    made.push_back(parts[k]);
                }
            }
        }

        const mxClassID cls = mxGetClassID(parts[0]);
        const std::size_t es = elem_bytes(parts[0]);
        std::vector<std::size_t> dims;

        if (!itemarrays) {
            dims = {1, n * numel};           // numbers: a row ([object{:}] as one row)
        } else if (numel == 1) {
            dims = {n, 1};                   // one-number lists: a column
        } else if (d0.size() == 2 && d0[0] == 1) {
            dims = {n, d0[1]};               // rows: n x d
        } else {
            dims.push_back(n);
            dims.insert(dims.end(), d0.begin(), d0.end());
        }

        while (dims.size() > 2 && dims.back() == 1) {
            dims.pop_back();
        }

        std::vector<mwSize> md(dims.begin(), dims.end());
        mxArray* r = mxCreateNumericArray(static_cast<mwSize>(md.size()), md.data(), cls, mxREAL);
        std::uint8_t* out = static_cast<std::uint8_t*>(mxGetData(r));

        for (std::size_t k = 0; k < n; ++k) {
            const std::uint8_t* in = static_cast<const std::uint8_t*>(mxGetData(parts[k]));

            if (!itemarrays) {
                std::memcpy(out + k * numel * es, in, numel * es);   // back to back
                continue;
            }

            // item k's element e goes to (k, e): column-major, k runs fastest
            for (std::size_t e = 0; e < numel; ++e) {
                std::memcpy(out + (e * n + k) * es, in + e * es, es);
            }
        }

        for (mxArray* p : made) {
            mxDestroyArray(p);
        }

        return r;
    }

    // ---- structure-of-arrays records: an N x 1 struct array ----

    struct Leaf {
        std::vector<std::string> path;     // field names from the record
        const Value* column;
    };

    void leaves(const Value& obj, std::vector<std::string> path, std::vector<Leaf>& out) {
        const Members& m = obj.members();

        for (std::size_t k = 0; k < m.size(); ++k) {
            if (m[k].first == "\x01SoA") {
                continue;
            }

            std::vector<std::string> p(path);
            p.push_back(field_name(m[k].first));

            if (m[k].second.is_object()) {
                leaves(m[k].second, p, out);
            } else {
                Leaf l = {p, &m[k].second};
                out.push_back(l);
            }
        }
    }

    /**
     * @brief One record's nested array field from a row-major column (elements from at, which
     * moves past them), as loadbj.m's decode_array_value builds it: scalars join into a row, rows
     * of one size into the rows of a matrix, anything else into a 1 x n cell
     */
    static mxArray* soa_array(const NDArray& a, std::size_t& at, const std::vector<std::uint64_t>& shape, std::size_t level) {
        const std::size_t n = static_cast<std::size_t>(shape[level]);
        const std::size_t es = dtype_size(a.dtype);
        const bool b = a.dtype == DType::Bool;

        if (n == 0) {
            return mxCreateDoubleMatrix(0, 0, mxREAL);
        }

        if (level + 1 == shape.size()) {
            mxArray* r = b ? mxCreateLogicalMatrix(1, static_cast<mwSize>(n)) : mxCreateNumericMatrix(1, static_cast<mwSize>(n), class_of(a.dtype), mxREAL);
            std::memcpy(mxGetData(r), a.bytes() + at * es, n * es);
            at += n;
            return r;
        }

        std::vector<mxArray*> c(n);
        bool scalars = true, rows = true;

        for (std::size_t k = 0; k < n; ++k) {
            c[k] = soa_array(a, at, shape, level + 1);
            scalars = scalars && !mxIsCell(c[k]) && mxGetNumberOfElements(c[k]) == 1;
            rows = rows && !mxIsCell(c[k]) && mxGetNumberOfDimensions(c[k]) == 2 && mxGetM(c[k]) == 1 && mxGetN(c[k]) > 0 &&
                   mxGetN(c[k]) == mxGetN(c[0]);
        }

        mxArray* r = nullptr;

        if (scalars || rows) {
            // [elems{:}] for scalars, vertcat(elems{:}) for rows
            const std::size_t m = scalars ? 1 : mxGetN(c[0]);
            const mwSize rr = scalars ? 1 : static_cast<mwSize>(n), cc = scalars ? static_cast<mwSize>(n) : static_cast<mwSize>(m);
            r = b ? mxCreateLogicalMatrix(rr, cc) : mxCreateNumericMatrix(rr, cc, class_of(a.dtype), mxREAL);
            std::uint8_t* d = static_cast<std::uint8_t*>(mxGetData(r));

            for (std::size_t k = 0; k < n; ++k) {
                const std::uint8_t* x = static_cast<const std::uint8_t*>(mxGetData(c[k]));

                for (std::size_t j = 0; j < m; ++j) {
                    std::memcpy(d + (scalars ? k : k + j * n) * es, x + j * es, es);
                }

                mxDestroyArray(c[k]);
            }

            return r;
        }

        r = mxCreateCellMatrix(1, static_cast<mwSize>(n));

        for (std::size_t k = 0; k < n; ++k) {
            mxSetCell(r, static_cast<mwIndex>(k), c[k]);
        }

        return r;
    }

    /** @brief Record e of a column, as loadbj's decode_soa_column gives it (nrec: the number of
     *  record dims leading the column's dims; the rest are an array field's shape) */
    mxArray* cell_of(const Value& col, std::size_t e, std::size_t count, std::size_t nrec) {
        if (col.is_ndarray()) {
            const NDArray& a = col.nd();
            const std::size_t k = a.numel() / std::max<std::size_t>(count, 1);   // elements per record
            const std::size_t es = dtype_size(a.dtype);

            if (k == 1) {
                if (a.dtype == DType::Bool) {
                    return mxCreateLogicalScalar(a.bytes()[e] != 0);
                }

                mxArray* r = mxCreateNumericMatrix(1, 1, class_of(a.dtype), mxREAL);
                std::memcpy(mxGetData(r), a.bytes() + e * es, es);
                return r;
            }

            const NDArray rm = a.order == Order::RowMajor || a.order_free() ? a : a.to_order(Order::RowMajor);
            const std::uint8_t* src = rm.bytes() + e * k * es;

            if (a.dims.size() > nrec + 1) {
                // a nested array field ([[U U U][U U U]]), as loadbj's decode_array_value builds it
                const std::vector<std::uint64_t> shape(a.dims.begin() + static_cast<std::ptrdiff_t>(nrec), a.dims.end());
                std::size_t at = e * k;
                return soa_array(rm, at, shape, 0);
            }

            // a fixed 1-D array: a 1 x k row (records are rows of the column, row-major)
            mxArray* r = a.dtype == DType::Bool ? mxCreateLogicalMatrix(1, static_cast<mwSize>(k))
                         : mxCreateNumericMatrix(1, static_cast<mwSize>(k), class_of(a.dtype), mxREAL);
            std::memcpy(mxGetData(r), src, k * es);
            return r;
        }

        if (col.is_array()) {
            const Value& x = col.array_items()[e];

            if (x.is_string()) {
                return x.str().empty() ? byte_chars(nullptr, 0, true) : text(x.str());   // '' is 0 x 0 there
            }

            if (x.is_null()) {
                return mxCreateDoubleMatrix(0, 0, mxREAL);
            }

            if (x.is_array()) {
                // a fixed array of mixed elements: joined as loadbj concatenates them
                bool n;
                return list(x.array_items(), n);
            }

            bool n;
            return convert(x, n);
        }

        return mxCreateDoubleMatrix(0, 0, mxREAL);
    }

    mxArray* soa(const Value& v) {
        const Value& tag = v.members()[0].second;
        const NDArray& d = tag.find("dims")->nd();
        std::vector<std::uint64_t> dims(d.data<std::uint64_t>(), d.data<std::uint64_t>() + d.numel());

        if (tag.find("order")->as_bool()) {
            unsupported("column-major structure-of-arrays counts");
        }

        std::size_t count = 1;

        for (std::size_t k = 0; k < dims.size(); ++k) {
            count *= static_cast<std::size_t>(dims[k]);
        }

        std::vector<Leaf> ls;
        leaves(v, std::vector<std::string>(), ls);

        // the record template: the schema's names, nested structs for nested records
        std::vector<std::string> top;

        for (std::size_t k = 0; k < ls.size(); ++k) {
            if (std::find(top.begin(), top.end(), ls[k].path[0]) == top.end()) {
                top.push_back(ls[k].path[0]);
            }
        }

        std::vector<const char*> cn(top.size());

        for (std::size_t k = 0; k < top.size(); ++k) {
            cn[k] = top[k].c_str();
        }

        // count x 1 (repmat(template, count, 1)); N-D: reshape(fliplr(dim)) then permute
        mxArray* s = mxCreateStructMatrix(static_cast<mwSize>(count), 1, static_cast<int>(cn.size()), cn.data());

        for (std::size_t e = 0; e < count; ++e) {
            for (std::size_t l = 0; l < ls.size(); ++l) {
                set_path(s, e, ls[l].path, 0, cell_of(*ls[l].column, e, count, dims.size()), v, ls);
            }
        }

        if (dims.size() > 1) {
            // record r (row-major over dims) goes to MATLAB's column-major position of dims
            std::vector<mwSize> md(dims.begin(), dims.end());
            mxArray* t = mxCreateStructArray(static_cast<mwSize>(md.size()), md.data(), static_cast<int>(cn.size()), cn.data());
            std::vector<std::uint64_t> idx(dims.size(), 0);

            for (std::size_t r = 0; r < count; ++r) {
                std::size_t c = 0, stride = 1;

                for (std::size_t k = 0; k < dims.size(); ++k) {
                    c += static_cast<std::size_t>(idx[k]) * stride;
                    stride *= static_cast<std::size_t>(dims[k]);
                }

                for (int f = 0; f < static_cast<int>(cn.size()); ++f) {
                    mxSetFieldByNumber(t, static_cast<mwIndex>(c), f, mxDuplicateArray(mxGetFieldByNumber(s, static_cast<mwIndex>(r), f)));
                }

                for (std::size_t k = dims.size(); k-- > 0;) {
                    if (++idx[k] < dims[k]) {
                        break;
                    }

                    idx[k] = 0;
                }
            }

            mxDestroyArray(s);
            return t;
        }

        return s;
    }

    /** @brief Set s(e).path = value, making the nested structs on the way */
    void set_path(mxArray* s, std::size_t e, const std::vector<std::string>& path, std::size_t level, mxArray* value, const Value& root,
                  const std::vector<Leaf>& ls) {
        int f = mxGetFieldNumber(s, path[level].c_str());

        if (f < 0) {
            f = mxAddField(s, path[level].c_str());
        }

        if (level + 1 == path.size()) {
            mxArray* old = mxGetFieldByNumber(s, static_cast<mwIndex>(e), f);

            if (old) {
                mxDestroyArray(old);
            }

            mxSetFieldByNumber(s, static_cast<mwIndex>(e), f, value);
            return;
        }

        mxArray* sub = mxGetFieldByNumber(s, static_cast<mwIndex>(e), f);

        if (!sub || !mxIsStruct(sub)) {
            if (sub) {
                mxDestroyArray(sub);
            }

            // the nested record's names, in schema order
            std::vector<std::string> names;

            for (std::size_t k = 0; k < ls.size(); ++k) {
                bool prefix = ls[k].path.size() > level + 1;

                for (std::size_t j = 0; j <= level && prefix; ++j) {
                    prefix = ls[k].path[j] == path[j];
                }

                if (prefix && std::find(names.begin(), names.end(), ls[k].path[level + 1]) == names.end()) {
                    names.push_back(ls[k].path[level + 1]);
                }
            }

            std::vector<const char*> cn(names.size());

            for (std::size_t k = 0; k < names.size(); ++k) {
                cn[k] = names[k].c_str();
            }

            sub = mxCreateStructMatrix(1, 1, static_cast<int>(cn.size()), cn.data());
            mxSetFieldByNumber(s, static_cast<mwIndex>(e), f, sub);
        }

        set_path(sub, 0, path, level + 1, value, root, ls);
        (void)root;
    }
};

/** @brief The bytes of the input: a file's, or the char/uint8 array's own */
std::string input_bytes(const mxArray* in) {
    if (mxIsUint8(in) || mxIsInt8(in)) {
        return std::string(static_cast<const char*>(mxGetData(in)), mxGetNumberOfElements(in));
    }

    if (!mxIsChar(in)) {
        usage("jdai:input", "the input must be a file name, or the data as char or uint8");
    }

    const std::size_t n = mxGetNumberOfElements(in);
    const mxChar* c = mxGetChars(in);
    std::string s(n, '\0');
    bool bytes = true;

    for (std::size_t k = 0; k < n; ++k) {
        bytes = bytes && c[k] < 256;
        s[k] = static_cast<char>(c[k]);
    }

    // a short text naming an existing file is read (loadbj: exist(fname, 'file')); else it is the data
    if (n < 4096 && bytes) {
        FILE* f = std::fopen(s.c_str(), "rb");

        if (f) {
            std::fclose(f);
            return read_file(s);
        }
    }

    return s;
}

/** @brief Whether every member of an annotated object is an array keyword the native decoder
 *  takes in full; others (_ArrayLabel_, _ArrayUnits_, attributes, ...) make jdatadecode.m build
 *  a jdict, so such nodes are left to it */
bool plain_annotation(const Value& v) {
    static const char* const keys[] = {"_ArrayType_", "_ArraySize_", "_ArrayData_", "_ArrayZipType_", "_ArrayZipSize_", "_ArrayZipData_",
                                       "_ArrayIsComplex_", "_ArrayIsSparse_", "_ArrayOrder_", "_ArrayShuffle_", "_ArrayZipEndian_",
                                       "_ArrayZipLevel_", "_ArrayZipOptions_", "_ArrayChunks_", "_ByteStream_"
                                      };

    for (std::size_t k = 0; k < v.size(); ++k) {
        std::string n = v.members()[k].first;

        if (n.compare(0, 5, "x0x5F") == 0) {
            n = n.substr(5);
        } else if (n.size() > 1 && n[0] == 'x' && n[1] == '_') {
            n = n.substr(1);
        }

        bool ok = false;

        for (const char* key : keys) {
            ok = ok || n == key;
        }

        if (!ok) {
            return false;
        }
    }

    return true;
}

/** @brief Collect the annotated nodes of a tree (not inside other annotated nodes) */
void annotated(const Value& v, std::vector<const Value*>& out) {
    if (jdata_is_annotated(v) && plain_annotation(v)) {
        out.push_back(&v);
    } else if (v.is_object()) {
        for (std::size_t k = 0; k < v.size(); ++k) {
            annotated(v.members()[k].second, out);
        }
    } else if (v.is_array()) {
        for (std::size_t k = 0; k < v.size(); ++k) {
            annotated(v.array_items()[k], out);
        }
    }
}

mxArray* text_chars(const std::string& s);

/**
 * @brief A JSON-Mmap table as loadbj/loadjson return it: a 1 x N cell of {path, [start, length, ...]};
 * three: always [start, length, before] (loadjson), else before only when nonzero (loadbj); then
 * MMapExclude and MMapInclude through jsonlab's filterjsonmmap
 */
mxArray* mmap_cell(const std::vector<MmapEntry>& es, bool three, const Opts& o) {
    mxArray* c = mxCreateCellMatrix(1, static_cast<mwSize>(es.size()));

    for (std::size_t k = 0; k < es.size(); ++k) {
        const MmapEntry& e = es[k];
        const std::size_t nf = three ? 3 : (e.fields >= 3 && e.before ? 3 : 2);
        mxArray* loc = mxCreateDoubleMatrix(1, static_cast<mwSize>(nf), mxREAL);
        mxGetPr(loc)[0] = static_cast<double>(e.start);
        mxGetPr(loc)[1] = static_cast<double>(e.length);

        if (nf > 2) {
            mxGetPr(loc)[2] = static_cast<double>(e.before);
        }

        mxArray* pair = mxCreateCellMatrix(1, 2);
        mxSetCell(pair, 0, text_chars(e.path));
        mxSetCell(pair, 1, loc);
        mxSetCell(c, static_cast<mwIndex>(k), pair);
    }

    static const char* const filters[] = {"MMapExclude", "MMapInclude"};

    for (int f = 0; f < 2; ++f) {
        const mxArray* pat = o.get(filters[f]);

        if (pat && !mxIsEmpty(pat)) {
            mxArray* in[3] = {c, mxDuplicateArray(pat), mxCreateDoubleScalar(f)};
            mxArray* out = nullptr;

            if (mexCallMATLABWithTrap(1, &out, 3, in, "filterjsonmmap")) {
                unsupported("MMapInclude/MMapExclude without jsonlab's filterjsonmmap");
            }

            mxDestroyArray(in[1]);
            mxDestroyArray(in[2]);
            mxDestroyArray(c);
            c = out;
        }
    }

    return c;
}

/** @brief The outputs when only the table is asked for (MmapOnly): it, needdecode false, it */
void mmap_only(int nlhs, mxArray* plhs[], mxArray* cell) {
    plhs[0] = cell;

    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(false);
    }

    if (nlhs > 2) {
        plhs[2] = mxDuplicateArray(cell);
    }
}

void load_binary(int nlhs, mxArray* plhs[], const mxArray* input, const Opts& o, bool ubjson) {
    // what loadbj.m does differently from this backend: let it handle those
    if (o.num("UseMap", 0) != 0 || o.num("NameIsString", 0) != 0 || o.get("ObjectID") || o.get("MaxBuffer") ||
            o.num("SimplifyCellArray", 0) != 0 || o.num("FormatVersion", 2) < 2 || nlhs > 3) {
        unsupported("these options");
    }

    const bool mmaponly = o.num("MmapOnly", 0) != 0, wantmap = mmaponly || nlhs > 2;

    // Endian 'B' (loadubjson passes it): big-endian numbers, as UBJSON
    const std::string endian = o.str("Endian", ubjson ? "B" : "L");
    ubjson = endian == "B" || endian == "b";

    const std::string bytes = input_bytes(input);
    ReadOptions ro;
    ro.ubjson = ubjson;
    ro.soa_columns = true;
    ro.soa_marker = true;
    MmapTable table;

    if (wantmap) {
        ro.mmap = &table;
    }

    Value v = parse_bjdata(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), ro);
    mxArray* mm = nullptr;

    if (wantmap) {
        // loadbj lists the roots that are containers, with [start, length]
        std::vector<MmapEntry> es;
        bool skip = false;

        for (std::size_t k = 0; k < table.entries.size(); ++k) {
            MmapEntry e = table.entries[k];
            const bool root = e.path.find_first_of(".[") == std::string::npos;

            if (root) {
                const char c = bytes[static_cast<std::size_t>(e.start - 1)];
                skip = c != '{' && c != '[';
                e.fields = 2;
            }

            if (!skip) {
                es.push_back(e);
            }
        }

        mm = mmap_cell(es, false, o);

        if (mmaponly) {
            mmap_only(nlhs, plhs, mm);
            return;
        }
    }

    // values and chunks moved by in-place updates (JData _DataReplace_ stubs) put back, their
    // replacement records dropped (DataReplace 0: kept as they are)
    if (o.num("DataReplace", 1) != 0) {
        jdata_replace(v);
    }

    Converter c(o);

    // the JData arrays decoded side by side, column-major, before the tree is built
    if (o.num("JDataDecode", 1) != 0) {
        std::vector<const Value*> nodes;
        annotated(v, nodes);

        if (!nodes.empty()) {
            std::vector<Value> out;
            std::vector<bool> ok;
            DecodeOptions d;
            d.order = DecodeOptions::ColMajor;

            try {
                jdata_decode_many(nodes, out, ok, d);
            } catch (const Error&) {
                unsupported("an annotation the native decoder refuses");   // loadbj.m warns and keeps it
            }

            for (std::size_t k = 0; k < nodes.size(); ++k) {
                if (ok[k]) {
                    c.decoded[nodes[k]] = out[k];
                } else {
                    c.needdecode = true;
                }
            }
        }
    }

    bool numeric;
    plhs[0] = c.convert(v, numeric);

    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(c.needdecode);
    }

    if (nlhs > 2) {
        plhs[2] = mm ? mm : mxCreateCellMatrix(1, 0);
    } else if (mm) {
        mxDestroyArray(mm);
    }
}

/** @brief Text input as UTF-8: Octave's chars are already bytes; MATLAB's are UTF-16 code units */
std::string json_input(const mxArray* in) {
    if (!mxIsChar(in)) {
        return input_bytes(in);
    }

    const std::size_t n = mxGetNumberOfElements(in);
    const mxChar* c = mxGetChars(in);
    bool bytes = true;

    for (std::size_t k = 0; k < n && bytes; ++k) {
        bytes = c[k] < 128 || (octave() && c[k] < 256);
    }

    if (bytes) {
        return input_bytes(in);              // a file name, or the text itself
    }

    std::string s;
    s.reserve(n + 16);

    for (std::size_t k = 0; k < n; ++k) {
        std::uint32_t cp = c[k];

        if (cp >= 0xD800 && cp < 0xDC00 && k + 1 < n && c[k + 1] >= 0xDC00 && c[k + 1] < 0xE000) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (c[k + 1] - 0xDC00);
            ++k;
        }

        const int extra = cp < 0x80 ? 0 : (cp < 0x800 ? 1 : (cp < 0x10000 ? 2 : 3));
        static const unsigned char lead[] = {0x00, 0xC0, 0xE0, 0xF0};
        s.push_back(static_cast<char>(lead[extra] | (cp >> (6 * extra))));

        for (int b = extra - 1; b >= 0; --b) {
            s.push_back(static_cast<char>(0x80 | ((cp >> (6 * b)) & 0x3F)));
        }
    }

    return s;
}

void load_json(int nlhs, mxArray* plhs[], const mxArray* input, const Opts& o) {
    if (o.num("UseMap", 0) != 0 || o.get("ObjectID") || o.num("ParseStringArray", 0) != 0 ||
            o.num("BuiltinJSON", 0) != 0 || o.num("Raw", 0) != 0 || o.num("Header", 0) != 0 || o.get("Encoding") || o.get("WebOptions") ||
            o.num("ShowProgress", 0) != 0 || o.num("FormatVersion", 3) < 2 || nlhs > 3) {
        unsupported("these options");
    }

    const bool mmaponly = o.num("MmapOnly", 0) != 0, wantmap = mmaponly || nlhs > 2;
    MmapTable table;
    std::vector<std::size_t> rootrow;       // where each root's own entry goes

    const std::string text = json_input(input);
    JsonReadOptions jo;
    jo.big_integers = true;                // loadjson keeps integers above 2^53 as uint64/int64
    jo.allow_nan = false;
    std::vector<Value> docs;
    std::size_t at = 0;

    while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r')) {
        ++at;
    }

    if (wantmap) {
        jo.mmap = &table;
    }

    std::size_t docstart = 0;

    while (at < text.size()) {
        if (text[at] != '{' && text[at] != '[') {
            throw Error("json: the outer level must be an object or an array", at);
        }

        MmapEntry root;
        const std::size_t first = table.entries.size();

        if (wantmap) {
            root.path = docs.empty() ? std::string("$") : "$" + std::to_string(docs.size());
            root.start = at + 1;
            root.before = at - docstart;
            root.fields = 3;
        }

        docs.push_back(parse_json(text.data(), text.size(), at, jo));

        if (wantmap) {
            std::size_t end = at;

            while (end > root.start && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\n' || text[end - 1] == '\r')) {
                --end;
            }

            root.length = end - (root.start - 1);
            docstart = end;

            // the members of a later root: $k, not $
            for (std::size_t k = first; k < table.entries.size() && docs.size() > 1; ++k) {
                table.entries[k].path = root.path + table.entries[k].path.substr(1);
            }

            table.entries.insert(table.entries.begin() + static_cast<std::ptrdiff_t>(first), root);
        }
    }

    Converter c(o, true);
    mxArray* mm = nullptr;

    if (wantmap) {
        // what loadjson lists: no entries inside the lists it reads as one block
        std::vector<MmapEntry> es;
        std::size_t k = 0;

        for (std::size_t d = 0; d < docs.size() && k < table.entries.size(); ++d) {
            es.push_back(table.entries[k++]);
            c.mmap_keep(docs[d], 0, table.entries, k, es);
        }

        mm = mmap_cell(es, false, o);

        if (mmaponly) {
            mmap_only(nlhs, plhs, mm);
            return;
        }
    }

    if (docs.size() >= 3 && o.num("DataReplace", 1) != 0) {
        // values and chunks moved by in-place updates (JData _DataReplace_ stubs) put back
        Value rv = Value::array(std::vector<Value>(docs.begin(), docs.end()));

        if (jdata_replace(rv)) {
            docs.assign(rv.array_items().begin(), rv.array_items().end());
        }
    }

    if (o.num("JDataDecode", 1) != 0) {
        std::vector<const Value*> nodes;

        for (std::size_t k = 0; k < docs.size(); ++k) {
            annotated(docs[k], nodes);
        }

        if (!nodes.empty()) {
            std::vector<Value> out;
            std::vector<bool> ok;
            DecodeOptions d;
            d.order = DecodeOptions::ColMajor;

            try {
                jdata_decode_many(nodes, out, ok, d);
            } catch (const Error&) {
                unsupported("an annotation the native decoder refuses");
            }

            for (std::size_t k = 0; k < nodes.size(); ++k) {
                if (ok[k]) {
                    c.decoded[nodes[k]] = out[k];
                } else {
                    c.needdecode = true;
                }
            }
        }
    }

    bool numeric;

    if (docs.empty()) {
        plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
    } else if (docs.size() == 1) {
        plhs[0] = c.convert(docs[0], numeric);
    } else {
        plhs[0] = mxCreateCellMatrix(1, static_cast<mwSize>(docs.size()));

        for (std::size_t k = 0; k < docs.size(); ++k) {
            mxSetCell(plhs[0], static_cast<mwIndex>(k), c.convert(docs[k], numeric));
        }
    }

    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(c.needdecode);
    }

    if (nlhs > 2) {
        plhs[2] = mm ? mm : mxCreateCellMatrix(1, 0);
    } else if (mm) {
        mxDestroyArray(mm);
    }
}

// ----------------------------------------------------------------------
// MATLAB values to jdai values, as savebj.m writes them
// ----------------------------------------------------------------------

DType dtype_of(mxClassID c) {
    switch (c) {
        case mxINT8_CLASS:
            return DType::Int8;

        case mxUINT8_CLASS:
            return DType::UInt8;

        case mxINT16_CLASS:
            return DType::Int16;

        case mxUINT16_CLASS:
            return DType::UInt16;

        case mxINT32_CLASS:
            return DType::Int32;

        case mxUINT32_CLASS:
            return DType::UInt32;

        case mxINT64_CLASS:
            return DType::Int64;

        case mxUINT64_CLASS:
            return DType::UInt64;

        case mxSINGLE_CLASS:
            return DType::Single;

        case mxLOGICAL_CLASS:
            return DType::Bool;

        default:
            return DType::Double;
    }
}

/** @brief A char array's text as UTF-8: Octave's chars are bytes already; MATLAB's are UTF-16 */
std::string utf8_of(const mxChar* c, std::size_t n, std::size_t step = 1) {
    std::string s;
    s.reserve(n);

    for (std::size_t k = 0; k < n; ++k) {
        std::uint32_t cp = c[k * step];

        if (octave()) {
            s.push_back(static_cast<char>(cp & 0xFF));
            continue;
        }

        if (cp >= 0xD800 && cp < 0xDC00 && k + 1 < n && c[(k + 1) * step] >= 0xDC00 && c[(k + 1) * step] < 0xE000) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (c[(k + 1) * step] - 0xDC00);
            ++k;
        }

        const int extra = cp < 0x80 ? 0 : (cp < 0x800 ? 1 : (cp < 0x10000 ? 2 : 3));
        static const unsigned char lead[] = {0x00, 0xC0, 0xE0, 0xF0};
        s.push_back(static_cast<char>(lead[extra] | (cp >> (6 * extra))));

        for (int b = extra - 1; b >= 0; --b) {
            s.push_back(static_cast<char>(0x80 | ((cp >> (6 * b)) & 0x3F)));
        }
    }

    return s;
}

class Saver {
  public:
    explicit Saver(const Opts& o) : opt_(o) {
        if (o.get("Compression") && !mxIsChar(o.get("Compression"))) {
            unsupported("several codecs (a Compression list)");   // (left to the .m code)
        }

        zip_ = o.str("Compression", "zlib");
        zipsize_ = o.num("CompressArraySize", 300);
        strzip_ = o.num("CompressStringSize", mxGetInf());
        singletcell_ = o.num("SingletCell", 1) != 0;
        singletarray_ = o.num("SingletArray", 0) != 0;
        arraytostruct_ = o.num("ArrayToStruct", 0) != 0;
        keeptype_ = o.num("KeepType", 0) != 0;
        unpackhex_ = o.num("UnpackHex", 1) != 0;
        fv_ = o.num("FormatVersion", 4);
        soarow_ = o.str("SoAFormat", "col") == "row" || o.str("SoAFormat", "col") == "r";
        soathreshold_ = o.num("SoAThreshold", o.num("SoAStringThreshold", 0.5));

        if (o.num("NestArray", 0) != 0 || o.num("Debug", 0) != 0 || o.num("MessagePack", 0) != 0 || o.num("UBJSON", 0) != 0 ||
                !o.str("JSONP", "").empty() || o.num("Append", 0) != 0 || o.str("Endian", "L") != "L" || o.get("FileEndian") ||
                o.get("Encoding") || zip_.compare(0, 6, "blosc2") == 0) {
            unsupported("these options");
        }

        if (!zip_.empty() && !codec::has_method(zip_.c_str())) {
            unsupported("this compression method");
        }

        wo_.compact = !keeptype_;
        wo_.keep_order = false;
        wo_.typed_list_min = 0;
        wo_.soa = fv_ >= 4 ? (soarow_ ? WriteOptions::SoARow : WriteOptions::SoAColumn) : WriteOptions::SoAOff;
        wo_.soa_threshold = soathreshold_;
        wo_.soa_records_only = true;
        eo_.compression = zip_;
        eo_.compress_min = zipsize_ < 0 ? 0 : static_cast<std::uint64_t>(zipsize_);
        eo_.annotate = arraytostruct_;
        eo_.annotate_nd = true;
        eo_.annotate_bool = true;           // (BJData has no typed boolean array: savebj annotates)
        eo_.keep_order = false;
    }

    const WriteOptions& write_options() const {
        return wo_;
    }

    Value any(const mxArray* v, int level, bool nosub = false) {
        const bool named = named_;
        named_ = false;

        if (mxIsCell(v)) {
            return cell(v, level);
        }

        if (mxIsStruct(v)) {
            return strct(v, level);
        }

        if (mxIsChar(v)) {
            return text(v);
        }

        if (mxIsSparse(v)) {
            return singlet(sparse(v), level);
        }

        if (mxIsNumeric(v) || mxIsLogical(v)) {
            // jdataencode.m pre-encodes complex and N-D arrays into structs, which SingletArray
            // wraps; compression and ArrayToStruct are annotations mat2ubjson writes in place
            const Value m = mat(v, nosub, named);
            const bool preencoded = mxIsComplex(v) || mxGetNumberOfDimensions(v) > 2;
            return m.is_object() && preencoded ? singlet(m, level) : m;
        }

        unsupported(std::string("values of class ") + mxGetClassName(v));
    }

    /** @brief An annotation is a struct to savebj.m (jdataencode made it one): SingletArray wraps
     *  it in a list below the root */
    Value singlet(const Value& v, int level) const {
        if (!singletarray_ || level <= 0) {
            return v;
        }

        std::vector<Value> one(1, v);
        return Value::array(std::move(one));
    }

    /** @brief A field name as savebj writes it: decodevarname of it (x0x.._ back to characters) */
    std::string key(const char* f) {
        const std::string n(f);

        if (!unpackhex_ || n.find("0x") == std::string::npos) {   // (x0x.._ and Octave's _0x.._)
            return n;
        }

        std::map<std::string, std::string>::const_iterator hit = keys_.find(n);

        if (hit != keys_.end()) {
            return hit->second;
        }

        mxArray* in = mxCreateString(f);
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 1, &in, "decodevarname");
        const std::size_t len = mxGetNumberOfElements(out);
        const std::string r = utf8_of(mxGetChars(out), len);
        mxDestroyArray(in);
        mxDestroyArray(out);
        keys_[n] = r;
        return r;
    }

  private:
    const Opts& opt_;
    std::string zip_;
    double zipsize_ = 300, strzip_ = 0, fv_ = 4, soathreshold_ = 0.5;
    bool singletcell_ = true, singletarray_ = false, arraytostruct_ = false, keeptype_ = false, unpackhex_ = true, soarow_ = false;
    bool named_ = false;                     // the next any() is a struct member's value
    WriteOptions wo_;
    EncodeOptions eo_;
    std::map<std::string, std::string> keys_;

    static std::vector<std::uint64_t> dims_of(const mxArray* v) {
        const mwSize nd = mxGetNumberOfDimensions(v);
        const mwSize* d = mxGetDimensions(v);
        return std::vector<std::uint64_t>(d, d + nd);
    }

    /** @brief A numeric or logical array's elements as an NDArray (column-major; complex interleaved) */
    static NDArray ndarray_of(const mxArray* v) {
        DType t = dtype_of(mxGetClassID(v));
        const bool cpx = mxIsComplex(v);
        NDArray a = NDArray::make(t, dims_of(v), Order::ColMajor, cpx);
        const std::size_t n = mxGetNumberOfElements(v), es = dtype_size(t);

        if (t == DType::Bool) {
            const mxLogical* l = mxGetLogicals(v);

            for (std::size_t k = 0; k < n; ++k) {
                a.mutable_bytes()[k] = l[k] ? 1 : 0;
            }
        } else if (cpx) {
            nd::join_complex(static_cast<const std::uint8_t*>(mxGetData(v)), static_cast<const std::uint8_t*>(mxGetImagData(v)), a.mutable_bytes(), n, es);
        } else if (n) {
            std::memcpy(a.mutable_bytes(), mxGetData(v), n * es);
        }

        return a;
    }

    Value mat(const mxArray* v, bool nosub, bool named = false) {
        const std::size_t n = mxGetNumberOfElements(v);
        const std::vector<std::uint64_t> d = dims_of(v);
        const bool cpx = mxIsComplex(v);
        // (a logical array is annotated: BJData has no typed array of booleans)
        const bool annotate = !nosub && ((d.size() > 2 && n > 0) || cpx || arraytostruct_ || (mxIsLogical(v) && n > 1) ||
                                         (!zip_.empty() && static_cast<double>(n) > zipsize_));

        if (n == 0) {
            if (!annotate || named) {
                return Value();              // 'Z'
            }

            // mat2ubjson's header without a name: the type and size, then _ArrayData_ Z
            Members mm;
            mm.push_back(std::make_pair(std::string("_ArrayType_"), Value(std::string(mxGetClassName(v)))));
            NDArray sz = NDArray::make(DType::UInt64, std::vector<std::uint64_t>(1, d.size()));

            for (std::size_t k = 0; k < d.size(); ++k) {
                sz.mutable_data<std::uint64_t>()[k] = d[k];
            }

            mm.push_back(std::make_pair(std::string("_ArraySize_"), Value(sz)));
            mm.push_back(std::make_pair(std::string("_ArrayData_"), Value()));
            return Value::object(std::move(mm));
        }

        NDArray a = ndarray_of(v);

        if (annotate) {
            return jdata_encode(Value(a), eo_);
        }

        if (a.dtype == DType::Bool) {
            if (n == 1) {
                return Value(a.bytes()[0] != 0);
            }

            a.dtype = DType::UInt8;          // (nosub: savebj writes the bytes)
        }

        if (n == 1) {
            Value x = element(a);

            // savebj.m wraps a single number only on its floating-point path: a whole number
            // (without KeepType) is written as an integer, unwrapped
            const double xv = dtype_is_float(a.dtype) ? a.get(0) : 0.0;
            const bool whole = std::isfinite(xv) && xv == std::floor(xv);

            if (singletarray_ && dtype_is_float(a.dtype) && (keeptype_ || !whole)) {
                std::vector<Value> one(1, x);
                return Value::array(std::move(one));
            }

            return x;
        }

        if (d.size() == 2 && d[0] == 1) {
            a.dims.assign(1, d[1]);          // a row: [$t#n
        }

        return Value(a);
    }

    static Value element(const NDArray& a) {
        if (dtype_is_signed(a.dtype)) {
            std::int64_t i = 0;
            std::memcpy(&i, a.bytes(), dtype_size(a.dtype));
            const int bits = static_cast<int>(dtype_size(a.dtype)) * 8;

            if (bits < 64 && ((i >> (bits - 1)) & 1)) {
                i |= ~std::uint64_t(0) << bits;
            }

            return Value::integer(i, a.dtype);
        }

        if (dtype_is_integer(a.dtype)) {
            std::uint64_t u = 0;
            std::memcpy(&u, a.bytes(), dtype_size(a.dtype));
            return Value::uinteger(u, a.dtype);
        }

        return Value::number(a.dtype, a.get(0));
    }

    Value text(const mxArray* v) {
        const std::size_t n = mxGetNumberOfElements(v);

        if (static_cast<double>(n) >= strzip_) {
            unsupported("compressed strings");
        }

        const std::size_t rows = mxGetM(v);
        const mxChar* c = mxGetChars(v);

        if (n == 0 || rows <= 1) {
            return Value(utf8_of(c, n));
        }

        // a char matrix: one string per row
        const std::size_t cols = n / rows;
        std::vector<Value> items;

        for (std::size_t r = 0; r < rows; ++r) {
            items.push_back(Value(utf8_of(c + r, cols, rows)));
        }

        return Value::array(std::move(items));
    }

    /** @brief The pre-processed sparse array: [i; j; values] (vectors one index row), 1-based */
    Value sparse(const mxArray* v) {
        const std::size_t m = mxGetM(v), nc = mxGetN(v);
        const mwIndex* ir = mxGetIr(v);
        const mwIndex* jc = mxGetJc(v);
        const std::size_t nnz = jc[nc];
        const bool cpx = mxIsComplex(v), logical = mxIsLogical(v);
        const bool colvec = nc == 1, rowvec = m == 1 && nc != 1;
        const std::size_t R = (colvec || rowvec ? 1 : 2) + (cpx ? 2 : 1);
        std::vector<double> rows(R * nnz);
        std::size_t k = 0;

        for (std::size_t j = 0; j < nc; ++j) {
            for (mwIndex p = jc[j]; p < jc[j + 1]; ++p, ++k) {
                std::size_t r = 0;

                if (!rowvec) {
                    rows[r++ * nnz + k] = static_cast<double>(ir[p] + 1);
                }

                if (!colvec) {
                    rows[r++ * nnz + k] = static_cast<double>(j + 1);
                }

                rows[r++ * nnz + k] = logical ? (mxGetLogicals(v)[p] ? 1.0 : 0.0) : mxGetPr(v)[p];

                if (cpx) {
                    rows[r * nnz + k] = mxGetPi(v)[p];
                }
            }
        }

        Members mm;
        mm.push_back(std::make_pair(std::string("_ArrayType_"), Value(std::string(logical ? "logical" : "double"))));
        NDArray sz = NDArray::make(DType::UInt64, std::vector<std::uint64_t>(1, 2));
        sz.mutable_data<std::uint64_t>()[0] = m;
        sz.mutable_data<std::uint64_t>()[1] = nc;
        mm.push_back(std::make_pair(std::string("_ArraySize_"), Value(sz)));

        if (cpx) {
            mm.push_back(std::make_pair(std::string("_ArrayIsComplex_"), Value(true)));
        }

        mm.push_back(std::make_pair(std::string("_ArrayIsSparse_"), Value(true)));

        if (nnz == 0) {
            mm.push_back(std::make_pair(std::string("_ArrayData_"), Value()));
            return Value::object(std::move(mm));
        }

        NDArray data = NDArray::make(DType::Double, {R, nnz});
        std::memcpy(data.mutable_bytes(), rows.data(), rows.size() * 8);

        if (!zip_.empty() && static_cast<double>(m) * static_cast<double>(nc) > zipsize_) {
            NDArray zs = NDArray::make(DType::UInt64, std::vector<std::uint64_t>(1, 2));
            zs.mutable_data<std::uint64_t>()[0] = R;
            zs.mutable_data<std::uint64_t>()[1] = nnz;
            const codec::Bytes z = codec::compress(zip_.c_str(), data.bytes(), data.nbytes());
            NDArray zb = NDArray::make(DType::UInt8, std::vector<std::uint64_t>(1, z.size()));

            if (!z.empty()) {
                std::memcpy(zb.mutable_bytes(), z.data(), z.size());
            }

            mm.push_back(std::make_pair(std::string("_ArrayZipSize_"), Value(zs)));
            mm.push_back(std::make_pair(std::string("_ArrayZipType_"), Value(zip_)));
            mm.push_back(std::make_pair(std::string("_ArrayZipData_"), Value(zb)));
        } else {
            mm.push_back(std::make_pair(std::string("_ArrayData_"), Value(data)));
        }

        return Value::object(std::move(mm));
    }

    /** @brief cell2ubjson: rows of a 2-D cell (more dims flattened into columns), columns wrapped */
    Value cell(const mxArray* v, int level) {
        std::vector<std::uint64_t> d = dims_of(v);
        const std::size_t len = mxGetNumberOfElements(v);

        if (len == 0) {
            return Value();
        }

        // the element order: non-vectors are permuted (dims reversed), then 2-D (rows x rest)
        const bool vec = d.size() == 2 && (d[0] == 1 || d[1] == 1);
        std::vector<std::size_t> order(len);

        for (std::size_t k = 0; k < len; ++k) {
            order[k] = k;
        }

        if (!vec) {
            std::vector<std::uint64_t> perm(len);
            nd::colmajor_to_rowmajor(reinterpret_cast<const std::uint8_t*>(std::vector<std::uint64_t>(order.begin(), order.end()).data()),
                                     reinterpret_cast<std::uint8_t*>(perm.data()), d, 8);
            order.assign(perm.begin(), perm.end());
            std::reverse(d.begin(), d.end());
        }

        const std::size_t R = static_cast<std::size_t>(d[0]), C = len / std::max<std::size_t>(R, 1);

        if (len == 1 && !singletcell_) {
            return any(mxGetCell(v, 0), level);
        }

        std::vector<Value> out;

        for (std::size_t j = 0; j < C; ++j) {
            std::vector<Value> col;

            for (std::size_t i = 0; i < R; ++i) {
                col.push_back(any(mxGetCell(v, static_cast<mwIndex>(order[i + j * R])), level + 1));
            }

            if (R > 1) {
                out.push_back(Value::array(std::move(col)));
            } else {
                out.insert(out.end(), col.begin(), col.end());
            }
        }

        return Value::array(std::move(out));
    }

    Value object(const mxArray* v, std::size_t e, int level) {
        const int nf = mxGetNumberOfFields(v);
        Members m;
        bool nosub = false;

        for (int f = 0; f < nf; ++f) {
            const std::string k = key(mxGetFieldNameByNumber(v, f));
            nosub = nosub || k == "_ArrayType_";
        }

        for (int f = 0; f < nf; ++f) {
            const mxArray* x = mxGetFieldByNumber(v, static_cast<mwIndex>(e), f);
            named_ = true;                   // a member: mat2ubjson writes its empty value as Z
            m.push_back(std::make_pair(key(mxGetFieldNameByNumber(v, f)), x ? any(x, level + 1, nosub) : Value()));
            named_ = false;
        }

        return Value::object(std::move(m));
    }

    Value strct(const mxArray* v, int level) {
        const std::size_t len = mxGetNumberOfElements(v);
        const std::vector<std::uint64_t> d = dims_of(v);

        if (len == 0) {
            return Value::array();          // an empty struct array: [], as savebj.m (and savejson) write it
        }

        if (fv_ >= 4 && len > 1) {
            // records for a structure-of-arrays: row-major over the dims of a 2-D (or more) array
            bool isnd = d.size() >= 2;

            for (std::size_t k = 0; k < d.size() && isnd; ++k) {
                isnd = d[k] > 1;
            }

            // savebj.m decides on the raw values: before SingletArray wraps them, and before
            // compression or ArrayToStruct annotate them (those apply only when it lists them).
            // A field that is an annotation anyway (complex, N-D) rules SoA out.
            const bool saved = singletarray_, savedats = arraytostruct_;
            std::string savedzip;
            savedzip.swap(zip_);
            singletarray_ = false;
            arraytostruct_ = false;
            Value recs;

            try {
                recs = records(v, d, isnd, level);
            } catch (...) {
                singletarray_ = saved;
                arraytostruct_ = savedats;
                zip_.swap(savedzip);
                throw;
            }

            singletarray_ = saved;
            arraytostruct_ = savedats;
            zip_.swap(savedzip);

            if (!annotated_fields(recs) && bjdata_soa_eligible(recs, wo_)) {
                return recs;
            }
        }

        // struct2ubjson: the elements by columns of a 2-D view, each column wrapped when it has rows
        std::size_t R = static_cast<std::size_t>(d[0]);

        if (d.size() > 2) {
            std::size_t rest = 1;

            for (std::size_t k = 2; k < d.size(); ++k) {
                rest *= static_cast<std::size_t>(d[k]);
            }

            (void)rest;
        }

        const std::size_t C = len / std::max<std::size_t>(R, 1);
        const bool forcearray = len > 1 || (singletarray_ && level > 0);
        std::vector<Value> out;

        for (std::size_t j = 0; j < C; ++j) {
            std::vector<Value> col;

            for (std::size_t i = 0; i < R; ++i) {
                col.push_back(object(v, i + j * R, level + (R > 1 ? 1 : 0) + 1 + (forcearray ? 1 : 0)));
            }

            if (R > 1) {
                out.push_back(Value::array(std::move(col)));
            } else {
                out.insert(out.end(), col.begin(), col.end());
            }
        }

        if (!forcearray) {
            return out[0];
        }

        return Value::array(std::move(out));
    }

    /** @brief Whether some record holds an annotation (an object with _ArrayType_ or _ArrayIsSparse_) */
    static bool annotated_fields(const Value& v) {
        if (v.is_array()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                if (annotated_fields(v.array_items()[k])) {
                    return true;
                }
            }

            return false;
        }

        if (v.is_object()) {
            for (std::size_t k = 0; k < v.size(); ++k) {
                const Value& x = v.members()[k].second;

                if (x.is_object() && (x.find("_ArrayType_") || x.find("_ArrayIsSparse_"))) {
                    return true;
                }

                if (annotated_fields(x)) {
                    return true;
                }
            }
        }

        return false;
    }

    Value records(const mxArray* v, const std::vector<std::uint64_t>& d, bool isnd, int level) {
        const std::size_t len = mxGetNumberOfElements(v);

        if (!isnd) {
            std::vector<Value> recs;

            for (std::size_t e = 0; e < len; ++e) {
                recs.push_back(object(v, e, level + 1));
            }

            Value r = Value::array(std::move(recs));
            r.set_records(true);
            return r;
        }

        // nested row-major lists of the records
        std::vector<std::uint64_t> idx(len), perm(len);

        for (std::size_t k = 0; k < len; ++k) {
            idx[k] = k;
        }

        nd::colmajor_to_rowmajor(reinterpret_cast<const std::uint8_t*>(idx.data()), reinterpret_cast<std::uint8_t*>(perm.data()), d, 8);
        std::size_t at = 0;
        Value r = nest(v, d, 0, perm, at, level);
        r.set_records(true);
        return r;
    }

    Value nest(const mxArray* v, const std::vector<std::uint64_t>& d, std::size_t k, const std::vector<std::uint64_t>& perm, std::size_t& at, int level) {
        std::vector<Value> items;

        for (std::uint64_t i = 0; i < d[k]; ++i) {
            if (k + 1 == d.size()) {
                items.push_back(object(v, static_cast<std::size_t>(perm[at++]), level + 1));
            } else {
                items.push_back(nest(v, d, k + 1, perm, at, level));
            }
        }

        return Value::array(std::move(items));
    }
};

void save_binary(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[], const Opts& o) {
    if (nrhs < 3) {
        usage("jdai:usage", "jdai.savebj(rootname, obj, opt)");
    }

    char* rn = mxIsChar(prhs[1]) ? mxArrayToString(prhs[1]) : nullptr;
    std::string root(rn ? rn : "");
    mxFree(rn);
    const mxArray* obj = prhs[2];

    if (o.num("PreEncode", 1) == 0 && false) {
        unsupported("PreEncode 0");
    }

    const bool plain = mxIsNumeric(obj) || mxIsLogical(obj) || mxIsChar(obj) || mxIsStruct(obj) || mxIsCell(obj);
    const bool forceroot = o.num("ForceRootName", 0) != 0;

    if (!plain) {
        unsupported(std::string("values of class ") + mxGetClassName(obj));
    }

    if (root.empty() && forceroot) {
        if (mxIsStruct(obj) || mxIsCell(obj)) {
            root = "root";
        } else {
            unsupported("ForceRootName without a name");   // savebj.m names it after the variable
        }
    }

    Saver sv(o);
    Value v = sv.any(obj, root.empty() ? 0 : 1);

    if (!root.empty()) {
        Members m;
        m.push_back(std::make_pair(sv.key(root.c_str()), v));
        v = Value::object(std::move(m));
    }

    const std::string bytes = dump_bjdata(v, sv.write_options());
    const std::string filename = o.str("FileName", "");

    if (!filename.empty()) {
        write_file(filename, bytes);
    }

    if (nlhs > 0 || filename.empty()) {
        plhs[0] = byte_chars(bytes.data(), bytes.size(), false);
    }
}

// ----------------------------------------------------------------------
// savejson: mxArrays to JSON text, as savejson.m writes it (after jdataencode.m pre-encodes)
// ----------------------------------------------------------------------

/** @brief A printf format of one conversion, as savejson's FloatFormat/IntFormat */
struct NumFormat {
    std::string fmt;                        // the whole format, for snprintf
    std::string llfmt;                      // %d/%i as %lld/%lli, for the long long it is given
    std::string pre, post, flags;           // around the conversion; its flags and width
    char conv = 'g';

    explicit NumFormat(const std::string& f = "%.16g") : fmt(f) {
        std::size_t at = std::string::npos;

        for (std::size_t k = 0; k < f.size(); ++k) {
            if (f[k] != '%') {
                continue;
            }

            if (k + 1 < f.size() && f[k + 1] == '%') {
                ++k;
                continue;
            }

            if (at != std::string::npos) {
                unsupported("number formats with more than one conversion");
            }

            at = k;
        }

        if (at == std::string::npos) {
            unsupported("number formats without a conversion");
        }

        std::size_t e = at + 1;

        while (e < f.size() && std::strchr("-+ #0123456789.", f[e])) {
            ++e;
        }

        if (e >= f.size() || !std::strchr("fFeEgGdi", f[e])) {
            unsupported("this number format");
        }

        conv = f[e];
        llfmt = f.substr(0, e) + "ll" + f.substr(e);
        pre = f.substr(0, at);
        post = f.substr(e + 1);

        for (std::size_t k = at + 1; k < e && f[k] != '.'; ++k) {
            flags.push_back(f[k]);
        }

        if (pre.find('%') != std::string::npos || post.find('%') != std::string::npos ||
                pre.find('\\') != std::string::npos || post.find('\\') != std::string::npos) {
            unsupported("number formats with %% or escapes");
        }
    }

    void put(std::string& out, double v) const {
        char buf[512];
        int n;

        if (!std::isfinite(v)) {
            // sprintf prints NaN/Inf as words (the field width kept)
            if (flags.find_first_of("+ ") != std::string::npos) {
                unsupported("signed number formats with Inf or NaN");
            }

            std::string w = "%";

            for (std::size_t k = 0; k < flags.size(); ++k) {
                if (flags[k] == '-' || (flags[k] >= '1' && flags[k] <= '9') || (flags[k] == '0' && !w.empty() && w.size() > 1)) {
                    w.push_back(flags[k]);
                }
            }

            w.push_back('s');
            const char* word = std::isnan(v) ? "NaN" : v > 0 ? "Inf" : "-Inf";
            out += pre;
            n = std::snprintf(buf, sizeof(buf), w.c_str(), word);
            out.append(buf, static_cast<std::size_t>(std::max(n, 0)));
            out += post;
            return;
        }

        if (conv == 'd' || conv == 'i') {
            if (v != std::floor(v) || std::fabs(v) >= 9007199254740992.0) {
                unsupported("%d formats of fractions");
            }

            n = std::snprintf(buf, sizeof(buf), llfmt.c_str(), static_cast<long long>(v));
        } else {
            n = std::snprintf(buf, sizeof(buf), fmt.c_str(), v);
        }

        if (n < 0 || n >= static_cast<int>(sizeof(buf))) {
            unsupported("very wide number formats");
        }

        out.append(buf, static_cast<std::size_t>(n));
    }
};

/** @brief A 2-D numeric matrix to print (column-major), borrowed from an mxArray or owned */
struct Num {
    std::size_t rows = 0, cols = 0;
    bool isint = false, islogical = false;
    mxClassID cls = mxDOUBLE_CLASS;
    const void* data = nullptr;
    std::vector<double> own;

    std::size_t numel() const {
        return rows * cols;
    }

    double at(std::size_t k) const {
        if (data == nullptr) {
            return own[k];
        }

        switch (cls) {
            case mxDOUBLE_CLASS:
                return static_cast<const double*>(data)[k];

            case mxSINGLE_CLASS:
                return static_cast<const float*>(data)[k];

            case mxLOGICAL_CLASS:
                return static_cast<const mxLogical*>(data)[k] ? 1.0 : 0.0;

            case mxINT8_CLASS:
                return static_cast<const std::int8_t*>(data)[k];

            case mxUINT8_CLASS:
                return static_cast<const std::uint8_t*>(data)[k];

            case mxINT16_CLASS:
                return static_cast<const std::int16_t*>(data)[k];

            case mxUINT16_CLASS:
                return static_cast<const std::uint16_t*>(data)[k];

            case mxINT32_CLASS:
                return static_cast<const std::int32_t*>(data)[k];

            case mxUINT32_CLASS:
                return static_cast<const std::uint32_t*>(data)[k];

            case mxINT64_CLASS:                 // (beyond 2^53: printed by exact())
                return static_cast<double>(static_cast<const std::int64_t*>(data)[k]);

            case mxUINT64_CLASS:
                return static_cast<double>(static_cast<const std::uint64_t*>(data)[k]);

            default:
                unsupported("this numeric class");
        }
    }

    /** @brief A 64-bit integer beyond 2^53 in decimal, exactly (as savejson.m prints it); false otherwise */
    bool exact(std::size_t k, std::string& s) const {
        if (data == nullptr || (cls != mxINT64_CLASS && cls != mxUINT64_CLASS)) {
            return false;
        }

        char buf[32];

        if (cls == mxINT64_CLASS) {
            const long long x = static_cast<const std::int64_t*>(data)[k];

            if (x <= 9007199254740992LL && x >= -9007199254740992LL) {
                return false;
            }

            std::snprintf(buf, sizeof(buf), "%lld", x);
        } else {
            const unsigned long long x = static_cast<const std::uint64_t*>(data)[k];

            if (x <= 9007199254740992ULL) {
                return false;
            }

            std::snprintf(buf, sizeof(buf), "%llu", x);
        }

        s = buf;
        return true;
    }

    static Num owned(std::size_t r, std::size_t c, std::vector<double>&& v, bool isint = false) {
        Num m;
        m.rows = r;
        m.cols = c;
        m.isint = isint;
        m.own.swap(v);
        return m;
    }
};

bool is_int_class(mxClassID c) {
    return c == mxINT8_CLASS || c == mxUINT8_CLASS || c == mxINT16_CLASS || c == mxUINT16_CLASS || c == mxINT32_CLASS ||
           c == mxUINT32_CLASS || c == mxINT64_CLASS || c == mxUINT64_CLASS;
}

std::size_t class_bytes(mxClassID c) {
    switch (c) {
        case mxDOUBLE_CLASS:
        case mxINT64_CLASS:
        case mxUINT64_CLASS:
            return 8;

        case mxSINGLE_CLASS:
        case mxINT32_CLASS:
        case mxUINT32_CLASS:
            return 4;

        case mxINT16_CLASS:
        case mxUINT16_CLASS:
            return 2;

        default:
            return 1;
    }
}

/** @brief A text as MATLAB holds it: UTF-16 code units in MATLAB, the bytes in Octave */
mxArray* text_chars(const std::string& s) {
    if (octave()) {
        return byte_chars(s.data(), s.size(), false);
    }

    std::vector<mxChar> u;
    u.reserve(s.size());

    for (std::size_t k = 0; k < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[k]);
        std::uint32_t cp = c;
        int extra = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;

        if (extra < 0 || k + static_cast<std::size_t>(extra) >= s.size() + (extra ? 0 : 1)) {
            extra = 0;
        } else if (extra) {
            cp = c & (0x3F >> extra);

            for (int b = 1; b <= extra; ++b) {
                cp = (cp << 6) | (static_cast<unsigned char>(s[k + static_cast<std::size_t>(b)]) & 0x3F);
            }
        }

        if (cp >= 0x10000) {
            cp -= 0x10000;
            u.push_back(static_cast<mxChar>(0xD800 + (cp >> 10)));
            u.push_back(static_cast<mxChar>(0xDC00 + (cp & 0x3FF)));
        } else {
            u.push_back(static_cast<mxChar>(cp));
        }

        k += 1 + static_cast<std::size_t>(extra);
    }

    const mwSize dims[2] = {1, static_cast<mwSize>(u.size())};
    mxArray* a = mxCreateCharArray(2, dims);

    if (!u.empty()) {
        std::memcpy(mxGetChars(a), u.data(), u.size() * sizeof(mxChar));
    }

    return a;
}

/** @brief A member name, or none (an empty name, from x0x0_, is still a name) */
struct Name {
    bool has = false;
    std::string s;

    Name() {}
    explicit Name(const std::string& x) : has(true), s(x) {}
};

class JsonSaver {
  public:
    explicit JsonSaver(const Opts& o) : opt_(o) {
        if (o.get("Compression") && !mxIsChar(o.get("Compression"))) {
            unsupported("several codecs (a Compression list)");   // (left to the .m code)
        }

        zip_ = o.str("Compression", "zlib");
        zipsize_ = o.num("CompressArraySize", 300);
        compact_ = o.num("Compact", 0) == 1;
        singletcell_ = o.num("SingletCell", 1) != 0;
        singletarray_ = o.num("SingletArray", 0) == 1;
        fv_ = o.num("FormatVersion", 3);
        intfmt_ = NumFormat(o.str("IntFormat", "%.0f"));
        floatfmt_ = NumFormat(o.str("FloatFormat", "%.16g"));
        unpackhex_ = o.num("UnpackHex", 1) != 0;
        arraytostruct_ = o.num("ArrayToStruct", 0) != 0;
        parselogical_ = o.num("ParseLogical", 0) == 1;
        arrayindent_ = o.num("ArrayIndent", 1) == 1;
        emptynull_ = o.num("EmptyArrayAsNull", 0) != 0;
        inf_ = o.str("Inf", "\"$1_Inf_\"");
        nan_ = o.str("NaN", "\"_NaN_\"");

        const double strzip = o.num("CompressStringSize", mxGetInf());

        if (o.num("NestArray", 0) != 0 || o.num("BuiltinJSON", 0) != 0 || o.num("PreEncode", 1) == 0 || fv_ <= 1.9 ||
                (!zip_.empty() && std::isfinite(strzip)) || o.get("whitespaces_") || o.get("Base64") || o.get("UseArrayZipSize") ||
                o.num("UseArrayShape", 0) != 0 || o.num("AnnotateArray", 0) != 0 || o.get("Prefix") || o.get("ArrayChunks") ||
                !o.str("Encoding", "").empty() || (!octave() && o.num("UTF8", 1) == 0)) {
            unsupported("these options");
        }

        static const char* methods[] = {"zlib", "gzip", "lzma", "lzip", "lz4", "lz4hc", "zstd", "labelac", "slabelac"};
        bool known = zip_.empty();

        for (std::size_t k = 0; k < sizeof(methods) / sizeof(methods[0]) && !known; ++k) {
            known = zip_ == methods[k];
        }

        if (!known || (!zip_.empty() && !codec::has_method(zip_.c_str()))) {
            unsupported("this compression method");
        }

        tab_ = compact_ ? "" : "\t";
        nl_ = compact_ ? "" : "\n";
        sep_ = compact_ ? "," : ",\n";
    }

    std::string run(const std::string& root, const mxArray* obj) {
        const bool plain = mxIsNumeric(obj) || mxIsLogical(obj) || mxIsChar(obj) || mxIsStruct(obj) || mxIsCell(obj);
        const bool forceroot = opt_.num("ForceRootName", 0) != 0;

        if (!plain) {
            unsupported(std::string("values of class ") + mxGetClassName(obj));
        }

        std::string name = root;
        const bool rootisarray = name.empty() && !forceroot;

        if (!rootisarray && name.empty()) {
            if (mxIsStruct(obj) || mxIsCell(obj)) {
                name = "root";
            } else {
                unsupported("ForceRootName without a name");
            }
        }

        std::string out;
        out.reserve(4096);

        if (rootisarray) {
            any(out, Name(), obj, 0, false);
            out += nl_;
        } else {
            out += "{";
            out += nl_;
            any(out, Name(key(name.c_str())), obj, 1, false);
            out += nl_;
            out += "}\n";
        }

        const std::string jsonp = opt_.str("JSONP", "");

        if (!jsonp.empty()) {
            out = jsonp + "(" + out + ");" + nl_;
        }

        return out;
    }

  private:
    const Opts& opt_;
    std::string zip_, tab_, nl_, sep_, inf_, nan_;
    double zipsize_ = 300, fv_ = 3;
    bool compact_ = false, singletcell_ = true, singletarray_ = false, unpackhex_ = true, arraytostruct_ = false;
    bool parselogical_ = false, arrayindent_ = true, emptynull_ = false;
    NumFormat intfmt_, floatfmt_;
    std::map<std::string, std::string> keys_;

    void pad(std::string& out, int level) const {
        for (int k = 0; k < level; ++k) {
            out += tab_;
        }
    }

    void named(std::string& out, const std::string& name) const {
        out += '"';
        out += name;
        out += "\":";
    }

    /** @brief decodevarname of a field name (x0x.._ back to characters), cached */
    std::string key(const char* f) {
        const std::string n(f);

        if (!unpackhex_ || n.find("0x") == std::string::npos) {   // (x0x.._ and Octave's _0x.._)
            return n;
        }

        std::map<std::string, std::string>::const_iterator hit = keys_.find(n);

        if (hit != keys_.end()) {
            return hit->second;
        }

        mxArray* in = mxCreateString(f);
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 1, &in, "decodevarname");
        const std::string r = utf8_of(mxGetChars(out), mxGetNumberOfElements(out));
        mxDestroyArray(in);
        mxDestroyArray(out);
        keys_[n] = r;
        return r;
    }

    static std::vector<std::size_t> dims(const mxArray* v) {
        const mwSize nd = mxGetNumberOfDimensions(v);
        const mwSize* d = mxGetDimensions(v);
        std::vector<std::size_t> r(d, d + nd);
        return r;
    }

    /** @brief obj2json, with jdataencode's pre-encoding of complex, sparse and N-D arrays */
    void any(std::string& out, const Name& name, const mxArray* v, int level, bool nosub) {
        if (v == nullptr) {
            Num e;
            mat(out, name, e, std::vector<std::size_t>(2, 0), level, nosub, "double", false);
            return;
        }

        if (mxIsCell(v)) {
            const std::vector<std::size_t> d = dims(v);

            if (d.size() > 2) {
                unsupported("N-D cell arrays");
            }

            std::vector<const mxArray*> items(mxGetNumberOfElements(v));

            for (std::size_t k = 0; k < items.size(); ++k) {
                items[k] = mxGetCell(v, k);
            }

            cell(out, name, items, d[0], d[1], level, nosub);
            return;
        }

        if (mxIsStruct(v)) {
            strct(out, name, v, level, nosub);
            return;
        }

        if (mxIsChar(v)) {
            str(out, name, v, level);
            return;
        }

        if (!mxIsNumeric(v) && !mxIsLogical(v)) {
            unsupported(std::string("values of class ") + mxGetClassName(v));
        }

        const std::vector<std::size_t> d = dims(v);
        const std::size_t n = mxGetNumberOfElements(v);

        if (n > 0 && (mxIsSparse(v) || mxIsComplex(v) || d.size() > 2)) {
            preencoded(out, name, v, level);
            return;
        }

        Num m;
        m.rows = d[0];
        m.cols = n / std::max<std::size_t>(d[0], 1);
        m.cls = mxGetClassID(v);
        m.isint = is_int_class(m.cls);
        m.islogical = m.cls == mxLOGICAL_CLASS;
        m.data = mxGetData(v);

        if (d.size() > 2) {
            m.rows = 0;
            m.cols = 0;
        }

        mat(out, name, m, d, level, nosub, mxGetClassName(v), mxIsComplex(v));
    }

    // ---- jdataencode's annotations, written as struct2json writes a scalar struct ----

    struct Field {
        std::string name;
        int kind = 0;                       // 0: text, 1: logical scalar, 2: numbers
        std::string text;
        bool flag = false;
        Num num;
    };

    static Field text_field(const char* name, const std::string& t) {
        Field f;
        f.name = name;
        f.text = t;
        return f;
    }

    static Field flag_field(const char* name, bool b) {
        Field f;
        f.name = name;
        f.kind = 1;
        f.flag = b;
        return f;
    }

    static Field num_field(const char* name, Num&& m) {
        Field f;
        f.name = name;
        f.kind = 2;
        f.num = std::move(m);
        return f;
    }

    static Num row_of(const std::vector<std::size_t>& v) {
        std::vector<double> d(v.begin(), v.end());
        return Num::owned(1, d.size(), std::move(d));
    }

    void annotation(std::string& out, const Name& name, std::vector<Field>& fields, int level) {
        const bool forcearray = singletarray_ && level > 0;
        const int p1 = level + (forcearray ? 1 : 0);
        const int inner = level + 1 + (forcearray ? 1 : 0);

        if (forcearray) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            out += '[';
            out += nl_;
        }

        pad(out, p1);

        if (name.has && !forcearray) {
            named(out, name.s);
        }

        out += '{';
        out += nl_;

        for (std::size_t k = 0; k < fields.size(); ++k) {
            const Field& f = fields[k];

            if (f.kind == 0) {
                pad(out, inner);
                named(out, f.name);
                out += '"';

                if (f.name == "_ArrayZipData_") {
                    out += f.text;
                } else {
                    escape(out, f.text);
                }

                out += '"';
            } else if (f.kind == 1) {
                Num b;
                b.rows = b.cols = 1;
                b.islogical = true;
                b.own.assign(1, f.flag ? 1.0 : 0.0);
                mat(out, Name(f.name), b, std::vector<std::size_t>(2, 1), inner, true, "logical", false);
            } else {
                std::vector<std::size_t> d(2);
                d[0] = f.num.rows;
                d[1] = f.num.cols;
                mat(out, Name(f.name), f.num, d, inner, true, "double", false);
            }

            if (k + 1 < fields.size()) {
                out += ',';
            }

            out += nl_;
        }

        pad(out, p1);
        out += '}';

        if (forcearray) {
            out += nl_;
            pad(out, level);
            out += ']';
        }
    }

    /** @brief Compressed, base64: nbytes of es-byte elements (labelac: nx, ny the two fastest
     *  dimensions; 0: one row) */
    std::string zipped(const void* p, std::size_t nbytes, std::size_t es = 1, std::uint64_t nx = 0, std::uint64_t ny = 1) const {
        const std::uint8_t* const b8 = static_cast<const std::uint8_t*>(p);
        const codec::Bytes z = zip_ == "labelac"    ? codec::labelac_compress(b8, nbytes, es, nx ? nx : nbytes / es, ny)
                               : zip_ == "slabelac" ? codec::slabelac_compress(b8, nbytes, es, nx ? nx : nbytes / es, ny)
                               : codec::compress(zip_.c_str(), b8, nbytes);

        if (zip_ == "base64") {
            return std::string(z.begin(), z.end());   // (the codec's output is text: as it is)
        }

        const codec::Bytes b = codec::base64_encode(z.data(), z.size(), 1);
        return std::string(b.begin(), b.end());
    }

    /** @brief jdataencode's mat2jd (Base64 1, UseArrayZipSize 0) of complex, sparse and N-D arrays */
    void preencoded(std::string& out, const Name& name, const mxArray* v, int level) {
        const std::vector<std::size_t> d = dims(v);
        const std::size_t n = mxGetNumberOfElements(v);
        const mxClassID cls = mxGetClassID(v);
        const bool cpx = mxIsComplex(v);
        const bool zip = !zip_.empty() && static_cast<double>(n) > zipsize_;
        std::vector<Field> f;
        f.push_back(text_field("_ArrayType_", mxGetClassName(v)));
        f.push_back(num_field("_ArraySize_", row_of(d)));

        if (cpx) {
            if (is_int_class(cls)) {
                unsupported("complex integers");
            }

            f.push_back(flag_field("_ArrayIsComplex_", true));
        }

        if (mxIsSparse(v)) {
            if (cls != mxDOUBLE_CLASS) {
                unsupported("sparse logical arrays");
            }

            f.push_back(flag_field("_ArrayIsSparse_", true));
            const mwIndex* ir = mxGetIr(v);
            const mwIndex* jc = mxGetJc(v);
            // Octave splits interleaved complex storage on mxGetPi: take it before mxGetPr
            const double* pi = cpx ? mxGetPi(v) : nullptr;
            const double* pr = mxGetPr(v);
            const std::size_t m = d[0], nc = d[1];
            const bool vec = m == 1 || nc == 1;
            std::vector<double> idx, idy, re, im;

            for (std::size_t j = 0; j < nc; ++j) {
                for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                    const double x = pr[k], y = pi ? pi[k] : 0.0;

                    if (x == 0 && y == 0) {
                        continue;           // an explicit zero: find() skips it
                    }

                    idx.push_back(vec ? static_cast<double>(ir[k] + j * m + 1) : static_cast<double>(ir[k] + 1));
                    idy.push_back(static_cast<double>(j + 1));
                    re.push_back(x);
                    im.push_back(y);
                }
            }

            const std::size_t nnz = re.size();
            std::vector<const std::vector<double>*> rows;
            rows.push_back(&idx);

            if (!vec) {
                rows.push_back(&idy);
            }

            rows.push_back(&re);

            if (cpx) {
                rows.push_back(&im);
            }

            const std::size_t R = rows.size();

            if (zip) {
                // the R x nnz pre-processed array, row-major as _ArrayZipSize_ says: each row
                // (indices, then values) after the other
                std::vector<double> inter(R * nnz);

                for (std::size_t r = 0; r < R; ++r) {
                    for (std::size_t k = 0; k < nnz; ++k) {
                        inter[r * nnz + k] = (*rows[r])[k];
                    }
                }

                std::vector<std::size_t> zs(2);
                zs[0] = R;
                zs[1] = nnz;
                f.push_back(text_field("_ArrayZipType_", zip_));
                f.push_back(num_field("_ArrayZipSize_", row_of(zs)));
                f.push_back(text_field("_ArrayZipData_", zipped(inter.data(), inter.size() * 8, 8)));
            } else if (nnz == 0) {
                f.push_back(num_field("_ArrayData_", Num()));
            } else {
                std::vector<double> cm(R * nnz);        // column-major R x nnz

                for (std::size_t k = 0; k < nnz; ++k) {
                    for (std::size_t r = 0; r < R; ++r) {
                        cm[k * R + r] = (*rows[r])[k];
                    }
                }

                f.push_back(num_field("_ArrayData_", Num::owned(R, nnz, std::move(cm))));
            }

            annotation(out, name, f, level);
            return;
        }

        // dense: row-major (permute(item, ndims:-1:1)), logical as uint8
        const std::size_t es = class_bytes(cls);
        std::vector<std::uint64_t> d64(d.begin(), d.end());
        std::vector<std::uint8_t> re(n * es), im;
        nd::colmajor_to_rowmajor(static_cast<const std::uint8_t*>(mxGetData(v)), re.data(), d64, es);

        if (cpx) {
            im.resize(n * es);
            nd::colmajor_to_rowmajor(static_cast<const std::uint8_t*>(mxGetImagData(v)), im.data(), d64, es);
            nd::colmajor_to_rowmajor(static_cast<const std::uint8_t*>(mxGetData(v)), re.data(), d64, es);
        }

        const mxClassID dcls = cls == mxLOGICAL_CLASS ? mxUINT8_CLASS : cls;

        if (zip) {
            std::vector<std::size_t> zs(2);
            zs[0] = cpx ? 2 : 1;
            zs[1] = n;
            std::vector<std::uint8_t> bytes;

            if (cpx) {
                // [2, n] row-major: all real parts, then all imaginary parts
                bytes.resize(2 * n * es);
                std::memcpy(bytes.data(), re.data(), n * es);
                std::memcpy(bytes.data() + n * es, im.data(), n * es);
            } else {
                bytes.swap(re);
            }

            f.push_back(text_field("_ArrayZipType_", zip_));
            f.push_back(num_field("_ArrayZipSize_", row_of(zs)));
            // (labelac: a real array's two last dimensions, row-major)
            const std::uint64_t lnx = cpx ? 0 : d64.back(), lny = cpx || d64.size() < 2 ? 1 : d64[d64.size() - 2];
            f.push_back(text_field("_ArrayZipData_", zipped(bytes.data(), bytes.size(), es, lnx, lny)));
        } else {
            Num tmp;
            tmp.cls = dcls;
            tmp.rows = 1;
            tmp.cols = n;
            tmp.data = re.data();
            std::vector<double> vals(cpx ? 2 * n : n);

            for (std::size_t k = 0; k < n; ++k) {
                vals[cpx ? 2 * k : k] = tmp.at(k);
            }

            if (cpx) {
                tmp.data = im.data();

                for (std::size_t k = 0; k < n; ++k) {
                    vals[2 * k + 1] = tmp.at(k);
                }
            }

            Num data = Num::owned(cpx ? 2 : 1, n, std::move(vals), is_int_class(dcls));

            if (!cpx && (dcls == mxINT64_CLASS || dcls == mxUINT64_CLASS)) {
                data.own.clear();               // (the row-major numbers themselves, printed exactly)
                data.cls = dcls;
                data.data = re.data();
            }

            f.push_back(num_field("_ArrayData_", std::move(data)));
        }

        annotation(out, name, f, level);
    }

    // ---- savejson.m's writers ----

    /** @brief escapejsonstring */
    static void escape(std::string& out, const std::string& s) {
        bool plain = true;

        for (std::size_t k = 0; k < s.size() && plain; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[k]);
            plain = c >= 32 && c <= 126 && c != '"' && c != '\\';
        }

        if (plain) {
            out += s;
            return;
        }

        std::string e;
        e.reserve(s.size() + 8);

        for (std::size_t k = 0; k < s.size(); ++k) {
            const char c = s[k];

            switch (c) {
                case '\\':
                    e += "\\\\";
                    break;

                case '"':
                    e += "\\\"";
                    break;

                case '\b':
                    e += "\\b";
                    break;

                case '\f':
                    e += "\\f";
                    break;

                case '\n':
                    e += "\\n";
                    break;

                case '\r':
                    e += "\\r";
                    break;

                case '\t':
                    e += "\\t";
                    break;

                default:
                    e.push_back(c);
            }
        }

        if (e.size() < 6 || e.find('\\') == std::string::npos) {
            ctrl_escapes(out, e);
            return;
        }

        // a \uXXXX the text spelled out stays an escape: \\uXXXX back to \uXXXX
        std::string r;
        r.reserve(e.size());

        for (std::size_t k = 0; k < e.size(); ++k) {
            if (e[k] == '\\' && k + 6 < e.size() && e[k + 1] == '\\' && e[k + 2] == 'u' && std::isxdigit(static_cast<unsigned char>(e[k + 3])) &&
                    std::isxdigit(static_cast<unsigned char>(e[k + 4])) && std::isxdigit(static_cast<unsigned char>(e[k + 5])) &&
                    std::isxdigit(static_cast<unsigned char>(e[k + 6]))) {
                r += '\\';
                r.append(e, k + 2, 5);
                k += 6;
            } else {
                r.push_back(e[k]);
            }
        }

        ctrl_escapes(out, r);
    }

    /** @brief The other control characters as \u00XX (JSON has no \a or \v, nor raw ones), after
     *  the \uXXXX step, as savejson.m does */
    static void ctrl_escapes(std::string& out, const std::string& e) {
        for (std::size_t k = 0; k < e.size(); ++k) {
            const unsigned char c = static_cast<unsigned char>(e[k]);

            if (c < 32) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(e[k]);
            }
        }
    }

    /** @brief str2json */
    void str(std::string& out, const Name& name, const mxArray* v, int level) {
        const std::vector<std::size_t> d = dims(v);

        if (d.size() > 2 || (d[0] == 0 && d[1] > 0)) {
            unsupported("N-D or 0 x N char arrays");
        }

        const std::size_t R = std::max<std::size_t>(d[0], 1), C = d[0] == 0 ? 0 : d[1];
        const mxChar* c = mxGetChars(v);
        const bool zipdata = name.has && name.s == "_ArrayZipData_";

        if (R == 1) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            out += '"';
            const std::string t = utf8_of(c, C, 1);

            if (zipdata) {
                out += t;
            } else {
                escape(out, t);
            }

            out += '"';
            return;
        }

        pad(out, level);

        if (name.has) {
            named(out, name.s);
        }

        out += '[';
        out += nl_;

        for (std::size_t r = 0; r < R; ++r) {
            pad(out, level + 1);
            out += '"';
            const std::string t = utf8_of(c + r, C, R);

            if (zipdata) {
                out += t;
            } else {
                escape(out, t);
            }

            out += '"';

            if (r + 1 < R) {
                out += sep_;
            }
        }

        out += nl_;
        pad(out, level);
        out += ']';
    }

    /** @brief cell2json over the elements (column-major) of a rows x cols cell */
    void cell(std::string& out, Name name, const std::vector<const mxArray*>& items, std::size_t rows, std::size_t cols, int level, bool nosub) {
        const std::size_t len = rows * cols;
        const std::size_t bracketlevel = singletcell_ ? 0 : 1;
        const bool brackets = len > bracketlevel;

        if (brackets) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
                name = Name();
            }

            out += '[';
            out += nl_;
        } else if (len == 0) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            out += "[]";
            return;
        }

        const int next = level + (rows > 1 ? 1 : 0) + (brackets ? 1 : 0);

        if (rows > 1) {
            // num2cell(item, 2)': each row is a 1 x cols cell
            for (std::size_t r = 0; r < rows; ++r) {
                std::vector<const mxArray*> row(cols);

                for (std::size_t j = 0; j < cols; ++j) {
                    row[j] = items[r + j * rows];
                }

                cell(out, name, row, 1, cols, next, nosub);

                if (r + 1 < rows) {
                    out += ',';
                    out += nl_;
                }
            }
        } else {
            for (std::size_t k = 0; k < len; ++k) {
                any(out, name, items[k], next, nosub);

                if (k + 1 < len) {
                    out += ',';
                    out += nl_;
                }
            }
        }

        if (brackets) {
            out += nl_;
            pad(out, level);
            out += ']';
        }
    }

    static bool annotation_name(const char* f, const char* what) {
        return std::strcmp(f, what) == 0 || (std::strncmp(f, "x0x5F", 5) == 0 && std::strcmp(f + 5, what) == 0);
    }

    /** @brief struct2json */
    void strct(std::string& out, const Name& name, const mxArray* v, int level, bool nosub) {
        std::vector<std::size_t> d = dims(v);
        const std::size_t len = mxGetNumberOfElements(v);

        if (d.size() > 2) {
            std::size_t nonsingle = 0;

            for (std::size_t k = 0; k < d.size(); ++k) {
                nonsingle += d[k] != 1;
            }

            if (nonsingle <= 2) {
                unsupported("N-D struct arrays that squeeze to 2-D");   // savejson.m drops elements
            }

            d.resize(2);
            d[1] = len / std::max<std::size_t>(d[0], 1);
        }

        const std::size_t R = d[0], C = d[1];
        const bool forcearray = len > 1 || (singletarray_ && level > 0);
        const int p1 = level + (R > 1 ? 1 : 0) + (forcearray ? 1 : 0);
        const int nf = mxGetNumberOfFields(v);

        for (int e = 0; e < nf; ++e) {
            if (annotation_name(mxGetFieldNameByNumber(v, e), "_ArrayType_")) {
                nosub = true;
            }
        }

        if (len == 0) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            out += "[]";
            return;
        }

        std::vector<std::string> names(static_cast<std::size_t>(nf));
        std::vector<bool> bytestream(static_cast<std::size_t>(nf));

        for (int e = 0; e < nf; ++e) {
            const char* f = mxGetFieldNameByNumber(v, e);
            names[static_cast<std::size_t>(e)] = key(f);
            bytestream[static_cast<std::size_t>(e)] = annotation_name(f, "_ByteStream_");
        }

        if (forcearray) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            out += '[';
            out += nl_;
        }

        const int inner = level + (R > 1 ? 1 : 0) + 1 + (forcearray ? 1 : 0);

        for (std::size_t j = 0; j < C; ++j) {
            if (R > 1) {
                pad(out, level + 1);
                out += '[';
                out += nl_;
            }

            for (std::size_t i = 0; i < R; ++i) {
                pad(out, p1);

                if (name.has && len == 1 && !forcearray) {
                    named(out, name.s);
                }

                out += '{';
                out += nl_;

                for (int e = 0; e < nf; ++e) {
                    const mxArray* fv = mxGetFieldByNumber(v, i + j * R, e);
                    const Name fname(names[static_cast<std::size_t>(e)]);

                    if ((nosub && fv && mxIsChar(fv)) || bytestream[static_cast<std::size_t>(e)]) {
                        if (!fv || !mxIsChar(fv)) {
                            unsupported("a _ByteStream_ that is not text");
                        }

                        str(out, fname, fv, inner);
                    } else {
                        any(out, fname, fv, inner, nosub);
                    }

                    if (e + 1 < nf) {
                        out += ',';
                    }

                    out += nl_;
                }

                pad(out, p1);
                out += '}';

                if (i + 1 < R) {
                    out += ',';
                    out += nl_;
                }
            }

            if (R > 1) {
                out += nl_;
                pad(out, level + 1);
                out += ']';
            }

            if (j + 1 < C) {
                out += ',';
                out += nl_;
            }
        }

        if (forcearray) {
            out += nl_;
            pad(out, level);
            out += ']';
        }
    }

    static std::string size_text(const std::vector<std::size_t>& d) {
        std::string s = "[";

        for (std::size_t k = 0; k < d.size(); ++k) {
            if (k) {
                s += ',';
            }

            s += std::to_string(static_cast<unsigned long long>(d[k]));
        }

        return s + "]";
    }

    /** @brief mat2json (complex, sparse and N-D values arrive pre-encoded, or empty) */
    void mat(std::string& out, const Name& name, const Num& m, const std::vector<std::size_t>& d, int level, bool nosub,
             const char* cls, bool cpx) {
        const std::size_t n = m.numel();
        bool anyd = false;

        for (std::size_t k = 0; k < d.size(); ++k) {
            anyd = anyd || d[k] > 0;
        }

        const bool annotate = !nosub && (d.size() > 2 || cpx || (n == 0 && anyd) || arraytostruct_ || (!zip_.empty() && static_cast<double>(n) > zipsize_));

        if (!annotate) {
            pad(out, level);

            if (name.has) {
                named(out, name.s);
            }

            matdata(out, m, level + 1);
            return;
        }

        if (cpx && n > 0) {
            unsupported("complex values in mat2json");
        }

        pad(out, level);

        if (name.has) {
            named(out, name.s);
        }

        out += '{';
        out += nl_;
        pad(out, level + 1);
        out += "\"_ArrayType_\":\"";
        out += cls;
        out += "\",";
        out += nl_;
        pad(out, level + 1);
        out += "\"_ArraySize_\":";
        out += size_text(d);
        out += ',';
        out += nl_;

        if (cpx) {
            pad(out, level + 1);
            out += "\"_ArrayIsComplex_\":true";
            out += sep_;
        }

        if (!zip_.empty() && static_cast<double>(n) > zipsize_) {
            // fulldata = item(:)' of the row-major (permuted) item; logical as uint8
            const std::size_t es = m.data ? class_bytes(m.cls) : 8;
            std::vector<std::uint8_t> bytes(n * es);

            if (m.data) {
                std::vector<std::uint64_t> d64(2);
                d64[0] = m.rows;
                d64[1] = m.cols;
                nd::colmajor_to_rowmajor(static_cast<const std::uint8_t*>(m.data), bytes.data(), d64, es);
            } else {
                for (std::size_t r = 0, k = 0; r < m.rows; ++r) {
                    for (std::size_t c = 0; c < m.cols; ++c, ++k) {
                        const double x = m.own[r + c * m.rows];
                        std::memcpy(&bytes[k * 8], &x, 8);
                    }
                }
            }

            std::vector<std::size_t> zs(2);
            zs[0] = 1;
            zs[1] = n;
            pad(out, level + 1);
            out += "\"_ArrayZipSize_\":";
            out += size_text(zs);
            out += sep_;
            pad(out, level + 1);
            out += "\"_ArrayZipType_\":\"";
            out += zip_;
            out += '"';
            out += sep_;
            pad(out, level + 1);
            out += "\"_ArrayZipData_\":\"";
            out += zipped(bytes.data(), bytes.size(), es, m.cols, m.rows);
            out += '"';
            out += nl_;
        } else {
            // _ArrayData_: the row-major values as one row
            Num row;
            row.rows = n ? 1 : 0;
            row.cols = n;
            row.isint = m.isint;
            row.islogical = m.islogical;
            row.own.resize(n);

            for (std::size_t r = 0, k = 0; r < m.rows; ++r) {
                for (std::size_t c = 0; c < m.cols; ++c, ++k) {
                    row.own[k] = m.at(r + c * m.rows);
                }
            }

            std::vector<std::uint64_t> raw;    // (64-bit integers: the numbers themselves, printed exactly)

            if (m.data && (m.cls == mxINT64_CLASS || m.cls == mxUINT64_CLASS)) {
                raw.resize(n);

                for (std::size_t r = 0, k = 0; r < m.rows; ++r) {
                    for (std::size_t c = 0; c < m.cols; ++c, ++k) {
                        raw[k] = static_cast<const std::uint64_t*>(m.data)[r + c * m.rows];
                    }
                }

                row.cls = m.cls;
                row.data = raw.data();
            }

            pad(out, level + 1);
            out += "\"_ArrayData_\":";
            matdata(out, row, level + 2);
            out += nl_;
        }

        pad(out, level);
        out += '}';
    }

    /** @brief matdata2json of a 2-D matrix */
    void matdata(std::string& out, const Num& m, int level) {
        const std::size_t n = m.numel();
        const bool onerow = m.rows == 1;

        if (onerow) {
            --level;
        }

        if (n == 0) {
            out += emptynull_ ? "null" : "[]";
            return;
        }

        const NumFormat& f = m.isint ? intfmt_ : floatfmt_;
        const bool bare = n == 1 && !singletarray_ && level > 0;
        std::string t;
        t.reserve(n * 8 + m.rows * (static_cast<std::size_t>(std::max(level, 0)) + 4));
        bool hasinf = false, hasnan = false;

        for (std::size_t r = 0; r < m.rows; ++r) {
            if (m.rows > 1 && arrayindent_) {
                pad(t, level);
            }

            if (!bare) {
                t += '[';
            }

            for (std::size_t c = 0; c < m.cols; ++c) {
                const double x = m.at(r + c * m.rows);
                hasinf = hasinf || std::isinf(x);
                hasnan = hasnan || std::isnan(x);
                std::string ex;

                if (m.exact(r + c * m.rows, ex)) {
                    t += ex;
                } else {
                    f.put(t, x);
                }

                if (c + 1 < m.cols) {
                    t += ',';
                }
            }

            if (!bare) {
                t += ']';
            }

            if (r + 1 < m.rows) {
                t += ',';
                t += nl_;
            }
        }

        if (m.islogical && (n == 1 || parselogical_)) {
            std::string b;
            b.reserve(t.size() * 4);

            for (std::size_t k = 0; k < t.size(); ++k) {
                b += t[k] == '1' ? "true" : t[k] == '0' ? std::string("false") : std::string(1, t[k]);
            }

            t.swap(b);
        }

        if (!onerow) {
            out += '[';
            out += nl_;
        }

        if (hasinf || hasnan) {
            t = specials(t, hasinf, hasnan);
        }

        out += t;

        if (!onerow) {
            out += nl_;
            pad(out, level - 1);
            out += ']';
        }
    }

    /** @brief regexprep(txt, '([-+]*)Inf', opt.inf) and strrep(txt, 'NaN', opt.nan) */
    std::string specials(const std::string& t, bool hasinf, bool hasnan) const {
        std::string s;

        if (hasinf) {
            s.reserve(t.size() + 16);

            for (std::size_t k = 0; k < t.size();) {
                std::size_t e = k;

                while (e < t.size() && (t[e] == '-' || t[e] == '+')) {
                    ++e;
                }

                if (t.compare(e, 3, "Inf") == 0) {
                    const std::string sign = t.substr(k, e - k);

                    for (std::size_t j = 0; j < inf_.size(); ++j) {
                        if (inf_[j] == '$' && j + 1 < inf_.size() && inf_[j + 1] == '1') {
                            s += sign;
                            ++j;
                        } else {
                            s.push_back(inf_[j]);
                        }
                    }

                    k = e + 3;
                } else if (e > k) {
                    s.append(t, k, e - k);
                    k = e;
                } else {
                    s.push_back(t[k]);
                    ++k;
                }
            }
        } else {
            s = t;
        }

        if (hasnan) {
            std::string r;
            r.reserve(s.size() + 16);

            for (std::size_t k = 0; k < s.size();) {
                if (s.compare(k, 3, "NaN") == 0) {
                    r += nan_;
                    k += 3;
                } else {
                    r.push_back(s[k]);
                    ++k;
                }
            }

            s.swap(r);
        }

        return s;
    }
};

void save_json(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[], const Opts& o) {
    if (nrhs < 3) {
        usage("jdai:usage", "jdai.savejson(rootname, obj, opt)");
    }

    char* rn = mxIsChar(prhs[1]) ? mxArrayToString(prhs[1]) : nullptr;
    std::string root(rn ? rn : "");
    mxFree(rn);
    JsonSaver sv(o);
    const std::string json = sv.run(root, prhs[2]);
    const std::string filename = o.str("FileName", "");

    if (!filename.empty()) {
        FILE* fp = std::fopen(filename.c_str(), o.num("Append", 0) != 0 ? "ab" : "wb");

        if (!fp) {
            throw std::runtime_error("cannot open " + filename + " for writing");
        }

        const std::size_t w = std::fwrite(json.data(), 1, json.size(), fp);
        std::fclose(fp);

        if (w != json.size()) {
            throw std::runtime_error("cannot write " + filename);
        }
    }

    if (nlhs > 0 || filename.empty()) {
        plhs[0] = text_chars(json);
    }
}

// ----------------------------------------------------------------------
// savemsgpack: mxArrays to MessagePack, as savemsgpack.m writes them (savebj's layout: one type
// per array, rows of matrices, zlib for large arrays, PackedArray: 0xc1 typed N-D arrays)
// ----------------------------------------------------------------------

class MsgpackSaver {
  public:
    explicit MsgpackSaver(const Opts& o) : o_(o) {
        packed_ = o.num("PackedArray", 0) == 1;
        keeptype_ = o.num("KeepType", 0) == 1;
        unpackhex_ = o.num("UnpackHex", 1) != 0;
        preencode_ = o.num("PreEncode", 1) == 1;

        if (o.get("Compression") && !mxIsChar(o.get("Compression"))) {
            unsupported("several codecs (a Compression list)");   // (left to the .m code)
        }

        zip_ = o.str("Compression", "zlib");
        zipsize_ = o.num("CompressArraySize", 300);

        // what savemsgpack.m gives to jdataencode for the whole value first: left to it
        if (o.num("UseArrayShape", 0) != 0 || o.num("ArrayToStruct", 0) != 0 || o.num("AnnotateArray", 0) != 0 ||
                o.num("NestArray", 0) != 0 || o.get("ArrayChunks") || o.num("FormatVersion", 4) < 4 ||
                zip_.compare(0, 6, "blosc2") == 0) {
            unsupported("these options");
        }
    }

    ~MsgpackSaver() {
        if (jdopt_) {
            mxDestroyArray(jdopt_);
        }
    }

    std::string out;

    void value(const mxArray* x) {
        const std::size_t n = mxGetNumberOfElements(x);

        if (n == 0 && !mxIsStruct(x) && !mxIsClass(x, "containers.Map")) {
            byte(mxIsChar(x) ? 0xA0 : mxIsCell(x) ? 0x90 : 0xC0);   // '', {} (an empty array), [] (nil)
        } else if (mxIsChar(x)) {
            chars(x);
        } else if (mxIsNumeric(x) || mxIsLogical(x)) {
            const bool real = !mxIsComplex(x), sp = mxIsSparse(x);

            if (n == 1 && real && !sp) {
                scalar(x);
            } else if (!real || sp ||
                       (mxGetNumberOfDimensions(x) > 2 && !packed_ && (zip_.empty() || static_cast<double>(n) <= zipsize_))) {
                encoded(x);
            } else {
                numeric(x);
            }
        } else if (mxIsStruct(x)) {
            structure(x);
        } else if (mxIsCell(x)) {
            cells(x);
        } else if (mxIsClass(x, "containers.Map")) {
            map(x);
        } else if (mxIsClass(x, "string")) {
            mxArray* c = call1("char", x);
            value(c);
            mxDestroyArray(c);
        } else {
            encoded(x);
        }
    }

    void str(const std::string& s) {
        const std::size_t n = s.size();

        if (n < 32) {
            byte(0xA0 + n);
        } else if (n < 256) {
            byte(0xD9);
            byte(n);
        } else {
            header(n, 0, 0xDA, -1);
        }

        out += s;
    }

  private:
    const Opts& o_;
    bool packed_ = false, keeptype_ = false, unpackhex_ = true, preencode_ = true;
    std::string zip_;
    double zipsize_ = 300;
    mxArray* jdopt_ = nullptr;
    std::map<std::string, std::string> names_;

    void byte(std::size_t b) {
        out.push_back(static_cast<char>(b & 0xFF));
    }

    void be(std::uint64_t v, int nb) {
        for (int k = nb - 1; k >= 0; --k) {
            byte(static_cast<std::size_t>((v >> (8 * k)) & 0xFF));
        }
    }

    /** @brief mp_header: n up to maxfix in the fix byte, else the 16- or 32-bit form */
    void header(std::size_t n, unsigned fix, unsigned base16, long maxfix) {
        if (static_cast<long>(n) <= maxfix) {
            byte(fix + n);
        } else if (n < 65536) {
            byte(base16);
            be(n, 2);
        } else {
            byte(base16 + 1);
            be(n, 4);
        }
    }

    static mxArray* call1(const char* fn, const mxArray* x) {
        mxArray* in = const_cast<mxArray*>(x);
        mxArray* r = nullptr;

        if (mexCallMATLAB(1, &r, 1, &in, fn) != 0 || !r) {
            unsupported(std::string("values ") + fn + " refuses");
        }

        return r;
    }

    std::string text(const mxArray* x) {
        return utf8_of(mxGetChars(x), mxGetNumberOfElements(x));
    }

    /** @brief A field name as written (decodevarname when it holds an encoded character) */
    std::string name(const char* f) {
        const std::string n(f);

        if (!unpackhex_ || n.find("0x") == std::string::npos) {
            return n;
        }

        std::map<std::string, std::string>::const_iterator hit = names_.find(n);

        if (hit != names_.end()) {
            return hit->second;
        }

        mxArray* in = mxCreateString(f);
        mxArray* r = call1("decodevarname", in);
        const std::string d = text(r);
        mxDestroyArray(in);
        mxDestroyArray(r);
        names_[n] = d;
        return d;
    }

    // ---- numbers ----

    /** @brief Element k of a real numeric or logical array as a double */
    static double get(const mxArray* x, std::size_t k) {
        const void* d = mxGetData(x);

        switch (mxGetClassID(x)) {
            case mxDOUBLE_CLASS:
                return static_cast<const double*>(d)[k];

            case mxSINGLE_CLASS:
                return static_cast<const float*>(d)[k];

            case mxINT8_CLASS:
                return static_cast<const std::int8_t*>(d)[k];

            case mxUINT8_CLASS:
                return static_cast<const std::uint8_t*>(d)[k];

            case mxINT16_CLASS:
                return static_cast<const std::int16_t*>(d)[k];

            case mxUINT16_CLASS:
                return static_cast<const std::uint16_t*>(d)[k];

            case mxINT32_CLASS:
                return static_cast<const std::int32_t*>(d)[k];

            case mxUINT32_CLASS:
                return static_cast<const std::uint32_t*>(d)[k];

            case mxINT64_CLASS:
                return static_cast<double>(static_cast<const std::int64_t*>(d)[k]);

            case mxUINT64_CLASS:
                return static_cast<double>(static_cast<const std::uint64_t*>(d)[k]);

            case mxLOGICAL_CLASS:
                return static_cast<const mxLogical*>(d)[k] ? 1 : 0;

            default:
                unsupported("values of this class");
        }
    }

    /** @brief The bits of element k cast to type t (MATLAB's cast: integers round and saturate) */
    static std::uint64_t bits(const mxArray* x, std::size_t k, DType t) {
        const mxClassID c = mxGetClassID(x);

        // a 64-bit integer kept as it is (no double in between)
        if ((c == mxINT64_CLASS && t == DType::Int64) || (c == mxUINT64_CLASS && t == DType::UInt64)) {
            std::uint64_t u;
            std::memcpy(&u, static_cast<const std::uint64_t*>(mxGetData(x)) + k, 8);
            return u;
        }

        const double d = get(x, k);

        switch (t) {
            case DType::Double: {
                std::uint64_t u;
                std::memcpy(&u, &d, 8);
                return u;
            }

            case DType::Single: {
                const float f = static_cast<float>(d);
                std::uint32_t u;
                std::memcpy(&u, &f, 4);
                return u;
            }

            case DType::Int8:
            case DType::Int16:
            case DType::Int32:
            case DType::Int64: {
                const int nb = static_cast<int>(dtype_size(t)) * 8;
                const double lo = -std::ldexp(1.0, nb - 1), hi = std::ldexp(1.0, nb - 1) - 1;
                const double r = std::isnan(d) ? 0 : std::max(lo, std::min(hi, std::round(d)));
                const std::int64_t i = r >= 9223372036854775807.0 ? INT64_MAX : static_cast<std::int64_t>(r);
                return static_cast<std::uint64_t>(i) & (nb == 64 ? ~std::uint64_t(0) : ((std::uint64_t(1) << nb) - 1));
            }

            default: {
                const int nb = static_cast<int>(dtype_size(t)) * 8;
                const double hi = std::ldexp(1.0, nb) - 1;
                const double r = std::isnan(d) ? 0 : std::max(0.0, std::min(hi, std::round(d)));
                return r >= 18446744073709551615.0 ? UINT64_MAX : static_cast<std::uint64_t>(r);
            }
        }
    }

    static unsigned marker(DType t) {
        switch (t) {
            case DType::Single:
                return 0xCA;

            case DType::Double:
                return 0xCB;

            case DType::UInt8:
                return 0xCC;

            case DType::UInt16:
                return 0xCD;

            case DType::UInt32:
                return 0xCE;

            case DType::UInt64:
                return 0xCF;

            case DType::Int8:
                return 0xD0;

            case DType::Int16:
                return 0xD1;

            case DType::Int32:
                return 0xD2;

            default:
                return 0xD3;
        }
    }

    static DType class_type(const mxArray* x) {
        switch (mxGetClassID(x)) {
            case mxSINGLE_CLASS:
                return DType::Single;

            case mxINT8_CLASS:
                return DType::Int8;

            case mxUINT8_CLASS:
            case mxLOGICAL_CLASS:
                return DType::UInt8;

            case mxINT16_CLASS:
                return DType::Int16;

            case mxUINT16_CLASS:
                return DType::UInt16;

            case mxINT32_CLASS:
                return DType::Int32;

            case mxUINT32_CLASS:
                return DType::UInt32;

            case mxINT64_CLASS:
                return DType::Int64;

            case mxUINT64_CLASS:
                return DType::UInt64;

            default:
                return DType::Double;
        }
    }

    /** @brief mp_type: the one type of an array's numbers (savebj's choice) */
    DType type_of(const mxArray* x) const {
        const std::size_t n = mxGetNumberOfElements(x);
        const mxClassID c = mxGetClassID(x);

        if (c == mxLOGICAL_CLASS) {
            return DType::UInt8;
        }

        const bool isint = c != mxDOUBLE_CLASS && c != mxSINGLE_CLASS;

        if (isint && keeptype_) {
            return class_type(x);
        }

        double mn = 0, mx = 0;
        bool whole = true;

        for (std::size_t k = 0; k < n; ++k) {
            const double d = get(x, k);
            whole = whole && std::isfinite(d) && d == std::trunc(d);
            mn = k == 0 || d < mn ? d : mn;
            mx = k == 0 || d > mx ? d : mx;
        }

        if (!isint && (keeptype_ || !whole)) {
            return c == mxSINGLE_CLASS ? DType::Single : DType::Double;
        }

        if (mn >= 0) {
            if (mx <= 255) {
                return DType::UInt8;
            }

            if (mx <= 65535) {
                return DType::UInt16;
            }

            if (mx <= 4294967295.0) {
                return DType::UInt32;
            }

            if (mx <= 18446744073709551615.0) {
                return DType::UInt64;
            }
        } else {
            if (mn >= -128 && mx <= 127) {
                return DType::Int8;
            }

            if (mn >= -32768 && mx <= 32767) {
                return DType::Int16;
            }

            if (mn >= -2147483648.0 && mx <= 2147483647.0) {
                return DType::Int32;
            }

            if (mn >= -9223372036854775808.0 && mx <= 9223372036854775807.0) {
                return DType::Int64;
            }
        }

        return c == mxSINGLE_CLASS ? DType::Single : DType::Double;   // beyond 64 bits: a float
    }

    /** @brief mp_scalar */
    void scalar(const mxArray* x) {
        if (mxIsLogical(x)) {
            byte(*mxGetLogicals(x) ? 0xC3 : 0xC2);
            return;
        }

        const double d = get(x, 0);

        if (std::isfinite(d) && d == std::trunc(d) && !keeptype_ && std::fabs(d) < 9007199254740992.0) {
            if (d >= 0 && d < 128) {
                byte(static_cast<std::size_t>(d));   // a positive fixint
                return;
            }

            if (d < 0 && d >= -32) {
                byte(static_cast<std::size_t>(256 + d));   // a negative fixint
                return;
            }

            if (d >= 0 && d < 256) {
                byte(0xCC);
                byte(static_cast<std::size_t>(d));
                return;
            }

            if (d >= 0 && d < 65536) {
                byte(0xCD);
                be(static_cast<std::uint64_t>(d), 2);
                return;
            }

            if (d >= 0 && d < 4294967296.0) {
                byte(0xCE);
                be(static_cast<std::uint64_t>(d), 4);
                return;
            }

            if (d < 0 && d >= -128) {
                byte(0xD0);
                byte(static_cast<std::size_t>(256 + d));
                return;
            }
        }

        const DType t = type_of(x);
        byte(marker(t));
        be(bits(x, 0, t), static_cast<int>(dtype_size(t)));
    }

    /** @brief The row-major order of a MATLAB (column-major) array: element k's linear index */
    static std::vector<std::size_t> row_major(const mxArray* x) {
        const mwSize nd = mxGetNumberOfDimensions(x);
        const mwSize* dm = mxGetDimensions(x);
        const std::size_t n = mxGetNumberOfElements(x);
        std::vector<std::size_t> idx(n);
        std::vector<std::size_t> sub(nd, 0), stride(nd, 1);

        for (mwSize k = 1; k < nd; ++k) {
            stride[k] = stride[k - 1] * dm[k - 1];
        }

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t c = 0;

            for (mwSize q = 0; q < nd; ++q) {
                c += sub[q] * stride[q];
            }

            idx[k] = c;

            for (mwSize q = nd; q-- > 0;) {
                if (++sub[q] < dm[q]) {
                    break;
                }

                sub[q] = 0;
            }
        }

        return idx;
    }

    /** @brief mp_numbers: the elements at idx written with type t (fixints for uint8 below 128) */
    void numbers(const mxArray* x, const std::vector<std::size_t>& idx, DType t, std::size_t from, std::size_t count, bool fix) {
        const unsigned mk = marker(t);
        const int nb = static_cast<int>(dtype_size(t));

        for (std::size_t k = from; k < from + count; ++k) {
            const std::uint64_t u = bits(x, idx[k], t);

            if (fix) {
                byte(static_cast<std::size_t>(u));
            } else {
                byte(mk);
                be(u, nb);
            }
        }
    }

    /** @brief Whether all elements cast to uint8 are below 128 (written as fixints) */
    static bool fixints(const mxArray* x, DType t) {
        if (t != DType::UInt8) {
            return false;
        }

        const std::size_t n = mxGetNumberOfElements(x);

        for (std::size_t k = 0; k < n; ++k) {
            if (bits(x, k, t) >= 128) {
                return false;
            }
        }

        return true;
    }

    /** @brief mp_numeric: an array of numbers */
    void numeric(const mxArray* x0) {
        mxArray* full = nullptr;
        const mxArray* x = x0;

        if (mxIsSparse(x0)) {
            full = call1("full", x0);
            x = full;
        }

        const std::size_t n = mxGetNumberOfElements(x);
        const mwSize nd = mxGetNumberOfDimensions(x);
        const mwSize* dm = mxGetDimensions(x);
        const bool row = nd == 2 && dm[0] == 1;

        if (mxIsUint8(x) && row && !packed_) {
            // a uint8 row: a bin
            if (n < 256) {
                byte(0xC4);
                byte(n);
            } else {
                header(n, 0, 0xC5, -1);
            }

            out.append(static_cast<const char*>(mxGetData(x)), n);
        } else if (!zip_.empty() && static_cast<double>(n) > zipsize_) {
            zipped(x);
        } else {
            DType t = type_of(x);

            if (packed_) {
                if (nd > 2) {
                    t = class_type(x);   // an N-D array keeps its class (as savebj's _ArrayType_)
                }

                std::vector<std::uint64_t> dims;

                if (row) {
                    dims.push_back(dm[1]);
                } else {
                    for (mwSize k = 0; k < nd; ++k) {
                        dims.push_back(dm[k]);
                    }
                }

                typed(x, row_major(x), dims, t);
            } else {
                const std::vector<std::size_t> idx = row_major(x);
                const bool fix = fixints(x, t);

                if (row) {
                    header(n, 0x90, 0xDC, 15);
                    numbers(x, idx, t, 0, n, fix);
                } else {
                    std::vector<std::size_t> dims(dm, dm + nd);
                    std::size_t at = 0;
                    nest(x, idx, t, fix, dims, 0, at);
                }
            }
        }

        if (full) {
            mxDestroyArray(full);
        }
    }

    /** @brief mp_nest: row-major numbers as nested arrays */
    void nest(const mxArray* x, const std::vector<std::size_t>& idx, DType t, bool fix, const std::vector<std::size_t>& dims,
              std::size_t level, std::size_t& at) {
        header(dims[level], 0x90, 0xDC, 15);

        if (level + 1 == dims.size()) {
            numbers(x, idx, t, at, dims[level], fix);
            at += dims[level];
            return;
        }

        for (std::size_t k = 0; k < dims[level]; ++k) {
            nest(x, idx, t, fix, dims, level + 1, at);
        }
    }

    /** @brief mp_packed: 0xc1, the type, D, the dimensions (big-endian uint32), the values */
    void typed(const mxArray* x, const std::vector<std::size_t>& idx, const std::vector<std::uint64_t>& dims, DType t) {
        byte(0xC1);
        byte(marker(t));
        byte(dims.size());

        for (std::size_t k = 0; k < dims.size(); ++k) {
            be(dims[k], 4);
        }

        const int nb = static_cast<int>(dtype_size(t));

        for (std::size_t k = 0; k < idx.size(); ++k) {
            be(bits(x, idx[k], t), nb);
        }
    }

    /** @brief mp_zipped: a compressed array as savebj writes it, the compressed bytes a bin */
    void zipped(const mxArray* x) {
        const std::size_t n = mxGetNumberOfElements(x);
        const std::vector<std::size_t> idx = row_major(x);
        const std::size_t es = mxIsLogical(x) ? 1 : mxGetElementSize(x);
        mxArray* raw = mxCreateNumericMatrix(1, static_cast<mwSize>(n * es), mxUINT8_CLASS, mxREAL);
        std::uint8_t* r = static_cast<std::uint8_t*>(mxGetData(raw));
        const std::uint8_t* src = static_cast<const std::uint8_t*>(mxGetData(x));

        for (std::size_t k = 0; k < n; ++k) {
            std::memcpy(r + k * es, src + idx[k] * mxGetElementSize(x), es);
        }

        // jsonlab's own encoder (zlibencode, ...): the bytes savemsgpack.m writes; labelac (whose
        // jsonlab encoder takes the shape too) through jdai's, the same bytes; slabelac (no jsonlab
        // encoder) through jdai's too
        mxArray* z;

        if (zip_ == "labelac" || zip_ == "slabelac") {
            const mwSize nd = mxGetNumberOfDimensions(x);
            const mwSize* dm = mxGetDimensions(x);
            const codec::Bytes lz = (zip_ == "labelac" ? codec::labelac_compress : codec::slabelac_compress)(r, n * es, es, dm[nd - 1], nd > 1 ? dm[nd - 2] : 1);
            z = mxCreateNumericMatrix(1, static_cast<mwSize>(lz.size()), mxUINT8_CLASS, mxREAL);

            if (!lz.empty()) {
                std::memcpy(mxGetData(z), lz.data(), lz.size());
            }
        } else {
            z = call1((zip_ + "encode").c_str(), raw);
        }

        mxDestroyArray(raw);
        const std::string method = zip_;
        zip_.clear();                       // (its small arrays are not compressed again)

        byte(0x85);
        str("_ArrayType_");
        str(mxIsLogical(x) ? "logical" : mxGetClassName(x));
        str("_ArraySize_");
        row_of(std::vector<double>(mxGetDimensions(x), mxGetDimensions(x) + mxGetNumberOfDimensions(x)));
        str("_ArrayZipSize_");
        row_of(std::vector<double> {1, static_cast<double>(n)});
        str("_ArrayZipType_");
        str(method);
        str("_ArrayZipData_");
        const std::size_t zn = mxGetNumberOfElements(z);

        if (zn < 256) {
            byte(0xC4);
            byte(zn);
        } else {
            header(zn, 0, 0xC5, -1);
        }

        if (mxIsUint8(z) || mxIsInt8(z)) {
            out.append(static_cast<const char*>(mxGetData(z)), zn);
        } else {
            for (std::size_t k = 0; k < zn; ++k) {
                byte(static_cast<std::size_t>(get(z, k)));
            }
        }

        mxDestroyArray(z);
        zip_ = method;
    }

    /** @brief A row of doubles, as mp_numeric writes it (a vector of sizes) */
    void row_of(const std::vector<double>& v) {
        mxArray* a = mxCreateDoubleMatrix(1, static_cast<mwSize>(v.size()), mxREAL);
        std::copy(v.begin(), v.end(), mxGetPr(a));
        value(a);
        mxDestroyArray(a);
    }

    // ---- other values ----

    /** @brief mp_encoded: jdataencode of a value MessagePack has no form for */
    void encoded(const mxArray* x) {
        if (!preencode_) {
            unsupported("PreEncode 0 with values that need encoding");
        }

        if (!jdopt_) {
            // the options with the compression in effect (zlib by default): jdataencode compresses
            // the data of what it encodes (complex, sparse), as savebj does
            jdopt_ = o_.s ? mxDuplicateArray(o_.s) : mxCreateStructMatrix(1, 1, 0, nullptr);

            for (int k = mxGetNumberOfFields(jdopt_); k-- > 0;) {
                std::string f = mxGetFieldNameByNumber(jdopt_, k);
                std::transform(f.begin(), f.end(), f.begin(), ::tolower);

                if (f == "compression" || f == "compressarraysize") {
                    mxRemoveField(jdopt_, k);
                }
            }

            mxSetFieldByNumber(jdopt_, 0, mxAddField(jdopt_, "Compression"), mxCreateString(zip_.c_str()));
            mxSetFieldByNumber(jdopt_, 0, mxAddField(jdopt_, "CompressArraySize"), mxCreateDoubleScalar(zipsize_));
        }

        std::vector<mxArray*> args;
        args.push_back(const_cast<mxArray*>(x));
        args.push_back(mxCreateString("Base64"));
        args.push_back(mxCreateDoubleScalar(0));
        args.push_back(mxCreateString("UseArrayZipSize"));
        args.push_back(mxCreateDoubleScalar(0));
        args.push_back(jdopt_);
        mxArray* y = nullptr;
        const int err = mexCallMATLAB(1, &y, static_cast<int>(args.size()), args.data(), "jdataencode");

        for (std::size_t k = 1; k < 5; ++k) {
            mxDestroyArray(args[k]);
        }

        if (err != 0 || !y) {
            unsupported("values jdataencode refuses");
        }

        const bool same = mxGetClassID(y) == mxGetClassID(x) && mxGetNumberOfDimensions(y) == mxGetNumberOfDimensions(x) &&
                          std::equal(mxGetDimensions(x), mxGetDimensions(x) + mxGetNumberOfDimensions(x), mxGetDimensions(y)) &&
                          !mxIsStruct(y);

        if (same) {
            mxDestroyArray(y);

            if ((mxIsNumeric(x) || mxIsLogical(x)) && !mxIsComplex(x)) {
                numeric(x);
                return;
            }

            unsupported("values of this class");
        }

        const bool pre = preencode_;
        preencode_ = false;                 // (what it gives needs no more encoding)
        value(y);
        preencode_ = pre;
        mxDestroyArray(y);
    }

    /** @brief mp_char: a char row a string, a char matrix an array of its rows */
    void chars(const mxArray* x) {
        const mwSize nd = mxGetNumberOfDimensions(x);
        const mwSize rows = mxGetDimensions(x)[0];

        if (rows <= 1 && nd == 2) {
            str(text(x));
            return;
        }

        const std::size_t n = mxGetNumberOfElements(x), cols = n / rows;
        const mxChar* c = mxGetChars(x);
        header(rows, 0x90, 0xDC, 15);

        for (mwSize r = 0; r < rows; ++r) {
            str(utf8_of(c + r, cols, rows));
        }
    }

    /** @brief mp_struct */
    void structure(const mxArray* x) {
        const std::size_t n = mxGetNumberOfElements(x);

        if (n == 1) {
            one_struct(x, 0);
            return;
        }

        if (n == 0) {
            byte(0x90);                     // an empty struct array: an empty array
            return;
        }

        const mwSize d1 = mxGetDimensions(x)[0], d2 = n / d1;
        header(d2, 0x90, 0xDC, 15);

        for (mwSize j = 0; j < d2; ++j) {
            if (d1 > 1) {
                header(d1, 0x90, 0xDC, 15);
            }

            for (mwSize i = 0; i < d1; ++i) {
                one_struct(x, i + j * d1);
            }
        }
    }

    void one_struct(const mxArray* x, std::size_t e) {
        const int nf = mxGetNumberOfFields(x);
        std::vector<std::string> raw(static_cast<std::size_t>(nf));

        for (int k = 0; k < nf; ++k) {
            raw[static_cast<std::size_t>(k)] = mxGetFieldNameByNumber(x, k);
        }

        const bool annotation = std::find(raw.begin(), raw.end(), "_ArrayType_") != raw.end() ||
                                std::find(raw.begin(), raw.end(), "x0x5F_ArrayType_") != raw.end();

        if (packed_ && nf == 3 && annotated(x, e, raw)) {
            return;
        }

        const std::string zip = zip_;

        if (annotation) {
            zip_.clear();                   // a JData annotation: its arrays as they are
        }

        header(static_cast<std::size_t>(nf), 0x80, 0xDE, 15);

        for (int k = 0; k < nf; ++k) {
            str(name(raw[static_cast<std::size_t>(k)].c_str()));
            const mxArray* v = mxGetFieldByNumber(x, static_cast<mwIndex>(e), k);

            if (v) {
                value(v);
            } else {
                byte(0xC0);
            }
        }

        zip_ = zip;
    }

    /** @brief mp_annotated: a plain N-D array annotation as a typed N-D array */
    bool annotated(const mxArray* x, std::size_t e, const std::vector<std::string>& raw) {
        const mxArray* tp = nullptr, *sz = nullptr, *data = nullptr;

        for (std::size_t k = 0; k < raw.size(); ++k) {
            const std::string d = name(raw[k].c_str());
            const mxArray* v = mxGetFieldByNumber(x, static_cast<mwIndex>(e), static_cast<int>(k));

            if (d == "_ArrayType_") {
                tp = v;
            } else if (d == "_ArraySize_") {
                sz = v;
            } else if (d == "_ArrayData_") {
                data = v;
            }
        }

        if (!tp || !sz || !data || !mxIsChar(tp) || !(mxIsNumeric(sz) || mxIsLogical(sz)) || !(mxIsNumeric(data) || mxIsLogical(data)) ||
                mxIsComplex(data) || mxIsSparse(data)) {
            return false;
        }

        const std::string cls = text(tp);
        static const char* const ok[] = {"double", "single", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64", "logical"};

        if (std::find_if(std::begin(ok), std::end(ok), [&](const char* c) {
        return cls == c;
    }) == std::end(ok)) {
            return false;
        }

        std::vector<std::uint64_t> dims;
        double count = 1;

        for (std::size_t k = 0; k < mxGetNumberOfElements(sz); ++k) {
            dims.push_back(static_cast<std::uint64_t>(get(sz, k)));
            count *= get(sz, k);
        }

        if (count != static_cast<double>(mxGetNumberOfElements(data))) {
            return false;
        }

        static const DType types[] = {DType::Double, DType::Single, DType::UInt8, DType::Int8, DType::UInt16, DType::Int16,
                                      DType::UInt32, DType::Int32, DType::UInt64, DType::Int64, DType::UInt8
                                     };
        const DType t = types[std::find_if(std::begin(ok), std::end(ok), [&](const char* c) {
                                         return cls == c;
                                     }) - std::begin(ok)];
        // _ArrayData_ is row-major already: its elements in their stored order
        std::vector<std::size_t> idx(mxGetNumberOfElements(data));

        for (std::size_t k = 0; k < idx.size(); ++k) {
            idx[k] = k;
        }

        typed(data, idx, dims, t);
        return true;
    }

    /** @brief mp_cell: an array (a matrix: its rows, row-major, as savebj) */
    void cells(const mxArray* x) {
        const mwSize nd = mxGetNumberOfDimensions(x);
        const mwSize* dm = mxGetDimensions(x);
        const std::size_t n = mxGetNumberOfElements(x);
        const bool vec = nd == 2 && (dm[0] == 1 || dm[1] == 1);
        std::vector<std::size_t> order(n);
        mwSize d1;

        if (vec) {
            for (std::size_t k = 0; k < n; ++k) {
                order[k] = k;
            }

            d1 = dm[0];
        } else {
            // permute(x, ndims:-1:1), then (column-major) element k of that: the row-major order
            order = row_major(x);
            d1 = dm[nd - 1];
        }

        const std::size_t d2 = n / d1;
        header(d2, 0x90, 0xDC, 15);

        for (std::size_t j = 0; j < d2; ++j) {
            if (d1 > 1) {
                header(d1, 0x90, 0xDC, 15);
            }

            for (std::size_t i = 0; i < d1; ++i) {
                const mxArray* v = mxGetCell(x, static_cast<mwIndex>(order[i + j * d1]));

                if (v) {
                    value(v);
                } else {
                    byte(0xC0);
                }
            }
        }
    }

    /** @brief mp_map: a containers.Map */
    void map(const mxArray* x) {
        mxArray* ks = call1("keys", x);
        mxArray* vs = call1("values", x);
        const std::size_t n = mxGetNumberOfElements(ks);
        header(n, 0x80, 0xDE, 15);

        for (std::size_t k = 0; k < n; ++k) {
            const mxArray* key = mxGetCell(ks, static_cast<mwIndex>(k));

            if (mxIsChar(key)) {
                str(text(key));
            } else {
                char buf[40];
                std::snprintf(buf, sizeof buf, "%.17g", get(key, 0));
                str(buf);
            }

            value(mxGetCell(vs, static_cast<mwIndex>(k)));
        }

        mxDestroyArray(ks);
        mxDestroyArray(vs);
    }
};

/** @brief savemsgpack: as savemsgpack.m writes it */
void save_msgpack(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[], const Opts& o) {
    if (nrhs < 3) {
        usage("jdai:usage", "jdai.savemsgpack(rootname, obj, opt)");
    }

    char* rn = mxIsChar(prhs[1]) ? mxArrayToString(prhs[1]) : nullptr;
    std::string root(rn ? rn : "");
    mxFree(rn);
    const mxArray* obj = prhs[2];

    if (root.empty() && o.num("ForceRootName", 0) != 0 && (mxIsStruct(obj) || mxIsCell(obj))) {
        root = "root";
    }

    MsgpackSaver ms(o);

    if (!root.empty()) {
        ms.out.push_back(static_cast<char>(0x81));   // {rootname: obj}
        ms.str(root);
    }

    ms.value(obj);
    const std::string filename = o.str("FileName", "");

    if (!filename.empty()) {
        write_file(filename, ms.out);
    }

    if (nlhs > 0 || filename.empty()) {
        plhs[0] = byte_chars(ms.out.data(), ms.out.size(), false);
    }
}

/** @brief loadmsgpack: the values of MessagePack bytes (or a file) as loadmsgpack.m gives them */
void load_msgpack(int nlhs, mxArray* plhs[], const mxArray* input, const Opts& o) {
    if (o.num("UseMap", 0) != 0 || nlhs > 2) {
        unsupported("these options");
    }

    const std::string bytes = input_bytes(input);
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(bytes.data());
    std::vector<Value> docs;
    std::size_t at = 0;

    while (at < bytes.size()) {
        docs.push_back(parse_msgpack(p, bytes.size(), at));
    }

    Converter c(o);
    c.msgpack_mode();

    if (o.num("JDataDecode", 1) != 0) {
        std::vector<const Value*> nodes;

        for (std::size_t k = 0; k < docs.size(); ++k) {
            annotated(docs[k], nodes);
        }

        if (!nodes.empty()) {
            std::vector<Value> out;
            std::vector<bool> ok;
            DecodeOptions d;
            d.order = DecodeOptions::ColMajor;

            try {
                jdata_decode_many(nodes, out, ok, d);
            } catch (const Error&) {
                unsupported("an annotation the native decoder refuses");
            }

            for (std::size_t k = 0; k < nodes.size(); ++k) {
                if (ok[k]) {
                    c.decoded[nodes[k]] = out[k];
                } else {
                    c.needdecode = true;
                }
            }
        }
    }

    bool numeric;

    if (docs.empty()) {
        plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
    } else if (docs.size() == 1) {
        plhs[0] = c.convert(docs[0], numeric);
    } else {
        plhs[0] = mxCreateCellMatrix(1, docs.size());

        for (std::size_t k = 0; k < docs.size(); ++k) {
            mxSetCell(plhs[0], k, c.convert(docs[k], numeric));
        }
    }

    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(c.needdecode);
    }
}

/** @brief loadyaml: the documents of a YAML file or text as loadyaml.m gives them */
void load_yaml(int nlhs, mxArray* plhs[], const mxArray* input, const Opts& o) {
    if (o.num("UseMap", 0) != 0 || o.get("ObjectID") || o.num("Raw", 0) != 0 || o.get("Encoding") || o.get("WebOptions") ||
            o.num("FastArrayParser", 1) == 0 || nlhs > 2) {
        unsupported("these options");
    }

    const std::string text = json_input(input);
    JsonReadOptions jo;
    jo.big_integers = false;               // every number a double, as loadyaml.m reads them
    std::vector<Value> docs = parse_yaml_documents(text.data(), text.size(), jo);
    Converter c(o);
    c.yaml_mode();

    if (o.num("JDataDecode", 1) != 0) {
        std::vector<const Value*> nodes;

        for (std::size_t k = 0; k < docs.size(); ++k) {
            annotated(docs[k], nodes);
        }

        if (!nodes.empty()) {
            std::vector<Value> out;
            std::vector<bool> ok;
            DecodeOptions d;
            d.order = DecodeOptions::ColMajor;

            try {
                jdata_decode_many(nodes, out, ok, d);
            } catch (const Error&) {
                unsupported("an annotation the native decoder refuses");
            }

            for (std::size_t k = 0; k < nodes.size(); ++k) {
                if (ok[k]) {
                    c.decoded[nodes[k]] = out[k];
                } else {
                    c.needdecode = true;
                }
            }
        }
    }

    bool numeric;

    if (docs.empty()) {
        plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
    } else if (docs.size() == 1) {
        plhs[0] = c.convert(docs[0], numeric);
    } else {
        // several documents: a 1 x N cell of them
        plhs[0] = mxCreateCellMatrix(1, docs.size());

        for (std::size_t k = 0; k < docs.size(); ++k) {
            mxSetCell(plhs[0], k, c.convert(docs[k], numeric));
        }
    }

    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(c.needdecode);
    }
}

/**
 * @brief saveyaml.m's writer: the text it writes for a value jdataencode has encoded (obj2yaml,
 * cell2yaml, struct2yaml, mat2yaml, str2yaml and their helpers, ported line by line, with their
 * layout and quoting); what it does not port (objects, maps, N-D arrays) is left to saveyaml.m
 */
class YamlSaver {
  public:
    explicit YamlSaver(const Opts& o) : o_(o) {
        indent_ = static_cast<int>(o.num("Indent", 2));
        floatfmt_ = o.str("FloatFormat", "%.10g");
        intfmt_ = o.str("IntFormat", "%.0f");
        parselogical_ = o.num("ParseLogical", 1) != 0;
        unpackhex_ = o.num("UnpackHex", 1) != 0;
        emptyasnull_ = o.num("EmptyArrayAsNull", 0) != 0;

        if (indent_ < 0 || indent_ > 64 || !printf_number(floatfmt_) || !printf_number(intfmt_)) {
            unsupported("these Indent, FloatFormat or IntFormat values");
        }
    }

    std::string obj2yaml(const std::string& name, const mxArray* item, int level) {
        if (mxIsCell(item)) {
            return cell2yaml(name, item, level);
        }

        if (mxIsStruct(item)) {
            return struct2yaml(name, item, level);
        }

        if (mxIsNumeric(item) || mxIsLogical(item)) {
            return mat2yaml(name, item, level);
        }

        if (mxIsChar(item)) {
            return str2yaml(name, item, level);
        }

        unsupported("values of this class");
    }

  private:
    const Opts& o_;
    int indent_ = 2;
    std::string floatfmt_, intfmt_;
    bool parselogical_ = true, unpackhex_ = true, emptyasnull_ = false;
    std::map<std::string, std::string> names_;

    /** @brief A printf format of one f/e/g conversion (and no other '%') */
    static bool printf_number(const std::string& f) {
        int conv = 0;

        for (std::size_t k = 0; k < f.size(); ++k) {
            if (f[k] != '%') {
                continue;
            }

            if (k + 1 < f.size() && f[k + 1] == '%') {
                ++k;
                continue;
            }

            std::size_t j = k + 1;

            while (j < f.size() && std::strchr("-+ #0123456789.", f[j])) {
                ++j;
            }

            if (j >= f.size() || !std::strchr("feEgG", f[j])) {
                return false;
            }

            ++conv;
            k = j;
        }

        return conv == 1;
    }

    std::string spaces(int n) const {
        return std::string(static_cast<std::size_t>(std::max(n, 0)), ' ');
    }

    /** @brief decodevarname of a field name, cached */
    std::string decode(const std::string& n) {
        if (!unpackhex_ || n.find("0x") == std::string::npos) {   // (x0x.._ and Octave's _0x.._)
            return n;
        }

        std::map<std::string, std::string>::const_iterator hit = names_.find(n);

        if (hit != names_.end()) {
            return hit->second;
        }

        mxArray* in = mxCreateString(n.c_str());
        mxArray* out = nullptr;
        mexCallMATLAB(1, &out, 1, &in, "decodevarname");
        const std::string r = utf8_of(mxGetChars(out), mxGetNumberOfElements(out));
        mxDestroyArray(in);
        mxDestroyArray(out);
        names_[n] = r;
        return r;
    }

    static std::string join(const std::vector<std::string>& lines) {
        std::string r;

        for (std::size_t k = 0; k < lines.size(); ++k) {
            if (k) {
                r += '\n';
            }

            r += lines[k];
        }

        return r;
    }

    /** @brief strtrim: leading and trailing white space (and nulls) removed */
    static std::string strtrim(const std::string& s) {
        std::size_t a = 0, e = s.size();

        while (a < e && (std::isspace(static_cast<unsigned char>(s[a])) || s[a] == '\0')) {
            ++a;
        }

        while (e > a && (std::isspace(static_cast<unsigned char>(s[e - 1])) || s[e - 1] == '\0')) {
            --e;
        }

        return s.substr(a, e - a);
    }

    static bool is_integer_class(const mxArray* a) {
        switch (mxGetClassID(a)) {
            case mxINT8_CLASS:
            case mxUINT8_CLASS:
            case mxINT16_CLASS:
            case mxUINT16_CLASS:
            case mxINT32_CLASS:
            case mxUINT32_CLASS:
            case mxINT64_CLASS:
            case mxUINT64_CLASS:
                return true;

            default:
                return false;
        }
    }

    static double element(const mxArray* a, std::size_t k) {
        const void* d = mxGetData(a);

        switch (mxGetClassID(a)) {
            case mxDOUBLE_CLASS:
                return static_cast<const double*>(d)[k];

            case mxSINGLE_CLASS:
                return static_cast<const float*>(d)[k];

            case mxLOGICAL_CLASS:
                return static_cast<const mxLogical*>(d)[k] ? 1 : 0;

            case mxINT8_CLASS:
                return static_cast<const std::int8_t*>(d)[k];

            case mxUINT8_CLASS:
                return static_cast<const std::uint8_t*>(d)[k];

            case mxINT16_CLASS:
                return static_cast<const std::int16_t*>(d)[k];

            case mxUINT16_CLASS:
                return static_cast<const std::uint16_t*>(d)[k];

            case mxINT32_CLASS:
                return static_cast<const std::int32_t*>(d)[k];

            case mxUINT32_CLASS:
                return static_cast<const std::uint32_t*>(d)[k];

            case mxINT64_CLASS:
                return static_cast<double>(static_cast<const std::int64_t*>(d)[k]);

            case mxUINT64_CLASS:
                return static_cast<double>(static_cast<const std::uint64_t*>(d)[k]);

            default:
                unsupported("values of this class");
        }
    }

    /** @brief sprintf(fmt, v) as MATLAB prints it (NaN, Inf and -Inf for the non-finite) */
    static std::string number(const std::string& fmt, double v) {
        if (v != v) {
            return "NaN";
        }

        if (std::isinf(v)) {
            return v > 0 ? "Inf" : "-Inf";
        }

        char buf[128];
        std::snprintf(buf, sizeof buf, fmt.c_str(), v);
        return buf;
    }

    /** @brief formatScalar / the scalar branch of mat2yaml */
    std::string scalar(const mxArray* a) const {
        if (mxIsLogical(a) && parselogical_) {
            return static_cast<const mxLogical*>(mxGetData(a))[0] ? "true" : "false";
        }

        const double v = element(a, 0);

        if (std::isinf(v)) {
            return v > 0 ? ".inf" : "-.inf";
        }

        if (v != v) {
            return ".nan";
        }

        return number(is_integer_class(a) ? intfmt_ : floatfmt_, v);
    }

    static bool ndims2(const mxArray* a) {
        return mxGetNumberOfDimensions(a) == 2;
    }

    std::string row_text(const mxArray* a, std::size_t i, std::size_t rows, std::size_t cols) const {
        const std::string& f = is_integer_class(a) ? intfmt_ : floatfmt_;
        std::string r("[");

        for (std::size_t j = 0; j < cols; ++j) {
            r += j ? ", " : "";
            r += number(f, element(a, i + j * rows));
        }

        return r + "]";
    }

    /** @brief formatFlowArray: [a, b, c], or [[..], [..]] for a matrix */
    std::string flow_array(const mxArray* a) const {
        if (!ndims2(a)) {
            unsupported("N-D arrays");
        }

        const std::size_t m = mxGetM(a), n = mxGetN(a);

        if (m == 1 || n == 1) {
            const std::string& f = is_integer_class(a) ? intfmt_ : floatfmt_;
            std::string r("[");

            for (std::size_t k = 0; k < m * n; ++k) {
                r += k ? ", " : "";
                r += number(f, element(a, k));
            }

            return r + "]";
        }

        std::string r("[");

        for (std::size_t i = 0; i < m; ++i) {
            r += i ? ", " : "";
            r += row_text(a, i, m, n);
        }

        return r + "]";
    }

    static bool lookslikenumber(const std::string& s) {
        if (s.empty()) {
            return false;
        }

        const char c = s[0];

        if (!((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == 'i' || c == 'I' || c == 'n' || c == 'N')) {
            return false;
        }

        std::string l(s);

        for (std::size_t k = 0; k < l.size(); ++k) {
            l[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(l[k])));
        }

        if (l.size() <= 4 && (l == ".inf" || l == ".nan" || l == "inf" || l == "nan")) {
            return true;
        }

        if (l.size() <= 5 && (l == "-.inf" || l == "+.inf" || l == "-inf" || l == "+inf")) {
            return true;
        }

        // ^[+-]?((\d+\.?\d*|\d*\.\d+)([eE][+-]?\d+)?|0[xX][0-9a-fA-F]+)$
        std::size_t k = 0;

        if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
            ++k;
        }

        if (s.size() > k + 2 && s[k] == '0' && (s[k + 1] == 'x' || s[k + 1] == 'X')) {
            std::size_t j = k + 2;

            while (j < s.size() && std::isxdigit(static_cast<unsigned char>(s[j]))) {
                ++j;
            }

            if (j == s.size()) {
                return true;
            }
        }

        std::size_t d1 = 0, d2 = 0;

        while (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k]))) {
            ++k;
            ++d1;
        }

        if (k < s.size() && s[k] == '.') {
            ++k;

            while (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k]))) {
                ++k;
                ++d2;
            }
        }

        if (d1 + d2 == 0) {
            return false;
        }

        if (k < s.size() && (s[k] == 'e' || s[k] == 'E')) {
            ++k;

            if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
                ++k;
            }

            std::size_t de = 0;

            while (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k]))) {
                ++k;
                ++de;
            }

            if (de == 0) {
                return false;
            }
        }

        return k == s.size();
    }

    static bool word(const std::string& s) {
        std::string l(s);

        for (std::size_t k = 0; k < l.size(); ++k) {
            l[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(l[k])));
        }

        return l == "true" || l == "false" || l == "null" || l == "yes" || l == "no" || l == "on" || l == "off";
    }

    static std::string escape(const std::string& s) {
        bool any = false;

        for (std::size_t k = 0; k < s.size() && !any; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[k]);
            any = c == '\\' || c == '"' || c < 32;
        }

        if (!any) {
            return s;
        }

        std::string r;

        for (std::size_t k = 0; k < s.size(); ++k) {
            switch (s[k]) {
                case '\\':
                    r += "\\\\";
                    break;

                case '"':
                    r += "\\\"";
                    break;

                case '\n':
                    r += "\\n";
                    break;

                case '\r':
                    r += "\\r";
                    break;

                case '\t':
                    r += "\\t";
                    break;

                default:
                    r += s[k];
            }
        }

        return r;
    }

    std::string chars(const mxArray* a) const {
        return utf8_of(mxGetChars(a), mxGetNumberOfElements(a));
    }

    /** @brief formatString (a struct array's field) */
    std::string format_string(const mxArray* a) const {
        if (mxGetM(a) > 1 || !ndims2(a)) {
            unsupported("char matrices in struct arrays");
        }

        const std::string str = strtrim(chars(a));

        if (str.empty()) {
            return "\"\"";
        }

        if (str.find('\n') != std::string::npos || str.find('\r') != std::string::npos) {
            return "\"" + escape(str) + "\"";
        }

        bool q = std::strchr("[{>|!&*'\"", str[0]) != nullptr;
        q = q || (str.size() == 1 && (str[0] == '-' || str[0] == '?'));   // a lone indicator
        q = q || str[0] == '@' || str[0] == '`' || str[0] == '%';         // reserved indicators
        q = q || str.find_first_of(" :#[]{},\"'") != std::string::npos;
        q = q || word(str) || lookslikenumber(str);
        return q ? "\"" + escape(str) + "\"" : str;
    }

    /** @brief formatFieldValue: the text and whether it goes on its own lines */
    std::string field_value(const mxArray* v, int level, bool& complex) {
        complex = false;

        if (!v) {
            return "null";                  // an unset field of a struct array: [] in MATLAB
        }

        if (mxIsEmpty(v)) {
            return mxIsCell(v) ? "[]" : mxIsStruct(v) ? "{}" : mxIsChar(v) ? "\"\"" : "null";
        }

        if (mxIsStruct(v) || mxIsCell(v)) {
            complex = true;
            return obj2yaml("", v, level);
        }

        if (mxIsNumeric(v) || mxIsLogical(v)) {
            if (mxIsComplex(v) || mxIsSparse(v)) {
                unsupported("complex or sparse arrays left unencoded");
            }

            return mxGetNumberOfElements(v) == 1 ? scalar(v) : flow_array(v);
        }

        if (mxIsChar(v)) {
            return format_string(v);
        }

        return "null";
    }

    std::string cell2yaml(const std::string& name, const mxArray* item, int level) {
        const std::size_t len = mxGetNumberOfElements(item);
        const std::string ind = spaces(level * indent_);

        if (len == 0) {
            return name.empty() ? ind + "[]" : ind + decode(name) + ": []";
        }

        const int listlevel = level + (name.empty() ? 0 : 1);
        const std::string listindent = spaces(listlevel * indent_);
        std::vector<std::string> lines;

        if (!name.empty()) {
            lines.push_back(ind + decode(name) + ":");
        }

        for (std::size_t i = 0; i < len; ++i) {
            const std::string lineitem = obj2yaml("", mxGetCell(item, i), listlevel);
            // regexp(lineitem, '\r?\n', 'split')
            std::vector<std::string> itemlines;
            std::size_t a = 0;

            for (std::size_t k = 0; k <= lineitem.size(); ++k) {
                if (k == lineitem.size() || lineitem[k] == '\n') {
                    std::size_t e = k;

                    if (e > a && lineitem[e - 1] == '\r' && k < lineitem.size()) {
                        --e;
                    }

                    itemlines.push_back(lineitem.substr(a, e - a));
                    a = k + 1;
                }
            }

            const std::string first = strtrim(itemlines[0]);
            lines.push_back(first.empty() ? listindent + "-" : listindent + "- " + first);

            for (std::size_t j = 1; j < itemlines.size(); ++j) {
                const std::string& orig = itemlines[j];

                if (!orig.empty()) {
                    const std::string stripped = strtrim(orig);

                    if (!stripped.empty()) {
                        lines.push_back(spaces(static_cast<int>(orig.size() - stripped.size()) + 2) + stripped);
                    }
                }
            }
        }

        return join(lines);
    }

    std::string struct2yaml(const std::string& name, const mxArray* item, int level) {
        const std::size_t len = mxGetNumberOfElements(item);
        const std::string ind = spaces(level * indent_);

        if (len == 0) {
            return name.empty() ? ind + "{}" : ind + decode(name) + ": {}";
        }

        const int nf = mxGetNumberOfFields(item);

        if (len > 1) {
            std::vector<std::string> lines;
            int listindent = level * indent_;

            if (!name.empty()) {
                lines.push_back(ind + decode(name) + ":");
                listindent = (level + 1) * indent_;
            }

            const std::string listpad = spaces(listindent);
            const std::string fieldpad = spaces(listindent + 2);    // under the first key, after "- "
            const int base = indent_ ? listindent / indent_ : 0;

            for (std::size_t i = 0; i < len; ++i) {
                if (nf == 0) {
                    lines.push_back(listpad + "- {}");      // structs without fields: empty mappings
                    continue;
                }

                for (int e = 0; e < nf; ++e) {
                    const std::string f = mxGetFieldNameByNumber(item, e);
                    bool complex;
                    const std::string v = field_value(mxGetFieldByNumber(item, i, e), base + (e == 0 ? 1 : 2), complex);
                    const std::string head = e == 0 ? listpad + "- " + f : fieldpad + f;

                    if (complex) {
                        lines.push_back(head + ":");
                        lines.push_back(v);
                    } else {
                        lines.push_back(head + ": " + v);
                    }
                }
            }

            return join(lines);
        }

        std::vector<std::string> lines;

        if (!name.empty()) {
            lines.push_back(ind + decode(name) + ":");
        }

        for (int e = 0; e < nf; ++e) {
            const mxArray* v = mxGetFieldByNumber(item, 0, e);

            if (!v) {
                unsupported("unset struct fields");
            }

            lines.push_back(obj2yaml(mxGetFieldNameByNumber(item, e), v, level + (name.empty() ? 0 : 1)));
        }

        return join(lines);
    }

    std::string str2yaml(const std::string& name, const mxArray* item, int level) {
        if (!ndims2(item)) {
            unsupported("N-D char arrays");
        }

        const std::string ind = spaces(level * indent_);
        const std::size_t rows = mxGetM(item), cols = mxGetN(item);

        if (rows > 1) {
            const std::string ind2 = ind + spaces(indent_);
            std::vector<std::string> lines;
            lines.push_back(name.empty() ? ind + "|" : ind + decode(name) + ": |");

            for (std::size_t i = 0; i < rows; ++i) {
                lines.push_back(ind2 + strtrim(utf8_of(mxGetChars(item) + i, cols, rows)));
            }

            return join(lines);
        }

        std::string s = strtrim(chars(item));

        if (s.empty()) {
            return name.empty() ? ind + "\"\"" : ind + decode(name) + ": \"\"";
        }

        bool q = std::strchr("[{>|!&*", s[0]) != nullptr;
        q = q || (s.size() == 1 && (s[0] == '-' || s[0] == '?'));   // a lone indicator
        q = q || s[0] == '`';                                           // reserved (@ and %: below)
        q = q || s.find(' ') != std::string::npos;
        q = q || s.find_first_of(":#[]{},&*!|>'\"%@\n\r\t") != std::string::npos;
        q = q || word(s) || lookslikenumber(s);

        if (q) {
            s = "\"" + escape(s) + "\"";
        }

        return name.empty() ? ind + s : ind + decode(name) + ": " + s;
    }

    std::string mat2yaml(const std::string& name, const mxArray* item, int level) {
        if (mxIsComplex(item) || mxIsSparse(item)) {
            unsupported("complex or sparse arrays left unencoded");
        }

        const std::string ind = spaces(level * indent_);
        const std::string label = name.empty() ? ind : ind + decode(name) + ": ";

        if (mxIsEmpty(item)) {
            return label + (emptyasnull_ ? "null" : "[]");
        }

        if (mxGetNumberOfElements(item) == 1) {
            return label + scalar(item);
        }

        if (!ndims2(item)) {
            unsupported("N-D arrays");
        }

        const std::size_t m = mxGetM(item), n = mxGetN(item);

        if (m == 1) {
            return label + row_text(item, 0, 1, n);
        }

        const std::string head = ind + decode(name) + ":";
        const std::string pad = spaces((level + (name.empty() ? 0 : 1)) * indent_);
        std::vector<std::string> lines;

        if (!name.empty()) {
            lines.push_back(head);
        }

        for (std::size_t i = 0; i < m; ++i) {
            lines.push_back(pad + "- " + row_text(item, i, m, n));
        }

        return join(lines);
    }
};

/** @brief Whether jdataencode would change v (with options that ask for no encoding of their
 *  own): complex, sparse or N-D arrays, and classes other than cells, structs, chars, logicals and
 *  numbers; when it would not, saveyaml skips calling it (it walks every value in .m code) */
bool needs_encode(const mxArray* v) {
    if (mxIsCell(v)) {
        for (std::size_t k = 0; k < mxGetNumberOfElements(v); ++k) {
            const mxArray* e = mxGetCell(v, k);

            if (e && needs_encode(e)) {
                return true;
            }
        }

        return false;
    }

    if (mxIsStruct(v)) {
        const int nf = mxGetNumberOfFields(v);

        for (std::size_t k = 0; k < mxGetNumberOfElements(v); ++k) {
            for (int f = 0; f < nf; ++f) {
                const mxArray* e = mxGetFieldByNumber(v, k, f);

                if (e && needs_encode(e)) {
                    return true;
                }
            }
        }

        return false;
    }

    if (mxIsChar(v)) {
        return false;
    }

    if (mxIsNumeric(v) || mxIsLogical(v)) {
        return mxIsComplex(v) || mxIsSparse(v) || (mxGetNumberOfDimensions(v) > 2 && !mxIsEmpty(v));
    }

    return true;                            // objects, maps, function handles, ...: jdataencode's
}

/** @brief saveyaml: jdataencode (as saveyaml.m calls it), then saveyaml.m's writer */
void save_yaml(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[], const Opts& o) {
    if (nrhs < 3) {
        usage("jdai:usage", "jdai.saveyaml(rootname, obj, opt)");
    }

    if (o.get("Encoding")) {
        unsupported("these options");
    }

    char* rn = mxIsChar(prhs[1]) ? mxArrayToString(prhs[1]) : nullptr;
    const std::string root(rn ? rn : "");
    mxFree(rn);
    const mxArray* obj = prhs[2];

    if (root.empty() && o.num("ForceRootName", 0) != 0) {
        unsupported("ForceRootName without a root name");
    }

    mxArray* enc = nullptr;
    // jdataencode returns the value as it is unless options ask for encoding or a value needs it
    const bool optenc = !o.str("Compression", "").empty() || o.num("NestArray", 0) != 0 || o.num("AnnotateArray", 0) != 0 ||
                        o.num("UseArrayShape", 0) != 0 || o.num("FormatVersion", 2) >= 4 || o.get("ArrayChunks");

    if (o.num("PreEncode", 1) != 0 && (optenc || needs_encode(obj))) {
        // jdataencode(obj, 'Base64', 1, 'UseArrayZipSize', 0, opt)
        std::vector<mxArray*> args;
        args.push_back(const_cast<mxArray*>(obj));
        args.push_back(mxCreateString("Base64"));
        args.push_back(mxCreateDoubleScalar(1));
        args.push_back(mxCreateString("UseArrayZipSize"));
        args.push_back(mxCreateDoubleScalar(0));

        if (o.s) {
            args.push_back(const_cast<mxArray*>(o.s));
        }

        const int err = mexCallMATLAB(1, &enc, static_cast<int>(args.size()), args.data(), "jdataencode");

        for (std::size_t k = 1; k < 5; ++k) {
            mxDestroyArray(args[k]);
        }

        if (err != 0 || !enc) {
            unsupported("values jdataencode refuses");
        }

        obj = enc;
    }

    std::string yaml;

    try {
        YamlSaver ys(o);

        if (o.num("MultiDocument", 0) != 0 && mxIsCell(obj)) {
            yaml = "---\n";

            for (std::size_t k = 0; k < mxGetNumberOfElements(obj); ++k) {
                yaml += (k ? "\n---\n" : "") + ys.obj2yaml("", mxGetCell(obj, k), 0);
            }
        } else {
            yaml = ys.obj2yaml(root, obj, 0);
        }
    } catch (...) {
        if (enc) {
            mxDestroyArray(enc);
        }

        throw;
    }

    if (enc) {
        mxDestroyArray(enc);
    }

    const std::string filename = o.str("FileName", "");

    if (!filename.empty()) {
#ifdef _WIN32
        // fopen(..., 'wt'): text mode, CR LF line ends
        std::string t;
        t.reserve(yaml.size() + yaml.size() / 16);

        for (std::size_t k = 0; k < yaml.size(); ++k) {
            if (yaml[k] == '\n') {
                t += '\r';
            }

            t += yaml[k];
        }

        write_file(filename, t);
#else
        write_file(filename, yaml);
#endif
    }

    if (nlhs > 0 || filename.empty()) {
        // no text: 0 x 0, as saveyaml.m's strjoin of no lines gives it
        plhs[0] = yaml.empty() ? mxCreateCharArray(2, std::vector<mwSize>(2, 0).data()) : text_chars(yaml);
    }
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 1 || !mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("jdai:usage", "usage: jdai_mex('loadbj'|'loadubjson'|'loadjson'|'loadyaml'|'loadmsgpack', input, opt), jdai_mex('savebj'|'savejson'|'saveyaml'|'savemsgpack', rootname, obj, opt), jdai_mex('version'), jdai_mex('threads', n), jdai_mex('zip'|'unzip', bytes, method[, level]); the jdai class calls it (help jdai)");
    }

    char* cmd = mxArrayToString(prhs[0]);
    const std::string op(cmd ? cmd : "");
    mxFree(cmd);
    Opts o;
    o.s = nrhs > 2 ? prhs[2] : nullptr;

    try {
        if (op == "version") {
            plhs[0] = mxCreateString(version());
        } else if (op == "threads") {
            if (nrhs > 1) {
                set_threads(static_cast<int>(mxGetScalar(prhs[1])));
            }

            plhs[0] = mxCreateDoubleScalar(threads());
        } else if (op == "loadjson") {
            if (nrhs < 2) {
                usage("jdai:usage", "jdai.loadjson(input, opt): no input");
            }

            load_json(nlhs, plhs, prhs[1], o);
        } else if (op == "savejson") {
            Opts so;
            so.s = nrhs > 3 ? prhs[3] : nullptr;
            save_json(nlhs, plhs, nrhs, prhs, so);
        } else if (op == "savemsgpack") {
            Opts so;
            so.s = nrhs > 3 ? prhs[3] : nullptr;
            save_msgpack(nlhs, plhs, nrhs, prhs, so);
        } else if (op == "loadmsgpack") {
            if (nrhs < 2) {
                usage("jdai:usage", "jdai.loadmsgpack(input, opt): no input");
            }

            load_msgpack(nlhs, plhs, prhs[1], o);
        } else if (op == "loadyaml") {
            if (nrhs < 2) {
                usage("jdai:usage", "jdai.loadyaml(input, opt): no input");
            }

            load_yaml(nlhs, plhs, prhs[1], o);
        } else if (op == "saveyaml") {
            Opts so;
            so.s = nrhs > 3 ? prhs[3] : nullptr;
            save_yaml(nlhs, plhs, nrhs, prhs, so);
        } else if (op == "savebj") {
            Opts so;
            so.s = nrhs > 3 ? prhs[3] : nullptr;
            save_binary(nlhs, plhs, nrhs, prhs, so);
        } else if (op == "zip" || op == "unzip") {
            // the bytes of a real numeric, logical or char array, compressed or decompressed with a
            // zmat method name ('zlib', 'gzip', 'zstd', ...): jsonlab's zlibencode/zlibdecode,
            // gzipencode/gzipdecode use it before ZMat; zlib and gzip run on jdai's threads
            if (nrhs < 3 || !mxIsChar(prhs[2])) {
                usage("jdai:usage", "jdai_mex('" + op + "', bytes, method[, level])");
            }

            const mxArray* in = prhs[1];

            if (mxIsComplex(in) || mxIsSparse(in) || !(mxIsNumeric(in) || mxIsLogical(in) || mxIsChar(in))) {
                usage("jdai:usage", "jdai_mex('" + op + "'): input must be a real, full numeric, logical or char array");
            }

            char* m = mxArrayToString(prhs[2]);
            const std::string method(m ? m : "");
            mxFree(m);
            const std::uint8_t* p = static_cast<const std::uint8_t*>(mxGetData(in));
            const std::size_t n = mxGetNumberOfElements(in) * mxGetElementSize(in);
            const int level = nrhs > 3 ? static_cast<int>(mxGetScalar(prhs[3])) : 0;
            const codec::Bytes z = op == "zip" ? codec::compress(method.c_str(), p, n, level)
                                   : codec::decompress(method.c_str(), p, n);
            plhs[0] = mxCreateNumericMatrix(1, z.size(), mxUINT8_CLASS, mxREAL);

            if (!z.empty()) {
                std::memcpy(mxGetData(plhs[0]), z.data(), z.size());
            }
        } else if (op == "loadbj" || op == "loadubjson") {
            if (nrhs < 2) {
                usage("jdai:usage", "jdai." + op + "(input, opt): no input");
            }

            load_binary(nlhs, plhs, prhs[1], o, op == "loadubjson");
        } else {
            usage("jdai:usage", "jdai: unknown command '" + op + "'");
        }
    } catch (const Usage& u) {
        mexErrMsgIdAndTxt(u.id, "%s", u.what.c_str());
    } catch (const Unsupported& u) {
        mexErrMsgIdAndTxt("jdai:unsupported", "jdai: %s are handled by the .m implementation", u.what.c_str());
    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("jdai:error", "jdai: %s", e.what());
    }
}

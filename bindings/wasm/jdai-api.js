/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/**
 * jdai-api.js: jdai (JSON, BJData, UBJSON, MessagePack, YAML and JData) in WebAssembly, for browsers and
 * Node.js. A thin layer over jdai's C interface (jdai.h): bytes go into the WebAssembly heap,
 * jdai parses, decodes and encodes them there, and values come back as JavaScript values.
 *
 *     const jd = await jdai.init();              // or { threads: true } for the pthreads build
 *     const v = jd.load(bytes);                  // JData decoded: N-D arrays become jd.NDArray
 *     const b = jd.save(v, { format: 'bjdata', compression: 'zstd' });
 *     const f = await jd.open(file);             // a File, Blob or URL with a JSON-Mmap table:
 *     const vol = await f.get('$.vol');          //   reads only the bytes of that value
 *     const pool = await jdai.pool({ script: 'jdai.js' });   // workers that decode chunks
 *     const c = await f.chunked('$.vol', { pool });           //   in parallel: c.slice(2, 40)
 *
 * In a browser, load jdai.js (and/or jdai-mt.js) before this file; in Node.js, require() finds
 * them next to it.
 */
(function (root, factory) {
    if (typeof module === 'object' && module.exports) {
        module.exports = factory(function (mt) {
            return require(mt ? './jdai-mt.js' : './jdai.js');
        });
    } else {
        root.jdai = factory(function (mt) {
            return mt ? root.createJdaiMt : root.createJdai;
        });
    }
})(typeof self !== 'undefined' ? self : this, function (factoryOf) {
    'use strict';

    // jdai_kind, jdai_dtype and jdai_format (jdai.h)
    const NUL = 0, BOOL = 1, NUMBER = 2, STRING = 3, ARRAY = 4, OBJECT = 5, NDARRAY = 6, EXT = 7, BIGNUM = 8;
    const DTYPES = ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'half', 'single', 'double',
        'logical', 'char', 'byte'];
    const CTORS = [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array,
        typeof BigInt64Array !== 'undefined' ? BigInt64Array : null, typeof BigUint64Array !== 'undefined' ? BigUint64Array : null,
        Uint16Array, Float32Array, Float64Array, Uint8Array, Uint8Array, Uint8Array];
    const FORMATS = { auto: 0, json: 1, bjdata: 2, bjd: 2, ubjson: 3, ubj: 3, msgpack: 4 };
    const SIZEOF = [1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8, 1, 1, 1];

    /** An N-D array: dtype (a jdai type name), shape, order ('C' row-major or 'F' column-major), complex
     *  (data then holds interleaved real/imaginary pairs) and data (a typed array) */
    class NDArray {
        constructor(data, shape, dtype, order, complex) {
            this.data = data;
            this.shape = shape || [data.length];
            this.dtype = dtype || dtypeOfArray(data);
            this.order = order || 'C';
            this.complex = !!complex;
        }
    }

    function dtypeOfArray(a) {
        if (a instanceof Float64Array) return 'double';
        if (a instanceof Float32Array) return 'single';
        if (a instanceof Int8Array) return 'int8';
        if (a instanceof Uint8Array || a instanceof Uint8ClampedArray) return 'uint8';
        if (a instanceof Int16Array) return 'int16';
        if (a instanceof Uint16Array) return 'uint16';
        if (a instanceof Int32Array) return 'int32';
        if (a instanceof Uint32Array) return 'uint32';
        if (typeof BigInt64Array !== 'undefined' && a instanceof BigInt64Array) return 'int64';
        if (typeof BigUint64Array !== 'undefined' && a instanceof BigUint64Array) return 'uint64';
        throw new Error('jdai: no element type for ' + Object.prototype.toString.call(a));
    }

    /** Load the WebAssembly module. opts: threads (true for the pthreads build, or a thread count),
     *  locateFile (where the .wasm is: Emscripten's option), module (an Emscripten factory to use) */
    async function init(opts) {
        opts = opts || {};
        const mt = !!opts.threads;
        const factory = opts.module || factoryOf(mt);

        if (typeof factory !== 'function') {
            throw new Error('jdai: ' + (mt ? 'jdai-mt.js' : 'jdai.js') + ' is not loaded');
        }

        const M = await factory(opts.locateFile ? { locateFile: opts.locateFile } : {});
        return api(M, opts);
    }

    // ---- a pool of workers that decode chunks in parallel ----

    /** The code each worker runs (as a string: a Blob in browsers, eval in Node.js worker_threads):
     *  it loads its own copy of the module and decodes the chunks it is sent with jw_chunk_decode */
    function poolWorker(node, script, exportName, wasm) {
        let post, factory;

        if (node) {
            const wt = require('worker_threads');
            post = (m, t) => wt.parentPort.postMessage(m, t);
            wt.parentPort.on('message', (m) => handle(m));
            factory = require(script);
        } else {
            post = (m, t) => self.postMessage(m, t);
            self.onmessage = (e) => handle(e.data);
            importScripts(script);
            factory = self[exportName];
        }

        const ready = factory(wasm ? { locateFile: (f) => (/\.wasm$/.test(f) ? wasm : f) } : {});
        const strs = new Map();
        let inP = 0, inN = 0, outP = 0, outN = 0;

        ready.then(() => post({ ready: true }), (e) => post({ ready: false, error: String(e && e.message || e) }));

        async function handle(m) {
            const M = await ready;
            const cstr = (s) => {
                let p = strs.get(s);

                if (!p) {
                    const n = M.lengthBytesUTF8(s) + 1;
                    p = M._malloc(n);
                    M.stringToUTF8(s, p, n);
                    strs.set(s, p);
                }

                return p;
            };

            const now = typeof performance !== 'undefined' ? () => performance.now() : () => Date.now();

            try {
                const t = now();
                const b = new Uint8Array(m.bytes), size = m.numel * m.es;

                if (inN < b.length) {
                    if (inP) M._free(inP);
                    inP = M._malloc((inN = b.length));
                }

                if (outN < size) {
                    if (outP) M._free(outP);
                    outP = M._malloc((outN = Math.max(size, 1)));
                }

                const heap = () => new Uint8Array(M.wasmMemory ? M.wasmMemory.buffer : M.HEAPU8.buffer);
                heap().set(b, inP);

                if (M._jw_chunk_decode(inP, b.length, cstr(m.method), cstr(m.dtype), m.shuffle, m.numel, outP) !== 0) {
                    throw new Error(M.UTF8ToString(M._jw_last_error()));
                }

                const out = heap().slice(outP, outP + size).buffer;
                post({ id: m.id, data: out, ms: now() - t }, [out]);
            } catch (e) {
                post({ id: m.id, error: String(e && e.message || e) });
            }
        }
    }

    /**
     * A pool of workers that decode the chunks of chunked arrays in parallel, each with its own copy
     * of the WebAssembly module: pass it to chunked(path, { pool }). It needs no cross-origin
     * isolation (the one-thread build does), so it works on any page. opts:
     *   script     the Emscripten module's .js (a URL in browsers, a path in Node.js); default: the
     *              one-thread jdai.js next to this file in Node.js
     *   wasm       its .wasm (default: script with .wasm in place of .js)
     *   exportName the module's factory name (default createJdai)
     *   workers    how many (default: the cores, at most 8)
     * close() ends the workers.
     */
    async function pool(opts) {
        opts = opts || {};
        const node = typeof window === 'undefined' && typeof process === 'object' && !!(process.versions && process.versions.node) &&
            typeof importScripts === 'undefined';
        const cores = node ? require('os').cpus().length : (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
        const n = Math.max(1, opts.workers || Math.min(8, cores));
        let script = opts.script, wasm = opts.wasm;

        if (node) {
            const path = require('path');
            script = path.resolve(script || path.join(__dirname, 'jdai.js'));
        } else {
            if (!script) {
                throw new Error('jdai.pool: give the URL of the module\'s .js (opts.script)');
            }

            script = new URL(script, typeof location !== 'undefined' ? location.href : undefined).href;
        }

        wasm = wasm ? (node ? require('path').resolve(wasm) : new URL(wasm, script).href) : script.replace(/\.js$/, '.wasm');
        const src = '(' + poolWorker.toString() + ')(' + JSON.stringify(node) + ',' + JSON.stringify(script) + ',' +
            JSON.stringify(opts.exportName || 'createJdai') + ',' + JSON.stringify(wasm) + ');';
        const workers = [], busy = [], jobs = new Map();   // jobs: id -> { resolve, reject, worker }
        const dead = [];
        let next = 1, url = null, closed = false;

        if (!node) {
            url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
        }

        const started = [];

        // a worker that stops: its jobs fail, and the others take the next ones
        const lost = (k, why) => {
            dead[k] = true;

            for (const [id, job] of jobs) {
                if (job.worker === k) {
                    jobs.delete(id);
                    job.reject(new Error('jdai.pool: a worker stopped (' + why + ')'));
                }
            }
        };

        for (let k = 0; k < n; k++) {
            const w = node ? new (require('worker_threads').Worker)(src, { eval: true }) : new Worker(url);
            dead.push(false);
            const on = (m) => {
                if (m.ready !== undefined) {
                    return;
                }

                const job = jobs.get(m.id);
                busy[k]--;

                if (!job) {
                    return;
                }

                jobs.delete(m.id);

                if (m.error) {
                    job.reject(new Error(m.error));
                } else {
                    job.resolve(m);
                }
            };
            started.push(new Promise((resolve, reject) => {
                const first = (m) => {
                    if (m.ready === undefined) {
                        return;
                    }

                    m.ready ? resolve() : reject(new Error('jdai.pool: ' + m.error));
                };

                if (node) {
                    w.on('message', first);
                    w.on('message', on);
                    w.on('error', (e) => {
                        reject(e);
                        lost(k, e.message);
                    });
                    w.on('exit', (code) => lost(k, 'exit ' + code));
                } else {
                    w.addEventListener('message', (e) => {
                        first(e.data);
                        on(e.data);
                    });
                    w.addEventListener('error', (e) => {
                        const msg = e.message || 'a worker failed';
                        reject(new Error('jdai.pool: ' + msg));
                        lost(k, msg);
                    });
                }
            }));
            workers.push(w);
            busy.push(0);
        }

        try {
            await Promise.all(started);
        } catch (e) {
            workers.forEach((w) => w.terminate());
            throw e;
        } finally {
            if (url) URL.revokeObjectURL(url);
        }

        return {
            size: n,
            /** Decode one coded chunk (its BJData bytes, which are taken: their buffer is transferred) */
            decode: (bytes, method, dtype, es, shuffle, numel) => new Promise((resolve, reject) => {
                let k = -1;

                for (let j = 0; j < n; j++) {
                    if (!dead[j] && (k < 0 || busy[j] < busy[k])) k = j;
                }

                if (closed || k < 0) {
                    reject(new Error(closed ? 'jdai.pool: closed' : 'jdai.pool: no worker left'));
                    return;
                }

                const id = next++;
                jobs.set(id, { resolve: resolve, reject: reject, worker: k });
                busy[k]++;
                const buf = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.slice().buffer;
                workers[k].postMessage({ id: id, bytes: buf, method: method, dtype: dtype, es: es, shuffle: shuffle, numel: numel }, [buf]);
            }),
            close: () => {
                closed = true;
                workers.forEach((w) => w.terminate());
                for (const job of jobs.values()) job.reject(new Error('jdai.pool: closed'));
                jobs.clear();
            }
        };
    }

    function api(M, opts) {
        const td = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;
        const te = new TextEncoder();
        const scratch = M._malloc(64);         // size_t and uint64 results

        if (typeof opts.threads === 'number' && opts.threads > 0) {
            M._jw_set_threads(opts.threads);
        }

        // the heap, through the WebAssembly.Memory: in the pthreads build a thread may grow it, and
        // then the module's own HEAPU8 still views the old buffer until it next runs
        let h8 = null;
        const heap = () => {
            const buf = M.wasmMemory ? M.wasmMemory.buffer : M.HEAPU8.buffer;
            return h8 && h8.buffer === buf ? h8 : (h8 = new Uint8Array(buf));
        };
        const u32 = (p) => new DataView(heap().buffer).getUint32(p, true);

        function str(p, n) {
            // TextDecoder refuses views of a SharedArrayBuffer (the pthreads build): copy those first
            const h = heap();
            const s = h.buffer instanceof ArrayBuffer ? h.subarray(p, p + n) : h.slice(p, p + n);
            return td ? td.decode(s) : Buffer.from(s).toString('utf8');
        }

        function cstr(s) {
            const b = te.encode(s);
            const p = M._malloc(b.length + 1);
            heap().set(b, p);
            heap()[p + b.length] = 0;
            return p;
        }

        function input(bytes) {
            if (typeof bytes === 'string') {
                bytes = te.encode(bytes);
            } else if (bytes instanceof ArrayBuffer) {
                bytes = new Uint8Array(bytes);
            } else if (!(bytes instanceof Uint8Array)) {
                bytes = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            }

            const p = M._malloc(bytes.length || 1);
            heap().set(bytes, p);
            return [p, bytes.length];
        }

        function fail(what) {
            throw new Error('jdai: ' + (what ? what + ': ' : '') + M.UTF8ToString(M._jdai_last_error()));
        }

        // a jdai_value (borrowed) as a JavaScript value
        function toJS(v) {
            switch (M._jdai_kind_of(v)) {
            case NUL:
                return null;
            case BOOL:
                return M._jdai_get_bool(v) !== 0;
            case NUMBER: {
                const t = M._jdai_number_dtype(v);

                if (t === 6 || t === 7) {
                    const i = t === 6 ? M._jdai_get_int64(v) : M._jdai_get_uint64(v);
                    const n = Number(i);
                    return Number.isSafeInteger(n) ? n : i;
                }

                return M._jdai_get_double(v);
            }
            case STRING: {
                const p = M._jdai_get_string(v, scratch);
                return str(p, u32(scratch));
            }
            case BIGNUM: {
                const p = M._jdai_get_string(v, scratch);
                const s = str(p, u32(scratch));
                return /^-?\d+$/.test(s) ? BigInt(s) : s;
            }
            case ARRAY: {
                const n = M._jdai_size(v);
                const a = new Array(n);

                for (let i = 0; i < n; i++) {
                    a[i] = toJS(M._jdai_array_get(v, i));
                }

                return a;
            }
            case OBJECT: {
                const sp = sparse(v);

                if (sp) {
                    return sp;
                }

                const n = M._jdai_size(v);
                const o = {};

                for (let i = 0; i < n; i++) {
                    const k = M._jdai_object_key(v, i, scratch);
                    o[str(k, u32(scratch))] = toJS(M._jdai_object_value(v, i));
                }

                return o;
            }
            case NDARRAY: {
                const sp = sparse(v);

                if (sp) {
                    return sp;
                }

                const t = M._jdai_nd_dtype(v);
                const nd = M._jdai_nd_ndim(v);
                const dp = M._malloc(8 * Math.max(1, nd));
                M._jdai_nd_dims(v, dp);
                const dv = new DataView(heap().buffer);
                const shape = [];

                for (let i = 0; i < nd; i++) {
                    shape.push(Number(dv.getBigUint64(dp + 8 * i, true)));
                }

                M._free(dp);
                const p = M._jdai_nd_data(v, scratch);
                const nb = u32(scratch);
                const data = new CTORS[t](heap().slice(p, p + nb).buffer);
                return new NDArray(data, shape, DTYPES[t], M._jdai_nd_order(v) === 1 ? 'F' : 'C', M._jdai_nd_is_complex(v) !== 0);
            }
            case EXT: {
                const type = M._jdai_ext_type(v);
                const p = M._jdai_ext_data(v, scratch);
                return { extType: Number(type), data: heap().slice(p, p + u32(scratch)) };
            }
            default:
                throw new Error('jdai: unknown value kind');
            }
        }

        function sparse(v) {
            // rows, cols, nnz (uint64) and complex (int) in scratch
            if (!M._jdai_sparse_info(v, scratch, scratch + 8, scratch + 16, scratch + 24)) {
                return null;
            }

            const dv = new DataView(heap().buffer);
            const rows = Number(dv.getBigUint64(scratch, true));
            const cols = Number(dv.getBigUint64(scratch + 8, true));
            const nnz = Number(dv.getBigUint64(scratch + 16, true));
            const cx = dv.getInt32(scratch + 24, true) !== 0;
            const n = Math.max(1, nnz);
            const ip = M._malloc(8 * n), jp = M._malloc(8 * n), rp = M._malloc(8 * n), mp = cx ? M._malloc(8 * n) : 0;

            try {
                if (M._jdai_sparse_get(v, ip, jp, rp, mp) !== 0) {
                    fail('sparse');
                }

                const h = heap().buffer;
                const r = {
                    sparse: true, size: [rows, cols],
                    i: Array.from(new BigUint64Array(h, ip, nnz), Number),
                    j: Array.from(new BigUint64Array(h, jp, nnz), Number),
                    re: new Float64Array(h.slice(rp, rp + 8 * nnz))
                };

                if (cx) {
                    r.im = new Float64Array(h.slice(mp, mp + 8 * nnz));
                }

                return r;
            } finally {
                M._free(ip);
                M._free(jp);
                M._free(rp);

                if (mp) {
                    M._free(mp);
                }
            }
        }

        // a JavaScript value as a new jdai_value (owned by the caller)
        function fromJS(x) {
            if (x === null || x === undefined) {
                return M._jdai_new_null();
            }

            switch (typeof x) {
            case 'boolean':
                return M._jdai_new_bool(x ? 1 : 0);
            case 'number':
                return Number.isSafeInteger(x) ? M._jdai_new_int64(BigInt(x)) : M._jdai_new_double(x);
            case 'bigint':
                return x < 0n ? M._jdai_new_int64(x) : M._jdai_new_uint64(x);
            case 'string': {
                const b = te.encode(x);
                const p = M._malloc(b.length || 1);
                heap().set(b, p);
                const v = M._jdai_new_string(p, b.length);
                M._free(p);
                return v;
            }
            default:
                break;
            }

            if (ArrayBuffer.isView(x) && !(x instanceof DataView)) {
                return ndarray(x, [x.length], dtypeOfArray(x), 'C', false);
            }

            if (x instanceof NDArray || (x && ArrayBuffer.isView(x.data) && Array.isArray(x.shape))) {
                return ndarray(x.data, x.shape, x.dtype || dtypeOfArray(x.data), x.order || 'C', !!x.complex);
            }

            if (Array.isArray(x)) {
                const a = M._jdai_new_array();

                for (const item of x) {
                    if (M._jdai_array_append(a, fromJS(item)) !== 0) {
                        M._jdai_free(a);
                        fail('array');
                    }
                }

                return a;
            }

            const o = M._jdai_new_object();

            for (const k of Object.keys(x)) {
                const kp = cstr(k);
                const r = M._jdai_object_set(o, kp, fromJS(x[k]));
                M._free(kp);

                if (r !== 0) {
                    M._jdai_free(o);
                    fail('object');
                }
            }

            return o;
        }

        function ndarray(data, shape, dtype, order, complex) {
            const t = DTYPES.indexOf(dtype);

            if (t < 0) {
                throw new Error('jdai: unknown element type ' + dtype);
            }

            const dp = M._malloc(8 * Math.max(1, shape.length));
            const dv = new DataView(heap().buffer);
            shape.forEach((d, i) => dv.setBigUint64(dp + 8 * i, BigInt(d), true));
            const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            const [p] = input(bytes);
            const v = M._jdai_new_ndarray(t, shape.length, dp, order === 'F' ? 1 : 0, complex ? 1 : 0, p);
            M._free(p);
            M._free(dp);
            return v || fail('ndarray');
        }

        function loadFlags(o) {
            let f = 0;

            if (o.decode === false) f |= 1;
            if (o.order === 'C' || o.order === 'row') f |= 2;
            if (o.order === 'F' || o.order === 'col') f |= 4;
            if (o.numericArrays) f |= 8;
            if (o.soa === 'columns') f |= 16;
            return f;
        }

        function format(name) {
            const f = FORMATS[(name || 'auto').toLowerCase()];

            if (f === undefined) {
                throw new Error('jdai: unknown format ' + name);
            }

            return f;
        }

        // a jdai_value from bytes (owned by the caller)
        function parse(bytes, o) {
            o = o || {};
            const [p, n] = input(bytes);
            const v = M._jdai_load_buffer(p, n, format(o.format), loadFlags(o));
            M._free(p);
            return v || fail('load');
        }

        function serialize(v, o) {
            o = o || {};
            const sp = M._malloc(128);
            M._jdai_save_options_init(sp);
            const dv = new DataView(heap().buffer);
            let cp = 0;
            dv.setInt32(sp, format(o.format || 'bjdata'), true);

            if (o.encode !== undefined) dv.setInt32(sp + 4, o.encode ? 1 : 0, true);
            if (o.compression) dv.setUint32(sp + 8, (cp = cstr(o.compression)), true);
            if (o.level !== undefined) dv.setInt32(sp + 12, o.level, true);
            if (o.compressMin !== undefined) dv.setBigUint64(sp + 16, BigInt(o.compressMin), true);
            if (o.shuffle !== undefined) dv.setInt32(sp + 24, o.shuffle === true ? -1 : o.shuffle | 0, true);
            if (o.compact !== undefined) dv.setInt32(sp + 28, o.compact ? 1 : 0, true);
            if (o.keepOrder !== undefined) dv.setInt32(sp + 32, o.keepOrder ? 1 : 0, true);
            if (o.soa !== undefined) dv.setInt32(sp + 36, o.soa === 'row' ? 2 : o.soa ? 1 : 0, true);
            if (o.indent !== undefined) dv.setInt32(sp + 40, o.indent === '\t' ? -1 : o.indent | 0, true);
            if (o.floatDigits !== undefined) dv.setInt32(sp + 44, o.floatDigits, true);

            const out = M._jdai_save_buffer(v, sp, scratch);
            const n = u32(scratch);
            M._free(sp);

            if (cp) M._free(cp);
            if (!out) fail('save');

            const b = heap().slice(out, out + n);
            M._jdai_free_buffer(out);
            return b;
        }

        function owned(v, f) {
            try {
                return f(v);
            } finally {
                M._jdai_free(v);
            }
        }

        function codec(fn, method, bytes, arg) {
            const mp = cstr(method);
            const [p, n] = input(bytes);
            const out = fn(mp, p, n, arg, scratch);
            const len = u32(scratch);
            M._free(p);
            M._free(mp);

            if (!out) {
                throw new Error('jdai: ' + method + ': ' + M.UTF8ToString(M._jw_last_error()));
            }

            const b = heap().slice(out, out + len);
            M._free(out);
            return b;
        }

        // a read-only build (build.sh WRITERS=off) exports no writer
        const readOnly = typeof M._jdai_save_buffer !== 'function';
        const writer = (name, f) => (readOnly ? () => {
            throw new Error('jdai: ' + name + '() is not in this read-only build of jdai');
        } : f);

        const self = {
            NDArray: NDArray,
            readOnly: readOnly,
            module: M,
            heap: heap,
            threaded: !!opts.threads,
            version: M.UTF8ToString(M._jdai_version()),
            /** The thread count of jdai's parallel work (set it with a number) */
            threads: (n) => {
                if (n !== undefined) M._jw_set_threads(n);
                return M._jw_threads();
            },
            /** Parse (and JData-decode) JSON, BJData, UBJSON or MessagePack bytes. o: format, decode,
             *  order ('C' | 'F'), numericArrays, soa ('columns') */
            load: (bytes, o) => owned(parse(bytes, o), toJS),
            /** Serialize a value. o: format ('bjdata' by default, 'json', 'ubjson', 'msgpack'),
             *  compression ('zlib', 'gzip', 'lz4', 'lz4hc', 'lzma', 'lzip', 'xz', 'zstd'), level,
             *  compressMin, shuffle, compact, keepOrder, soa, indent, floatDigits, encode */
            save: writer('save', (value, o) => owned(fromJS(value), (v) => serialize(v, o))),
            /** JSON text of a value */
            dumps: writer('dumps', (value, o) => str2(self.save(value, Object.assign({ format: 'json' }, o)))),
            /** Convert bytes from one format or compression to another without making JavaScript
             *  values. o: from (the input format; auto by default) and save()'s options */
            convert: writer('convert', (bytes, o) => {
                o = o || {};
                return owned(parse(bytes, { format: o.from, decode: o.decode }), (v) => serialize(v, o));
            }),
            compress: writer('compress', (method, bytes, level) => codec(M._jw_compress, method, bytes, level | 0)),
            decompress: (method, bytes, size) => codec(M._jw_decompress, method, bytes, size | 0),
            open: (src, o) => openMmap(self, M, src, o || {})
        };

        function str2(b) {
            return td ? td.decode(b) : Buffer.from(b).toString('utf8');
        }

        return self;
    }

    // ---- reading parts of a File, Blob or URL through its JSON-Mmap table ----

    /** Several byte ranges ([offset, length] pairs) of a URL in as few requests as the server allows:
     *  multi-range requests (multipart/byteranges) of up to `batch` ranges, `parallel` at a time */
    async function fetchRanges(src, ranges, o) {
        const batch = o.batch || 180, parallel = o.parallel || 4;
        const out = new Array(ranges.length);
        const groups = [];

        for (let i = 0; i < ranges.length; i += batch) {
            groups.push([i, Math.min(ranges.length, i + batch)]);
        }

        const one = async ([i0, i1]) => {
            const spec = [];

            for (let i = i0; i < i1; i++) {
                spec.push(ranges[i][0] + '-' + (ranges[i][0] + ranges[i][1] - 1));
            }

            const r = await fetch(src, { headers: { Range: 'bytes=' + spec.join(',') } });

            if (!r.ok) {
                throw new Error('jdai: ' + src + ': HTTP ' + r.status);
            }

            const body = new Uint8Array(await r.arrayBuffer());
            const parts = [];                   // [start, bytes] of what the server sent
            const ct = r.headers.get('content-type') || '';
            const m = /multipart\/byteranges;\s*boundary=("?)([^";]+)\1/i.exec(ct);

            if (r.status === 200) {
                parts.push([0, body]);          // the whole file (a server that ignores ranges)
            } else if (!m) {
                const cr = /bytes\s+(\d+)-(\d+)/i.exec(r.headers.get('content-range') || '');
                parts.push([cr ? Number(cr[1]) : ranges[i0][0], body]);
            } else {
                // parts: --boundary, headers with Content-Range, a blank line, then exactly the bytes
                const td = new TextDecoder('latin1');
                let at = 0;

                for (;;) {
                    const hdrEnd = indexOfSeq(body, [13, 10, 13, 10], at);

                    if (hdrEnd < 0) {
                        break;
                    }

                    const hdr = td.decode(body.subarray(at, hdrEnd));
                    const cr = /content-range:\s*bytes\s+(\d+)-(\d+)/i.exec(hdr);

                    if (!cr) {
                        break;
                    }

                    const a = Number(cr[1]), n = Number(cr[2]) - a + 1;
                    parts.push([a, body.subarray(hdrEnd + 4, hdrEnd + 4 + n)]);
                    at = hdrEnd + 4 + n;
                }
            }

            for (let i = i0; i < i1; i++) {
                const [off, len] = ranges[i];
                const p = parts.find(([a, b]) => a <= off && off + len <= a + b.length);

                if (!p) {
                    throw new Error('jdai: ' + src + ': the server did not send bytes ' + off + '-' + (off + len - 1));
                }

                out[i] = p[1].subarray(off - p[0], off - p[0] + len);
            }
        };

        for (let g = 0; g < groups.length; g += parallel) {
            await Promise.all(groups.slice(g, g + parallel).map(one));
        }

        return out;
    }

    function indexOfSeq(b, seq, from) {
        for (let i = from; i + seq.length <= b.length; i++) {
            let k = 0;

            while (k < seq.length && b[i + k] === seq[k]) {
                k++;
            }

            if (k === seq.length) {
                return i;
            }
        }

        return -1;
    }

    function reader(src, o) {
        o = o || {};

        if (typeof Blob !== 'undefined' && src instanceof Blob) {
            const read = async (off, len) => new Uint8Array(await src.slice(off, off + len).arrayBuffer());
            return {
                size: async () => src.size,
                read: read,
                readMany: (ranges) => Promise.all(ranges.map(([off, len]) => read(off, len)))
            };
        }

        if (typeof src === 'string' || (typeof URL !== 'undefined' && src instanceof URL)) {
            let size;
            return {
                size: async () => {
                    if (size === undefined) {
                        const r = await fetch(src, { method: 'HEAD' });
                        size = Number(r.headers.get('content-length'));
                    }

                    return size;
                },
                read: async (off, len) => {
                    const r = await fetch(src, { headers: { Range: 'bytes=' + off + '-' + (off + len - 1) } });

                    if (!r.ok) {
                        throw new Error('jdai: ' + src + ': HTTP ' + r.status);
                    }

                    const b = new Uint8Array(await r.arrayBuffer());

                    if (r.status !== 206 && off + len < b.length) {
                        return b.subarray(off, off + len);     // the server ignored the range
                    }

                    return b;
                },
                readMany: (ranges) => fetchRanges(src, ranges, o)
            };
        }

        if (src && typeof src.read === 'function' && typeof src.size === 'function') {
            // a custom reader: { size(), read(offset, length), and optionally readMany(ranges) }
            if (!src.readMany) {
                src.readMany = (ranges) => Promise.all(ranges.map(([off, len]) => src.read(off, len)));
            }

            return src;
        }

        throw new Error('jdai: open() takes a File, a Blob, a URL or a { size, read } reader');
    }

    /** The JSON-Mmap table of a File, Blob or URL, read from its first bytes; get(path) reads one
     *  value by its locator. Files without a table are read whole on the first get() */
    async function openMmap(jd, M, src, o) {
        const r = reader(src, o);
        const size = await r.size();
        let n = Math.min(size, o.head || 16384);   // a table is usually a few hundred bytes; read more when it is longer
        let table = null, base = 0, json = false;

        for (;;) {
            const head = await r.read(0, n);
            const q = head.indexOf(0x22), s = head.indexOf(0x53);   // '"' (JSON) before 'S' (BJData)?
            json = o.format ? o.format === 'json' : q >= 0 && (s < 0 || q < s);
            const p = M._malloc(head.length || 1);
            jd.heap().set(head, p);
            const sp = M._malloc(16);
            const t = M._jw_mmap_table(p, head.length, json ? 1 : 0, sp, sp + 4);
            M._free(p);

            if (t) {
                const dv = new DataView(jd.heap().buffer);
                base = dv.getUint32(sp, true);
                const len = dv.getUint32(sp + 4, true);
                table = JSON.parse(new TextDecoder().decode(jd.heap().slice(t, t + len)));
                M._free(t);
                M._free(sp);
                break;
            }

            M._free(sp);

            if (n >= size || n >= (o.maxHead || (64 << 20))) {
                break;                          // no table
            }

            n = Math.min(size, n * 4);
        }

        const locators = new Map(), meta = {};

        for (const rec of table || []) {
            if (typeof rec[0] === 'string' && rec[0][0] === '$' && Array.isArray(rec[1])) {
                locators.set(rec[0], rec[1]);
            } else {
                meta[rec[0]] = rec[1];
            }
        }

        let whole = null;
        const fmt = json ? 'json' : 'bjdata';

        return {
            size: size,
            table: table,
            meta: meta,
            /** The paths the table locates */
            paths: () => Array.from(locators.keys()),
            /** The top-level member names the table locates ("$.name" or "$['name']") */
            keys: () => Array.from(locators.keys()).map((k) => {
                let m = /^\$\.([^.[\]']+)$/.exec(k) || /^\$\['((?:[^']|\\')*)'\]$/.exec(k);
                return m ? m[1] : null;
            }).filter((k) => k !== null),
            /** The byte range [offset, length] of a path in the file, or null */
            locate: (path) => {
                const e = locators.get(path);
                return e ? [base + e[0] - 1, e[1]] : null;
            },
            /** A chunked array member (JData _ArrayChunks_, with an _ArrayChunkIndex_), for reading
             *  regions and slices: see chunkedArray. co: cacheBytes, mergeGap, batch, pool */
            chunked: (path, co) => chunkedArray(jd, M, r, locators, base, memberPath(path), co || {}),
            /** The value at a path ("$.name", or a plain member name), read and decoded alone */
            get: async (path, lo) => {
                path = memberPath(path);

                const e = locators.get(path);

                if (e) {
                    return jd.load(await r.read(base + e[0] - 1, e[1]), Object.assign({ format: fmt }, lo));
                }

                if (!whole) {
                    whole = jd.load(await r.read(0, size), lo);
                }

                return lookup(whole, path);
            }
        };
    }

    function memberPath(path) {
        if (path[0] === '$') {
            return path;
        }

        return /^[A-Za-z_][A-Za-z0-9_]*$/.test(path) ? '$.' + path : "$['" + path.replace(/'/g, "\\'") + "']";
    }

    const numbers = (v) => (v === null || v === undefined ? [] : typeof v === 'number' ? [v]
        : Array.from(v.data !== undefined ? v.data : v, Number));

    /**
     * A chunked N-D array in a file, read tile by tile: its annotation comes from the bytes of the
     * member without its payload, the places of its chunks from its _ArrayChunkIndex_, and each
     * region or slice asked for fetches (in as few range requests as it can) and decodes only the
     * chunks it meets. Decoded tiles are kept (up to co.cacheBytes, 256 MiB by default), so reading
     * the next slice of the same tiles needs no fetch. With co.pool (jdai.pool()), the coded tiles
     * are decoded in parallel by its workers. stats.decodeMs adds up the time each tile took to
     * decode (in a pool, the work of all its workers); stats.decodeWallMs is the time the decoding
     * of each fetch took, start to end (loads that run at the same time count both).
     */
    async function chunkedArray(jd, M, r, locators, base, path, co) {
        const a = locators.get(path), z = locators.get(path + '._ArrayZipData_');

        if (!a || !z) {
            throw new Error('jdai: ' + path + ' is not located by the file\'s JSON-Mmap table, or has no payload');
        }

        const a0 = base + a[0] - 1, a1 = a0 + a[1], z0 = base + z[0] - 1, z1 = z0 + z[1];
        const [head, tail] = await r.readMany([[a0, z0 - a0], [z1, a1 - z1]]);
        const bytes = new Uint8Array(head.length + 1 + tail.length);
        bytes.set(head, 0);
        bytes[head.length] = 0x5a;              // 'Z': the payload left out
        bytes.set(tail, head.length + 1);
        const ann = jd.load(bytes, { format: 'bjdata', decode: false });
        const shape = numbers(ann._ArraySize_), dtype = String(ann._ArrayType_);
        const order = String(ann._ArrayOrder_ || 'r')[0].toLowerCase();
        const index = numbers(ann._ArrayChunkIndex_);
        const method = String(ann._ArrayZipType_ || '');
        const shuffle = Number(ann._ArrayShuffle_ || 0);
        let cs = numbers(ann._ArrayChunks_);

        if (!ann._ArrayChunks_ || index.length < 2) {
            throw new Error('jdai: ' + path + ' has no _ArrayChunks_ with an _ArrayChunkIndex_');
        }

        if (order === 'c' || order === 'f' || ann._ArrayIsComplex_ || ann._ArrayIsSparse_) {
            throw new Error('jdai: chunked reading takes real, dense, row-major arrays');
        }

        const nd = shape.length, es = SIZEOF[DTYPES.indexOf(dtype)];
        const Ctor = CTORS[DTYPES.indexOf(dtype)];
        cs = shape.map((d, k) => Math.max(1, Math.min(k < cs.length ? cs[k] : d, d)));
        const count = shape.map((d, k) => Math.ceil(d / cs[k]));
        const ntiles = count.reduce((x, y) => x * y, 1);

        if (index.length !== ntiles + 1) {
            throw new Error('jdai: ' + path + ': ' + (index.length - 1) + ' chunks indexed, ' + ntiles + ' expected');
        }

        if (index[ntiles] !== z[1] - 1) {       // the last entry is the end of the list
            throw new Error('jdai: ' + path + ': the _ArrayChunkIndex_ is not the one of its chunks');
        }

        const cache = new Map();                // tile -> { data } or { value } (a constant tile)
        const pending = new Map();              // tile -> its decode in flight
        const limit = co.cacheBytes || (256 << 20);
        const stats = { requests: 0, ranges: 0, fetched: 0, tiles: 0, constants: 0, decodeMs: 0, decodeWallMs: 0 };
        let cached = 0, scratchIn = 0, scratchInN = 0, scratchOut = 0, scratchOutN = 0;

        const origin = (c) => {
            const o = new Array(nd), e = new Array(nd);

            for (let k = nd - 1; k >= 0; k--) {
                const t = c % count[k];
                c = Math.floor(c / count[k]);
                o[k] = t * cs[k];
                e[k] = Math.min(cs[k], shape[k] - o[k]);
            }

            return [o, e];
        };

        const meeting = (lo, hi) => {
            const t0 = lo.map((x, k) => Math.floor(x / cs[k])), t1 = hi.map((x, k) => Math.ceil(x / cs[k]));
            const list = [];
            const walk = (k, c) => {
                if (k === nd) {
                    list.push(c);
                    return;
                }

                for (let t = t0[k]; t < t1[k]; t++) {
                    walk(k + 1, c * count[k] + t);
                }
            };
            walk(0, 0);
            return list;
        };

        const remember = (c, entry) => {
            cache.set(c, entry);
            cached += entry.data ? entry.data.byteLength : 0;

            for (const [k, v] of cache) {       // the least recently used first
                if (cached <= limit) {
                    break;
                }

                if (k !== c) {
                    cache.delete(k);
                    cached -= v.data ? v.data.byteLength : 0;
                }
            }
        };

        const decode = (c, b) => {
            const [, ext] = origin(c);
            const numel = ext.reduce((x, y) => x * y, 1);
            stats.tiles++;

            if (b[0] !== 0x5b) {                // not '[': a constant chunk (a number)
                stats.constants++;
                return { value: Number(jd.load(b, { format: 'bjdata', decode: false })) };
            }

            const t = performance.now();

            if (scratchInN < b.length) {
                if (scratchIn) M._free(scratchIn);
                scratchIn = M._malloc((scratchInN = b.length));
            }

            if (scratchOutN < numel * es) {
                if (scratchOut) M._free(scratchOut);
                scratchOut = M._malloc((scratchOutN = numel * es));
            }

            jd.heap().set(b, scratchIn);
            const mp = jdCstr(jd, M, method), tp = jdCstr(jd, M, dtype);
            const rc = M._jw_chunk_decode(scratchIn, b.length, mp, tp, shuffle, numel, scratchOut);
            M._free(mp);
            M._free(tp);

            if (rc !== 0) {
                throw new Error('jdai: ' + path + ' chunk ' + c + ': ' + M.UTF8ToString(M._jw_last_error()));
            }

            const data = new Ctor(jd.heap().slice(scratchOut, scratchOut + numel * es).buffer);
            stats.decodeMs += performance.now() - t;
            return { data: data };
        };

        /** The same in a worker of co.pool (a copy of the coded bytes goes there) */
        const decodeInPool = async (c, b) => {
            const [, ext] = origin(c);
            const numel = ext.reduce((x, y) => x * y, 1);
            stats.tiles++;
            let m;

            try {
                m = await co.pool.decode(b.slice(), method, dtype, es, shuffle, numel);
            } catch (e) {
                throw new Error('jdai: ' + path + ' chunk ' + c + ': ' + e.message);
            }

            stats.decodeMs += m.ms;
            remember(c, { data: new Ctor(m.data) });
        };

        /** Fetch and decode the tiles not yet cached; adjacent chunks share one range */
        const load = async (list) => {
            const want = list.filter((c) => !cache.has(c) && !pending.has(c)).sort((x, y) => x - y);

            if (want.length) {
                const ranges = [], members = [];

                for (const c of want) {
                    const off = z0 + index[c], len = index[c + 1] - index[c];
                    const last = ranges[ranges.length - 1];

                    if (last && last[0] + last[1] + (co.mergeGap || 0) >= off) {
                        last[1] = off + len - last[0];
                        members[members.length - 1].push(c);
                    } else {
                        ranges.push([off, len]);
                        members.push([c]);
                    }
                }

                const job = (async () => {
                    const got = await r.readMany(ranges);
                    stats.requests += Math.ceil(ranges.length / (co.batch || 180));
                    stats.ranges += ranges.length;

                    const work = [], t0 = performance.now();

                    got.forEach((buf, g) => {
                        stats.fetched += buf.length;

                        for (const c of members[g]) {
                            const at = z0 + index[c] - ranges[g][0];
                            const b = buf.subarray(at, at + index[c + 1] - index[c]);

                            if (co.pool && b[0] === 0x5b) {
                                work.push(decodeInPool(c, b));   // coded tiles: in parallel
                            } else {
                                remember(c, decode(c, b));
                            }
                        }
                    });

                    await Promise.all(work);
                    stats.decodeWallMs += performance.now() - t0;
                })();

                for (const c of want) {
                    pending.set(c, job);
                }

                try {
                    await job;
                } finally {
                    for (const c of want) {
                        pending.delete(c);
                    }
                }
            }

            await Promise.all(list.filter((c) => pending.has(c)).map((c) => pending.get(c)));
        };

        /** [lo, hi) as a typed array (row-major, extent hi - lo) */
        const region = async (lo, hi) => {
            lo = lo.map((x, k) => Math.max(0, Math.min(shape[k], x)));
            hi = hi.map((x, k) => Math.max(lo[k], Math.min(shape[k], x)));
            const ext = hi.map((x, k) => x - lo[k]);
            const out = new Ctor(ext.reduce((x, y) => x * y, 1));
            const list = meeting(lo, hi);
            await load(list);

            for (const c of list) {
                const e = cache.get(c);

                if (!e) {
                    throw new Error('jdai: ' + path + ': chunk ' + c + ' was not loaded (cache too small?)');
                }

                cache.delete(c);                // most recently used
                cache.set(c, e);
                const [o, te] = origin(c);
                const s0 = o.map((x, k) => Math.max(x, lo[k])), s1 = o.map((x, k) => Math.min(x + te[k], hi[k]));
                const run = s1[nd - 1] - s0[nd - 1];
                const idx = s0.slice();

                // every run along the last dimension of the tile's part inside the region
                for (;;) {
                    let src = 0, dst = 0;

                    for (let k = 0; k < nd; k++) {
                        src = src * te[k] + (idx[k] - o[k]);
                        dst = dst * ext[k] + (idx[k] - lo[k]);
                    }

                    if (e.data) {
                        if (run === 1) {
                            out[dst] = e.data[src];
                        } else {
                            out.set(e.data.subarray(src, src + run), dst);
                        }
                    } else {
                        out.fill(e.value, dst, dst + run);
                    }

                    let k = nd - 2;

                    while (k >= 0 && ++idx[k] >= s1[k]) {
                        idx[k] = s0[k];
                        k--;
                    }

                    if (k < 0) {
                        break;
                    }
                }
            }

            return new NDArray(out, ext, dtype, 'C');
        };

        return {
            path: path,
            shape: shape,
            dtype: dtype,
            chunks: cs,
            grid: count,
            method: method,
            shuffle: shuffle,
            annotation: ann,
            stats: stats,
            /** The tiles a region [lo, hi) meets */
            tilesOf: meeting,
            /** Whether every tile of [lo, hi) is decoded and kept */
            isCached: (lo, hi) => meeting(lo, hi).every((c) => cache.has(c)),
            /** Fetch and decode the tiles of [lo, hi) ahead of time */
            prefetch: (lo, hi) => load(meeting(lo, hi)),
            region: region,
            /** The 2-D slice at index i of dimension axis (of a 3-D array), as an NDArray of the other
             *  two dimensions in order */
            slice: async (axis, i) => {
                const lo = shape.map(() => 0), hi = shape.slice();
                lo[axis] = i;
                hi[axis] = i + 1;
                const v = await region(lo, hi);
                v.shape = v.shape.filter((d, k) => k !== axis);
                return v;
            },
            /** Bytes of decoded tiles kept */
            cachedBytes: () => cached,
            clearCache: () => {
                cache.clear();
                cached = 0;
            }
        };
    }

    function jdCstr(jd, M, s) {
        const b = new TextEncoder().encode(s);
        const p = M._malloc(b.length + 1);
        jd.heap().set(b, p);
        jd.heap()[p + b.length] = 0;
        return p;
    }

    function lookup(v, path) {
        const re = /\.([^.[\]']+)|\['((?:[^']|\\')*)'\]|\[(\d+)\]/g;
        let m;
        re.lastIndex = 1;

        while (v !== undefined && v !== null && (m = re.exec(path))) {
            v = m[3] !== undefined ? v[Number(m[3])] : v[m[1] !== undefined ? m[1] : m[2].replace(/\\'/g, "'")];
        }

        return v;
    }

    return { init: init, pool: pool, NDArray: NDArray };
});

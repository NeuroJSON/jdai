// Tests of the WebAssembly build: node test/run.js FIXTURES [mt]
//  - the codecs decode the reference streams of zlib, zmat, xz-utils and zstd back to their inputs,
//    and refuse what refused.txt lists
//  - convert() gives the same bytes as the native jdaiconv (make_fixtures.sh) for every reference file
//  - the synthetic volume loads the same from every compression, from chunks, and part by part
//    through its JSON-Mmap table (.pmat, .jmat), reading only the bytes of the values asked for
//  - JavaScript values survive save() and load()
'use strict';
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const jdai = require('../dist/jdai-api.js');

const fix = process.argv[2];
const mt = process.argv[3] === 'mt';
const ref = path.join(__dirname, '../../../tests/reference');
let passed = 0, failed = 0;

async function test(name, f) {
    try {
        await f();
        passed++;
    } catch (e) {
        failed++;
        console.log('FAIL ' + name + ': ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join('\n') : e));
    }
}

const same = (a, b) => a.length === b.length && Buffer.compare(Buffer.from(a), Buffer.from(b)) === 0;

(async () => {
    const t0 = Date.now();
    const jd = await jdai.init({ threads: mt });
    console.log('jdai ' + jd.version + (mt ? ' (threads: ' + jd.threads() + ')' : ' (one thread)'));

    // ---- codecs on reference streams ----
    const inputs = {};

    for (const f of fs.readdirSync(path.join(ref, 'python-zlib/codec')).filter((f) => f.endsWith('.in'))) {
        inputs[f.slice(0, -3)] = fs.readFileSync(path.join(ref, 'python-zlib/codec', f));
    }

    const streams = [];
    const add = (dir, re, method) => {
        for (const f of fs.readdirSync(path.join(ref, dir))) {
            const m = re.exec(f);

            if (m) {
                streams.push({ file: path.join(ref, dir, f), name: m[1], method: typeof method === 'function' ? method(m) : method });
            }
        }
    };
    add('python-zlib/codec', /^(\w+)\.zlib-\d$/, 'zlib');
    add('python-zlib/codec', /^(\w+)\.gz$/, 'gzip');
    add('zmat/codec', /^(\w+)\.(zlib|gzip|lz4|lz4hc|lzip|lzma|xz|zstd)$/, (m) => m[2]);
    add('xz-utils/codec', /^(\w+)\.(lzma|xz)$/, (m) => m[2]);
    add('xz-utils/codec', /^(\w+)\.lz$/, 'lzip');
    add('zstd/codec', /^(\w+)\.[\w]+\.zst$/, 'zstd');

    const refused = new Set(fs.readFileSync(path.join(ref, 'zmat/codec/refused.txt'), 'utf8').split('\n')
        .filter((l) => / refused/.test(l)).map((l) => 'zmat/codec/' + l.split(' ')[0]));
    let ncodec = 0;

    for (const s of streams) {
        await test('decompress ' + s.file, () => {
            const raw = fs.readFileSync(s.file);
            const rel = path.relative(ref, s.file);
            const want = inputs[s.name];

            if (refused.has(rel) || !want) {
                return;                         // zmat refuses empty input; multi.zst has no .in
            }

            if (rel.startsWith('zmat/') && s.method === 'xz') {
                // zmat's xz streams carry an invalid stream-header checksum: native jdai and the xz
                // tool refuse them too (tests/test_codec.cpp)
                assert.throws(() => jd.decompress('xz', raw), /xz/);
                return;
            }

            const got = jd.decompress(s.method, raw, want.length);
            assert.ok(same(got, want), s.method + ': ' + got.length + ' bytes, ' + want.length + ' expected');
            ncodec++;
        });
    }

    for (const m of ['zlib', 'gzip', 'lz4', 'lz4hc', 'lzma', 'lzip', 'xz', 'zstd']) {
        await test('compress round trip ' + m, () => {
            for (const name of Object.keys(inputs)) {
                const z = jd.compress(m, inputs[name]);
                assert.ok(same(jd.decompress(m, z, inputs[name].length), inputs[name]), name);
            }
        });
    }

    // ---- convert() == native jdaiconv ----
    const nat = path.join(fix, 'native');
    let nconv = 0;
    const sources = [];

    for (const d of ['led-bjdata/bjdata', 'python-msgpack/msgpack']) {
        for (const f of fs.readdirSync(path.join(ref, d))) {
            if (/\.(bjd|json|msgpack)$/.test(f)) sources.push(path.join(ref, d, f));
        }
    }

    for (const src of sources) {
        const b = path.basename(src);
        const tag = path.basename(path.dirname(path.dirname(src))) + '_' + b;
        const from = b.endsWith('.json') ? 'json' : b.endsWith('.msgpack') ? 'msgpack' : 'bjdata';
        const cases = [[tag + '.json', { format: 'json' }], [tag + '.bjd', { format: 'bjdata' }],
            [tag + '.zstd.bjd', { format: 'bjdata', compression: 'zstd', shuffle: true, compressMin: 8 }]];

        for (const [out, o] of cases) {
            const want = path.join(nat, out);

            if (!fs.existsSync(want)) {
                continue;
            }

            await test('convert ' + b + ' -> ' + out, () => {
                const got = jd.convert(fs.readFileSync(src), Object.assign({ from: from }, o));
                let w = fs.readFileSync(want);

                if (o.format === 'json' && w[w.length - 1] === 10) {
                    w = w.subarray(0, w.length - 1);     // jdaiconv ends a JSON file with a newline
                }

                assert.ok(same(got, w), got.length + ' bytes, ' + w.length + ' expected');
                nconv++;
            });
        }
    }

    // ---- the synthetic volume ----
    const plain = jd.load(fs.readFileSync(path.join(fix, 'syn.bjd')));

    await test('synthetic volume shape', () => {
        assert.deepStrictEqual(plain.vol.shape, [96, 80, 48]);
        assert.strictEqual(plain.vol.dtype, 'double');
        assert.strictEqual(plain.labels.dtype, 'uint8');
        assert.strictEqual(plain.name, 'synthetic phantom µ');
        assert.deepStrictEqual(plain.meta, { unit: 'mm', ok: true, none: null });
        assert.deepStrictEqual(plain.seq.data ? Array.from(plain.seq.data) : plain.seq, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        const c = plain.vol.data[(48 * 80 * 48) + 40 * 48 + 24];
        assert.ok(c > 0.99 && c <= 1, 'centre ' + c);
    });

    const eqvol = (v) => {
        assert.deepStrictEqual(v.vol.shape, plain.vol.shape);
        assert.ok(same(new Uint8Array(v.vol.data.buffer), new Uint8Array(plain.vol.data.buffer)), 'vol differs');
        assert.ok(same(v.labels.data, plain.labels.data), 'labels differ');
    };

    for (const m of ['zlib', 'gzip', 'lz4', 'lz4hc', 'lzma', 'lzip', 'xz', 'zstd', 'chunks']) {
        await test('load syn.' + m + '.bjd', () => eqvol(jd.load(fs.readFileSync(path.join(fix, 'syn.' + m + '.bjd')))));
    }

    await test('save/load in every compression', () => {
        for (const m of ['zlib', 'gzip', 'lz4', 'lz4hc', 'lzma', 'lzip', 'xz', 'zstd']) {
            eqvol(jd.load(jd.save(plain, { compression: m, shuffle: true })));
        }

        eqvol(jd.load(jd.save(plain, { format: 'json', compression: 'zlib' })));
    });

    for (const ext of ['pmat', 'jmat']) {
        await test('JSON-Mmap ' + ext + ': members read alone', async () => {
            const file = path.join(fix, 'syn.' + ext);
            const fd = fs.openSync(file, 'r');
            let bytes = 0;
            const reader = {
                size: async () => fs.fstatSync(fd).size,
                read: async (off, len) => {
                    const b = Buffer.alloc(len);
                    fs.readSync(fd, b, 0, len, off);
                    bytes += len;
                    return new Uint8Array(b.buffer, b.byteOffset, len);
                }
            };
            const f = await jd.open(reader);
            assert.ok(f.table, 'no table');
            assert.deepStrictEqual(f.keys().sort(), ['affine', 'labels', 'meta', 'name', 'seq', 'vol']);
            const head = bytes;
            const name = await f.get('name');
            assert.strictEqual(name, plain.name);
            const lab = await f.get('$.labels');
            assert.ok(same(lab.data, plain.labels.data));
            assert.ok(bytes - head < f.size / 2, 'read ' + (bytes - head) + ' of ' + f.size + ' bytes for two members');
            const vol = await f.get('vol');
            assert.ok(same(new Uint8Array(vol.data.buffer), new Uint8Array(plain.vol.data.buffer)));
            assert.deepStrictEqual(await f.get('meta'), plain.meta);
            fs.closeSync(fd);
        });
    }

    await test('open() without a table reads the whole file', async () => {
        const b = fs.readFileSync(path.join(fix, 'syn.zstd.bjd'));
        const f = await jd.open({ size: async () => b.length, read: async (o, n) => b.subarray(o, o + n) });
        assert.strictEqual(f.table, null);
        assert.ok(same((await f.get('labels')).data, plain.labels.data));
        assert.deepStrictEqual(await f.get('$.meta.unit'), 'mm');
    });

    // ---- chunked arrays read tile by tile, here and in a pool of workers ----
    const blob = (f) => new Blob([fs.readFileSync(path.join(fix, f))]);
    const sub = (a, shape, lo, hi) => {        // [lo, hi) of a row-major 3-D typed array
        const out = new a.constructor((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]));
        let k = 0;
        for (let x = lo[0]; x < hi[0]; x++) for (let y = lo[1]; y < hi[1]; y++) for (let z = lo[2]; z < hi[2]; z++)
            out[k++] = a[(x * shape[1] + y) * shape[2] + z];
        return out;
    };
    const boxes = [[[0, 0, 0], [96, 80, 48]], [[10, 5, 3], [77, 61, 40]], [[47, 0, 0], [48, 80, 48]], [[0, 0, 30], [96, 80, 31]]];
    const checkChunked = async (c, whole, f) => {
        for (const [lo, hi] of boxes) {
            const r = await c.region(lo, hi);
            assert.deepStrictEqual(r.shape, hi.map((x, k) => x - lo[k]), f);
            assert.ok(same(new Uint8Array(r.data.buffer), new Uint8Array(sub(whole.data, whole.shape, lo, hi).buffer)), f + ' region ' + lo + '-' + hi);
        }

        const s = await c.slice(1, 40);
        assert.deepStrictEqual(s.shape, [96, 48]);
        assert.ok(same(new Uint8Array(s.data.buffer), new Uint8Array(sub(whole.data, whole.shape, [0, 40, 0], [96, 41, 48]).buffer)));
    };
    let pool = null;

    await test('jdai.pool() starts its workers', async () => {
        pool = await jdai.pool({ workers: 3, script: path.join(__dirname, '../dist', mt ? 'jdai-mt.js' : 'jdai.js'),
                                 exportName: mt ? 'createJdaiMt' : 'createJdai' });
        assert.strictEqual(pool.size, 3);
    });

    for (const [file, member] of [['syn.tiles.bjd', 'vol'], ['labels.lac.bjd', 'labels'], ['labels.slac.bjd', 'labels']]) {
        for (const usePool of [false, true]) {
            await test('chunked() ' + file + (usePool ? ' in a pool' : ''), async () => {
                if (usePool && !pool) throw new Error('no pool');
                const f = await jd.open(blob(file));
                const c = await f.chunked(member, usePool ? { pool: pool } : {});
                assert.deepStrictEqual(c.shape, [96, 80, 48]);
                assert.strictEqual(c.method, { 'syn.tiles.bjd': 'zstd', 'labels.lac.bjd': 'labelac', 'labels.slac.bjd': 'slabelac' }[file]);
                await checkChunked(c, plain[member], file);
                assert.ok(c.stats.tiles > 0 && c.stats.tiles <= c.grid.reduce((x, y) => x * y, 1), 'tiles ' + c.stats.tiles);
                if (file !== 'syn.tiles.bjd') assert.ok(c.stats.constants > 0, 'no constant tiles');
            });
        }
    }

    await test('a pool reports a bad chunk as an error', async () => {
        if (!pool) throw new Error('no pool');
        await assert.rejects(pool.decode(new Uint8Array([0x5b, 0x24, 0x55, 0x23, 0x55, 0x03, 1, 2, 3]), 'labelac', 'uint8', 1, 0, 64),
                             /labelac/);
        const ok = await pool.decode(new Uint8Array([0x5b, 0x24, 0x55, 0x23, 0x55, 0x01, 0x00]), 'zlib', 'uint8', 1, 0, 1)
            .then(() => 'decoded', (e) => e.message);
        assert.ok(typeof ok === 'string');      // a second job still gets an answer
        pool.close();
        await assert.rejects(pool.decode(new Uint8Array([0x5b]), 'zlib', 'uint8', 1, 0, 1), /closed/);
    });

    // ---- JavaScript values ----
    await test('JS values round trip', () => {
        const v = {
            s: 'héllo \u{1F600}', n: 3.25, i: -7, big: 2n ** 60n, neg: -(2n ** 62n), t: true, f: false, z: null,
            list: [1, 'two', [3, { four: 4 }]], empty: [], obj: {},
            f32: new Float32Array([1.5, -2.5]), u16: new Uint16Array([1, 65535]), i64: new BigInt64Array([-1n, 5n]),
            m: new jd.NDArray(new Int32Array([1, 2, 3, 4, 5, 6]), [2, 3], 'int32'),
            c: new jd.NDArray(new Float64Array([1, 2, 3, 4]), [2], 'double', 'C', true)
        };

        for (const fmt of ['bjdata', 'json', 'msgpack', 'ubjson']) {
            const w = jd.load(jd.save(v, { format: fmt }), { format: fmt });
            assert.strictEqual(w.s, v.s, fmt);
            assert.strictEqual(w.n, 3.25);
            assert.strictEqual(w.i, -7);
            assert.strictEqual(w.big, 2n ** 60n, fmt + ' big');
            assert.strictEqual(w.neg, -(2n ** 62n), fmt + ' neg');
            assert.deepStrictEqual([w.t, w.f, w.z], [true, false, null]);
            assert.deepStrictEqual(w.list, [1, 'two', [3, { four: 4 }]]);
            assert.deepStrictEqual(w.obj, {});
            assert.deepStrictEqual(Array.from(w.f32.data || w.f32), [1.5, -2.5], fmt + ' f32');
            assert.deepStrictEqual(w.m.shape, [2, 3], fmt + ' m');
            assert.deepStrictEqual(Array.from(w.m.data), [1, 2, 3, 4, 5, 6]);
            assert.strictEqual(w.c.complex, true, fmt + ' complex');
            assert.deepStrictEqual(Array.from(w.c.data), [1, 2, 3, 4]);
        }

        assert.strictEqual(jd.dumps({ a: [1, 2] }), '{"a":[1,2]}');
    });

    await test('errors are thrown, not crashes', () => {
        assert.throws(() => jd.load(new Uint8Array([0x5b, 0x24])), /jdai/);
        assert.throws(() => jd.decompress('zstd', new Uint8Array([1, 2, 3])), /zstd/);
        assert.throws(() => jd.compress('nope', new Uint8Array(4)), /unknown/);
        assert.ok(jd.load('[1,2]').length === 2);   // still usable
    });

    console.log(ncodec + ' reference streams, ' + nconv + ' native conversions matched');
    console.log((failed ? failed + ' of ' + (passed + failed) + ' tests FAILED' : 'all ' + passed + ' tests passed') + ' in ' + (Date.now() - t0) + ' ms');
    process.exit(failed ? 1 : 0);
})();

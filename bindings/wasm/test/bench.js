// Speed of the WebAssembly build against jda (pure JavaScript; in Node.js its zlib is Node's own,
// native zlib): node test/bench.js JDA_CJS BJD_CJS [repeats]
// A smooth 256x256x128 double volume (64 MiB) and a uint8 label volume (8 MiB), saved to and loaded
// from BJData with each codec (byte-shuffled); the best of the repeats, in ms.
'use strict';
const jdai = require('../dist/jdai-api.js');
const jda = require(process.argv[2]);
const bjd = require(process.argv[3]);
const reps = Number(process.argv[4] || 3);

function best(f) {
    let t = Infinity, r;

    for (let i = 0; i < reps; i++) {
        const t0 = process.hrtime.bigint();
        r = f();
        t = Math.min(t, Number(process.hrtime.bigint() - t0) / 1e6);
    }

    return [t, r];
}

async function bestAsync(f) {
    let t = Infinity, r;

    for (let i = 0; i < reps; i++) {
        const t0 = process.hrtime.bigint();
        r = await f();
        t = Math.min(t, Number(process.hrtime.bigint() - t0) / 1e6);
    }

    return [t, r];
}

(async () => {
    const st = await jdai.init();
    const mt = await jdai.init({ threads: true });
    const nx = 256, ny = 256, nz = 128;
    const vol = new Float64Array(nx * ny * nz), lab = new Uint8Array(nx * ny * nz);

    for (let i = 0, p = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++, p++) {
                const x = i / nx - 0.5, y = j / ny - 0.5, z = k / nz - 0.5;
                vol[p] = Math.exp(-8 * (x * x + y * y + z * z)) * (1 + 0.01 * Math.sin(i + j + k));
                lab[p] = (vol[p] * 7) | 0;
            }
        }
    }

    const shape = [nx, ny, nz];
    const jv = { vol: new jda.NDArray(vol, shape, 'double'), labels: new jda.NDArray(lab, shape, 'uint8') };
    const wv = { vol: new st.NDArray(vol, shape, 'double'), labels: new st.NDArray(lab, shape, 'uint8') };
    const rows = [];
    const row = (what, a, b, c) => rows.push([what, a, b, c]);
    const f = (t) => (t === null ? '-' : t.toFixed(0));

    console.log('jdai ' + st.version + '; WebAssembly threads: ' + mt.threads() + '; 72 MiB of arrays; best of ' + reps + ' (ms)\n');

    for (const m of ['zlib', 'lz4', 'zstd', 'lzma']) {
        const o = { compression: m, shuffle: true };
        const jdaok = m === 'zlib' || m === 'lz4';
        const [tj, bj] = jdaok ? best(() => jda.savebj(jv, Object.assign({ bjd: bjd }, o))) : [null, null];
        const [ts, bs] = best(() => st.save(wv, o));
        const [tm] = best(() => mt.save(wv, o));
        row('save ' + m + (bs ? ' (' + (bs.length / 1048576).toFixed(1) + ' MiB)' : ''), tj, ts, tm);

        let ta = null;

        if (m === 'zlib') {
            [ta] = await bestAsync(() => jda.savebjAsync(jv, Object.assign({ bjd: bjd }, o)));
            row('  jda savebjAsync (zlibmt, 4 libuv threads)', ta, null, null);
        }

        const [lj, vj] = jdaok ? best(() => jda.loadbj(bs, { bjd: bjd })) : [null, null];
        const [ls, vs] = best(() => st.load(bs));
        const [lm] = best(() => mt.load(bs));
        row('load ' + m, lj, ls, lm);

        if (m === 'zlib') {
            const [la] = await bestAsync(() => jda.loadbjAsync(bs, { bjd: bjd }));
            row('  jda loadbjAsync (zlibmt)', la, null, null);
        }

        // the two decoders agree, and jdai reads what jda wrote
        if (vj && Buffer.compare(Buffer.from(vj.vol.data.buffer, vj.vol.data.byteOffset, vj.vol.data.byteLength),
            Buffer.from(vs.vol.data.buffer)) !== 0) {
            throw new Error(m + ': jda and jdai disagree');
        }

        if (bj) {
            const x = st.load(bj);

            if (Buffer.compare(Buffer.from(x.vol.data.buffer), Buffer.from(vol.buffer)) !== 0) {
                throw new Error(m + ': jdai cannot read jda\'s file');
            }
        }
    }

    const raw = st.save(wv);
    row('load uncompressed (' + (raw.length / 1048576).toFixed(0) + ' MiB)', best(() => jda.loadbj(raw, { bjd: bjd }))[0],
        best(() => st.load(raw))[0], best(() => mt.load(raw))[0]);

    const w = [Math.max(...rows.map((r) => r[0].length)), 10, 16, 16];
    const line = (r) => r.map((c, i) => (i ? String(c).padStart(w[i]) : String(c).padEnd(w[0]))).join('  ');
    console.log(line(['', 'jda', 'jdai wasm (1)', 'jdai wasm (mt)']));

    for (const r of rows) {
        console.log(line([r[0], f(r[1]), f(r[2]), f(r[3])]));
    }

    process.exit(0);
})();

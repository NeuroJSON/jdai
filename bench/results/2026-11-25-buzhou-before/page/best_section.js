// ---- best of each format (bench_best) ----
if (D.best) {
  const B = D.best.rows;   // [payload, family, engine, op, ms|null, bytes, status]
  const PAY = [['float_arrays', 'Float arrays', '8 × 2048² float64, 256 MiB'], ['int_arrays', 'Integer arrays', '8 × 2048² int32'],
    ['complex_arrays', 'Complex arrays', '4 × 1024² complex128'], ['many_small', 'Many small arrays', '10 000 × 100 float64'],
    ['table', 'Table', '1M rows, 7 columns'], ['citm_catalog', 'citm.json', 'a tree, 0.5 MB'], ['canada', 'canada.json', 'a tree of numbers, 2 MB'],
    ['largebj', 'largebj', '11 351 records, 25 MB']].filter(p => B.some(r => r[0] === p[0]));
  const FAM = [['jdai', 'jdai'], ['npz', 'npz'], ['hdf5', 'HDF5'], ['arrow', 'Arrow IPC'], ['parquet', 'Parquet'], ['msgpack', 'MessagePack'], ['json', 'JSON parsers'], ['bjdata', 'bjdata']];
  const OPS = [['load_all+use', 'Load all + use'], ['load_all', 'Load all (lazy where offered)'], ['read_one+use', 'Read one + use'], ['read_one', 'Read one'],
    ['read_small', 'Read the small member'], ['update_one', 'Update one'], ['update_small', 'Update the small member'], ['save', 'Save'], ['size', 'File size']];
  const OPDESC = {load_all: 'the whole file into numpy arrays and Python objects (views where the format makes them)', 'load_all+use': 'loaded, then every array summed, so a view\'s pages are read too (table and documents: the load alone)',
    read_one: 'one array, column or document path (citm: $.performances[121]; canada: $.features[0].geometry.coordinates[240]; largebj: $[5675])', 'read_one+use': 'one array, then summed (table and documents: the read alone)', read_small: 'the short string stored beside the arrays',
    update_one: 'one array, column or path replaced by a new value of the same shape', update_small: 'the short string replaced', save: 'the whole payload written', size: 'bytes on disk after saving (the smallest engine of each family)'};
  const ENG = {jdai_pmat: 'jdai .pmat', jdai_pmat_view: 'jdai .pmat, views', jdai_pmat_lz4: 'jdai .pmat lz4', jdai_pmat_lz4_shuffle: 'jdai .pmat lz4+shuffle',
    jdai_pmat_zstd: 'jdai .pmat zstd', jdai_pmat_zstd_shuffle: 'jdai .pmat zstd+shuffle', jdai_pmat_zlib_shuffle: 'jdai .pmat zlib+shuffle', jdai_jmat_zstd_shuffle: 'jdai .jmat zstd+shuffle',
    jdai_jmat: 'jdai .jmat', jdai_msgpack: 'jdai MessagePack', npz: 'npz', npz_compressed: 'npz compressed', hdf5: 'HDF5', hdf5_gzip: 'HDF5 gzip', hdf5_lz4: 'HDF5 lz4',
    hdf5_zstd: 'HDF5 zstd', hdf5_blosc2_lz4: 'HDF5 Blosc2 lz4', hdf5_blosc2_zstd: 'HDF5 Blosc2 zstd', arrow_ipc: 'Arrow IPC', arrow_ipc_lz4: 'Arrow IPC lz4',
    arrow_ipc_zstd: 'Arrow IPC zstd', parquet_snappy: 'Parquet snappy', parquet_zstd: 'Parquet zstd', msgpack: 'msgpack', ormsgpack_msgpack: 'ormsgpack',
    msgspec_msgpack: 'msgspec msgpack', orjson_numpy: 'orjson (numpy)', orjson: 'orjson', msgspec: 'msgspec JSON', simdjson: 'pysimdjson', json: 'json (stdlib)', bjdata: 'bjdata'};
  const en = e => ENG[e] || e.replace(/_/g, ' ');
  const cells = (pay, op) => { const c = cells0(pay, op);   // no arrays to use (table, documents): the plain operation
    return c.length || !op.endsWith('+use') ? c : cells0(pay, op.slice(0, -4)); };
  const cells0 = (pay, op) => op === 'size'
    ? B.filter(r => r[0] === pay && r[3] === 'save' && r[4] != null).map(r => ({fam: r[1], e: r[2], v: r[5], st: ''}))
    : B.filter(r => r[0] === pay && r[3] === op && r[4] != null).map(r => ({fam: r[1], e: r[2], v: r[4], st: r[6]}));
  const fmtV = (v, op) => op === 'size' ? fmtMB(v) : fmtT(v);
  const ratio = (v, j, op) => { if (!j) return ''; const x = v / j; const w = op === 'size' ? ['larger', 'smaller'] : ['slower', 'faster'];
    return x >= 1 ? `${x < 10 ? x.toFixed(1) : Math.round(x).toLocaleString('en')}× ${w[0]} than jdai` : `${1 / x < 10 ? (1 / x).toFixed(1) : Math.round(1 / x)}× ${w[1]} than jdai`; };
  const naWhy = (pay, fam) => { const r = B.find(x => x[0] === pay && x[1] === fam && x[3] === 'save' && x[6].startsWith('n/a')); return r ? r[6].slice(5) : ''; };
  const matrix = op => {
    const head = `<tr><th>payload</th>${FAM.map(([, t]) => `<th>${esc(t)}</th>`).join('')}</tr>`;
    const body = PAY.map(([pay, t, sub]) => {
      const cs = cells(pay, op);
      const bestIn = fam => cs.filter(c => c.fam === fam).sort((a, b) => a.v - b.v)[0];
      const j = bestIn('jdai');
      const all = FAM.map(([f]) => bestIn(f)).filter(Boolean);
      const top = all.length ? all.reduce((a, b) => b.v < a.v ? b : a) : null;
      const tds = FAM.map(([f]) => {
        const c = bestIn(f);
        if (!c) {
          const why = naWhy(pay, f);
          return `<td class="na${f === 'jdai' ? ' jc' : ''}">${why ? 'n/a: ' + esc(why) : '—'}</td>`;
        }
        const whole = /whole file/.test(c.st) ? '<span class="tag">whole file</span>' : '';
        const r = f === 'jdai' || !j ? '' : `<span class="r${c.v < j.v ? ' ahead' : ''}">${esc(ratio(c.v, j.v, op))}</span>`;
        return `<td class="${f === 'jdai' ? 'jc' : ''}${c === top ? ' fast' : ''}" title="${esc(en(c.e) + (c.st ? ' · ' + c.st : ''))}"><span class="t">${esc(fmtV(c.v, op))}</span><span class="e">${esc(en(c.e))}</span>${r}${whole}</td>`;
      }).join('');
      return `<tr><td>${esc(t)}<span class="e" style="font-weight:400">${esc(sub)}</span></td>${tds}</tr>`;
    }).join('');
    return `<p style="font-size:14px;margin:0 0 6px;color:var(--muted)">${esc(OPDESC[op])}</p><table class="mx"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  };
  selector('best-ops', [{opts: OPS}], s => { document.getElementById('best-matrix').innerHTML = matrix(s[0]); });
  const NICE = Object.fromEntries(OPS);
  selector('best-pay', [{opts: PAY.map(p => [p[0], p[1]])}], s => {
    const pay = s[0];
    const saved = Object.assign({}, NAMES);
    Object.assign(NAMES, ENG);              // this section's labels while its charts are drawn
    const html = OPS.map(([op, t]) => {
      const cs = cells(pay, op);
      return cs.length ? chart(t, cs.map(c => ({f: c.e, v: c.v, bytes: 0, note: c.st})), {size: op === 'size'}) : '';
    }).join('');
    Object.keys(NAMES).forEach(k => delete NAMES[k]);
    Object.assign(NAMES, saved);
    document.getElementById('best-charts').innerHTML = html;
    const engines = [...new Set(B.filter(r => r[0] === pay && !(r[3] === 'save' && r[6].startsWith('n/a'))).map(r => r[2]))];
    const ops = OPS.map(o => o[0]).filter(o => o !== 'size' && B.some(r => r[0] === pay && r[3] === o && r[4] != null));
    document.getElementById('best-table').innerHTML = table(['engine', ...ops.map(o => NICE[o] + ' (ms)'), 'MB', 'notes'], engines.map(e => {
      const rr = B.filter(r => r[0] === pay && r[2] === e);
      const sv = rr.find(r => r[3] === 'save');
      const notes = [...new Set(rr.map(r => r[6]).filter(Boolean))].join('; ');
      return [en(e), ...ops.map(o => { const r = rr.find(x => x[3] === o); return r && r[4] != null ? r[4].toPrecision(3) : '—'; }), sv && sv[5] ? (sv[5] / 1e6).toFixed(2) : '—', notes];
    }));
  });
}

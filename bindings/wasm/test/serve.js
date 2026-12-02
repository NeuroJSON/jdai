// A static file server for the browser tests: node test/serve.js PORT /url=dir ...
// HTTP Range requests, one or several (multipart/byteranges) as jdai's open() of a URL uses them, and the COOP/COEP headers that make a page
// cross-origin isolated (what the pthreads build needs: SharedArrayBuffer)
'use strict';
const http = require('http');
const fs = require('fs');
const path = require('path');
const port = Number(process.argv[2]);
const mounts = process.argv.slice(3).map((m) => m.split('='));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };

http.createServer((req, res) => {
    const url = decodeURIComponent(req.url.split('?')[0]);
    const m = mounts.find(([u]) => url === u || url.startsWith(u.endsWith('/') ? u : u + '/'));
    const file = m ? path.join(m[1], url.slice(m[0].length)) : null;
    if (!process.env.NO_ISOLATION) {          // NO_ISOLATION=1: as an ordinary web server (no COOP/COEP)
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    }
    res.setHeader('Accept-Ranges', 'bytes');

    if (!file || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
        res.writeHead(404);
        return res.end('not found');
    }

    const size = fs.statSync(file).size;
    const type = types[path.extname(file)] || 'application/octet-stream';
    const spec = /^bytes=(.+)$/.exec(req.headers.range || '');
    const many = spec ? spec[1].split(',').map((x) => /^\s*(\d+)-(\d*)\s*$/.exec(x)) : [];

    if (many.length > 1 && many.every(Boolean)) {
        // several ranges: multipart/byteranges, as Apache sends them
        const boundary = 'jdai' + Date.now().toString(16);
        const chunks = [];

        for (const m of many) {
            const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
            const buf = Buffer.alloc(b - a + 1);
            const fd = fs.openSync(file, 'r');
            fs.readSync(fd, buf, 0, buf.length, a);
            fs.closeSync(fd);
            chunks.push(Buffer.from('\r\n--' + boundary + '\r\nContent-type: ' + type + '\r\nContent-range: bytes ' + a + '-' + b + '/' + size + '\r\n\r\n'), buf);
        }

        chunks.push(Buffer.from('\r\n--' + boundary + '--\r\n'));
        const body = Buffer.concat(chunks);
        res.writeHead(206, { 'Content-Type': 'multipart/byteranges; boundary=' + boundary, 'Content-Length': body.length });
        return res.end(req.method === 'HEAD' ? undefined : body);
    }

    const r = many.length === 1 ? many[0] : null;

    if (r) {
        const a = Number(r[1]), b = r[2] ? Math.min(Number(r[2]), size - 1) : size - 1;
        res.writeHead(206, { 'Content-Type': type, 'Content-Length': b - a + 1, 'Content-Range': 'bytes ' + a + '-' + b + '/' + size });
        return req.method === 'HEAD' ? res.end() : fs.createReadStream(file, { start: a, end: b }).pipe(res);
    }

    res.writeHead(200, { 'Content-Type': type, 'Content-Length': size });
    return req.method === 'HEAD' ? res.end() : fs.createReadStream(file).pipe(res);
}).listen(port, '127.0.0.1', () => console.log('serving on http://127.0.0.1:' + port));

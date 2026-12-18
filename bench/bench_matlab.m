function bench_matlab(folder, repeats)
% bench_matlab: save/load timings of jsonlab with the jdai backend, jsonlab's own .m code, and
% MATLAB's/Octave's save formats (bench/README.md)
%
%   bench_matlab                  % files in tempdir, best of 3
%   bench_matlab('/dev/shm/x', 5)
%
% jsonlab (with the Backend option) and jdai must be on the path. Prints CSV:
% case,format,save_s,load_s,bytes. The cases are those of bench_jdai.cpp; the .m reference is run
% only for the small cases and one compressed big one (it takes seconds per call).

if nargin < 1
    folder = tempdir;
end
if nargin < 2
    repeats = 3;
end
isoct = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if exist('jdai_mex', 'file') ~= 3
    error('bench_matlab: jdai is not on the path');
end
if ~exist(folder, 'dir')
    mkdir(folder);
end

rng_state(1);
n = 2048;
k = (0:n * n - 1)';
C = struct();
C.rand_big = randn(n, n);
C.smooth_big = reshape(sin(k * 1e-4) * 100 + cos(k * 3.7e-3), n, n);
C.zero_big = zeros(n, n);
C.int_big = int32(floor(rand(n, n) * 1e6));
C.small = struct();
for i = 1:1000
    C.small.(sprintf('v%04d', i)) = rand(1, 100);
end
C.nested = struct('a', {{1, 'text', int16(1:100)}}, 's', struct('x', rand(100), 'y', 'abc'));

if isoct
    engine = ['Octave ' version];
else
    engine = ['MATLAB ' version];
end
fprintf('# %s, jdai %s (%d threads), best of %d, files in %s\n', engine, jdai.version(), jdai.threads(), repeats, folder);
fprintf('case,format,save_s,load_s,bytes\n');

names = fieldnames(C);
for c = 1:numel(names)
    v = C.(names{c});
    big = ~isempty(strfind(names{c}, '_big'));
    F = formats(isoct, big, strcmp(names{c}, 'smooth_big'));
    for f = 1:size(F, 1)
        path = fullfile(folder, sprintf('bench_%s_%s.%s', names{c}, F{f, 1}, F{f, 2}));
        try
            ts = best(@() F{f, 3}(path, v), repeats, path);
            tl = best(@() F{f, 4}(path), repeats, '');
        catch err
            fprintf('# %s,%s: %s\n', names{c}, F{f, 1}, err.message);
            continue
        end
        d = dir(path);
        fprintf('%s,%s,%.4f,%.4f,%d\n', names{c}, F{f, 1}, ts, tl, d.bytes);
        delete(path);
    end
end
end

function F = formats(isoct, big, reference)
% {name, extension, save(path, value), load(path)}
F = {'jdai_bj', 'bjd', @(p, v) savebj('', v, 'FileName', p, 'Compression', '', 'Backend', 'mex'), @(p) loadbj(p, 'Backend', 'mex'); ...
     'jdai_bj_zlib', 'bjd', @(p, v) savebj('', v, 'FileName', p, 'Compression', 'zlib', 'CompressArraySize', 0, 'Backend', 'mex'), @(p) loadbj(p, 'Backend', 'mex'); ...
     'jdai_bj_zstd', 'bjd', @(p, v) savebj('', v, 'FileName', p, 'Compression', 'zstd', 'CompressArraySize', 0, 'Backend', 'mex'), @(p) loadbj(p, 'Backend', 'mex'); ...
     'jdai_json_zlib', 'json', @(p, v) savejson('', v, 'FileName', p, 'Compression', 'zlib', 'CompressArraySize', 0, 'Backend', 'mex'), @(p) loadjson(p, 'Backend', 'mex')};
if ~big || reference
    F = [F; {'m_bj_zlib', 'bjd', @(p, v) savebj('', v, 'FileName', p, 'Compression', 'zlib', 'CompressArraySize', 0, 'Backend', 'm'), ...
             @(p) loadbj(p, 'Backend', 'm'); ...
             'm_json_zlib', 'json', @(p, v) savejson('', v, 'FileName', p, 'Compression', 'zlib', 'CompressArraySize', 0, 'Backend', 'm'), ...
             @(p) loadjson(p, 'Backend', 'm')}];
end
if isoct
    F = [F; {'oct_binary', 'bin', @(p, v) save_value(p, v, '-binary'), @(p) load_value(p); ...
             'oct_v7', 'mat', @(p, v) save_value(p, v, '-v7'), @(p) load_value(p); ...
             'oct_hdf5', 'h5', @(p, v) save_value(p, v, '-hdf5'), @(p) load_value(p)}];
else
    F = [F; {'mat_v7', 'mat', @(p, v) save_value(p, v, '-v7'), @(p) load_value(p); ...
             'mat_v7_raw', 'mat', @(p, v) save_value(p, v, '-v7', '-nocompression'), @(p) load_value(p); ...
             'mat_v73', 'mat', @(p, v) save_value(p, v, '-v7.3'), @(p) load_value(p)}];
end
end

function S = load_value(path)
S = load(path);                     % into a struct: anonymous functions have no workspace to fill
end

function save_value(path, value, varargin)
S.v = value; %#ok<STRNU>
save(path, '-struct', 'S', varargin{:});
end

function t = best(f, repeats, path)
t = inf;
for r = 1:repeats
    if ~isempty(path) && exist(path, 'file')
        delete(path);
    end
    s = tic;
    f();
    t = min(t, toc(s));
end
end

function rng_state(seed)
if exist('OCTAVE_VERSION', 'builtin')
    rand('seed', seed); randn('seed', seed); %#ok<RAND>
else
    rng(seed);
end
end

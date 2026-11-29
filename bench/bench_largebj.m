function bench_largebj(n)
% Copyright (c) 2026 Qianqian Fang. Dual-licensed under BSD-3-Clause or GPL-3.0-or-later.
% Usage, from the jsonlab folder with jdai's bindings/matlab on the path: bench_largebj(3);
% output files go to the folder in the BENCHDIR environment variable
% loadbj/loadjson/savebj/savejson of jsonlab's test/largebj files: jdai MEX against the .m code
fb = 'test/largebj.bjd'; fj = 'test/largebj.json';
out = fullfile(getenv('BENCHDIR'), 'largebj_out');
cases = {'loadbj', @(b) loadbj(fb, 'Backend', b);
         'loadjson', @(b) loadjson(fj, 'Backend', b)};
d = loadbj(fb);
cases(end+1, :) = {'savebj', @(b) savebj('', d, 'filename', [out '.bjd'], 'Backend', b)};
cases(end+1, :) = {'savejson', @(b) savejson('', d, 'filename', [out '.json'], 'Backend', b)};
for k = 1:size(cases, 1)
    for be = {'mex', 'm'}
        t = inf;
        for r = 1:n
            tic; cases{k, 2}(be{1}); t = min(t, toc);
            if t > 20, break; end
        end
        fprintf('largebj,%s,%s,%.4f\n', cases{k, 1}, be{1}, t);
    end
end

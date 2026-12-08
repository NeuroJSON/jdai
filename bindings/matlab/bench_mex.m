function bench_mex()
    % loadbj.m against jdai on a few real files and a large array
    jl = fileparts(which('loadbj'));
    files = {fullfile(jl, 'test', 'largebj.bjd'), fullfile(jl, 'test', 'citm.bjd')};
    big = char(savebj('', rand(1000, 1000), 'Compression', 'zlib'));
    tmp = [tempname '.bjd'];
    fid = fopen(tmp, 'wb');
    fwrite(fid, big);
    fclose(fid);
    files{end + 1} = tmp;
    for k = 1:numel(files)
        d = dir(files{k});
        tic;
        a = loadbj(files{k});
        tm = toc;
        tic;
        [b, nd] = jdai.loadbj(files{k});
        if nd
            b = jdatadecode(b, 'Base64', 0, 'Recursive', 1);
        end
        tj = toc;
        [~, n, e] = fileparts(files{k});
        fprintf('%-14s %7.1f MB  loadbj.m %8.3f s   jdai (mex) %7.4f s   %6.0fx\n', [n e], d.bytes / 1e6, tm, tj, ...
                tm / tj);
    end
    delete(tmp);
end

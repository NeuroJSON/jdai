function test_jdai(mode, filter)
    % test_jdai: jdai against jsonlab's own .m implementation, input by input
    %
    %   test_jdai                       % loadbj cases; jsonlab must be on the path
    %   test_jdai('loadjson')           % loadjson cases (also 'savebj', 'savejson', 'mmap',
    %                                     'loadmsgpack', 'savemsgpack', 'loadyaml', 'saveyaml')
    %   test_jdai('corners')            % options, files, joins, extensions and errors
    %   test_jdai(mode, 'full')         % also the large files (> 200 KB; slow in the .m reference)
    %   test_jdai(mode, 'pattern')      % only the cases whose name contains pattern
    %
    % Every input is read by loadbj.m (the reference) and by jdai (then jdatadecode, when jdai
    % says annotations remain); the results must be the same class, size and value, recursively.

    here = fileparts(mfilename('fullpath'));
    addpath(here);
    root = fullfile(here, '..', '..');
    jl = fileparts(which('loadbj'));

    if isempty(jl)
        error('test_jdai: jsonlab is not on the path');
    end

    if nargin < 1
        mode = 'loadbj';
    end
    if nargin < 2
        filter = '';
    end
    global JDAIMEX_TEST_FILTER
    JDAIMEX_TEST_FILTER = filter;

    if strcmp(mode, 'loadjson')
        test_loadjson(root, jl);
        return
    end

    if strcmp(mode, 'savebj')
        test_save(@savebj, 'savebj', @loadbj, filter);
        return
    end

    if strcmp(mode, 'mmap')
        test_mmap(root, jl, filter);
        return
    end

    if strcmp(mode, 'savejson')
        test_save(@savejson, 'savejson', @loadjson, filter);
        return
    end

    if strcmp(mode, 'savemsgpack')
        test_save(@savemsgpack, 'savemsgpack', @loadmsgpack, filter);
        return
    end

    if strcmp(mode, 'loadmsgpack')
        test_loadmsgpack(root);
        return
    end

    if strcmp(mode, 'loadyaml')
        test_loadyaml(jl);
        return
    end

    if strcmp(mode, 'saveyaml')
        test_save(@saveyaml, 'saveyaml', @loadyaml, filter);
        return
    end

    if strcmp(mode, 'corners')
        test_corners();
        return
    end

    cases = {};

    % files: the reference corpus, led's rewrites, jsonlab's test and example files
    files = [dir(fullfile(root, 'tests', 'reference', 'led-bjdata', 'bjdata', '*.bjd')); ...
             dir(fullfile(jl, 'test', '*.bjd')); dir(fullfile(jl, 'examples', '*.bjd')); ...
             dir(fullfile(jl, 'examples', '*.jdb')); dir(fullfile(jl, 'examples', '*.bmsh'))];

    for k = 1:numel(files)
        f = fullfile(files(k).folder, files(k).name);
        if files(k).bytes <= 2e5 || strcmp(filter, 'full')
            cases{end + 1} = {files(k).name, f, {}, []};
        end
    end

    % values written by savebj with assorted options
    vals = sample_values();
    optsets = {{}, {'Compression', 'zlib'}, {'Compression', 'zstd', 'CompressArraySize', 0}, ...
               {'SoAFormat', 'row'}, {'NestArray', 1}, {'ArrayToStruct', 1}, {'SingletArray', 1}, ...
               {'SoAThreshold', 0}, {'KeepType', 1}};

    for k = 1:numel(vals)
        for o = 1:numel(optsets)
            try
                b = savebj('', vals{k}{2}, optsets{o}{:});
            catch
                continue
            end
            if any(double(b) > 255)
                continue        % savebj.m (MATLAB) left non-ASCII characters in the bytes: not BJData
            end
            cases{end + 1} = {sprintf('%s %s', vals{k}{1}, opt_text(optsets{o})), char(b), {}, vals(k)};
        end
    end

    % untyped lists that exercise loadbj's join rule
    lists = {'[U\x01U\x02U\x03]', '[[U\x01U\x02U\x03][U\x04U\x05U\x06]]', '[[U\x01][U\x02]]', ...
             '[[[U\x01U\x02][U\x03U\x04]][[U\x05U\x06][U\x07U\x08]]]', ...
             '[U\x01i\xffD\x00\x00\x00\x00\x00\x00\xf0\x3f]', ...
             '[TF]', '[ZZ]', '[]', '[[]]', '[SU\x01aSU\x02bc]', '[[U\x01U\x02]]', '[[U\x01][U\x02][U\x03]]', ...
             '[[$U#U\x03\x01\x02\x03[$U#U\x03\x04\x05\x06]', '[{U\x01aU\x01}{U\x01aU\x02}]', '{}', '{U\x00U\x01}', ...
             '{U\x01aU\x01U\x01aU\x02}', '{U\x031abU\x01U\x02a bU\x02}', ...
             '[[$U#[$U#U\x02\x02\x03\x01\x02\x03\x04\x05\x06]', ...
             '[$U#[[$U#U\x02\x02\x03]]\x01\x02\x03\x04\x05\x06', ...
             'E\x09\x10\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\xc0', ...
             '[$C#U\x03abc', '[$B#U\x02\x41\x42', 'h\x00\x3c', 'B\x41', 'C\x41', 'H\x03\x31\x2e\x35', ...
             '[D\x00\x00\x00\x00\x00\x00\xf0\x3fZ]', '[[U\x01U\x02][U\x03]]', '[[U\x01U\x02][TF]]'};

    for k = 1:numel(lists)
        cases{end + 1} = {sprintf('list %s', lists{k}), char(sprintf(strrep(lists{k}, '%', '%%'))), {}, []};
    end

    run_cases(cases, @loadbj, 'loadbj');
end

function run_cases(cases, loadfun, op)
    global JDAIMEX_TEST_FILTER
    jdaifun = str2func(['jdai.' op]);   % (a handle: Octave's feval of a static method mixes up the outputs)
    if ~isempty(JDAIMEX_TEST_FILTER) && ~strcmp(JDAIMEX_TEST_FILTER, 'full')
        keep = cellfun(@(c) ~isempty(strfind(c{1}, JDAIMEX_TEST_FILTER)), cases);
        cases = cases(keep);
    end
    nok = 0;
    nfail = 0;
    nskip = 0;
    nrefbad = 0;
    nnocodec = 0;
    nknown = 0;
    % differences that are understood: jsonlab bugs (jdai follows the spec), and corners jdai
    % deliberately does not imitate
    known = {'compressed.json', 'a payload given as a list of bytes is not in the spec (jdai reads it leniently)'; ...
             'structnd ArrayToStruct', 'nested lists of annotated objects: jdatadecode.m struct-array corner'; ...
             'deep ArrayToStruct', 'nested lists of annotated objects: jdatadecode.m struct-array corner'; ...
             'corner [{},{}]', 'empty objects: loadjson.m joins the []s into a 2x0x0 double, jdai keeps a cell'; ...
             'corner [[{"_ArrayType_"', 'lists of one complex each: loadjson.m gives a 2x1 cell, jdai 1x2'};

    for k = 1:numel(cases)
        name = cases{k}{1};
        input = cases{k}{2};
        opt = cases{k}{3};

        try
            want = loadfun(input, opt{:}, 'Backend', 'm');
        catch err
            % the reference refuses it: jdai must refuse it too (any error)
            try
                jdaifun(input, varargin2struct(opt{:}));
                fprintf('FAIL %s: loadbj.m errors (%s), jdai does not\n', name, err.message);
                nfail = nfail + 1;
            catch
                nok = nok + 1;
            end
            continue
        end

        try
            [got, needdecode] = jdaifun(input, varargin2struct(opt{:}));
            if needdecode
                got = jdatadecode(got, 'Base64', any(strcmp(op, {'loadjson', 'loadyaml'})), 'Recursive', 1, opt{:});
            end
        catch err
            if strcmp(err.identifier, 'jdai:unsupported')
                nskip = nskip + 1;
                continue
            end
            fprintf('FAIL %s: jdai errors: %s\n', name, err.message);
            nfail = nfail + 1;
            continue
        end

        [same, where] = strict_equal(want, got, '');

        ref = [];                           % the value a known difference says jdai gives back
        if ~isempty(cases{k}{4})
            ref = cases{k}{4}{1}{2};
        end
        if same
            nok = nok + 1;
        elseif ~isempty(cases{k}{4}) && ((loose_equal(got, ref) && ~loose_equal(want, ref)) || ...
                                         (strcmp(class(got), class(ref)) && ~strcmp(class(want), class(ref)) && ...
                                          loose_equal(got, ref)))
            % the reference does not give the saved value back, jdai does: a jsonlab .m bug
            nrefbad = nrefbad + 1;
            fprintf('note %s: loadbj.m does not return the saved value (jdai does)\n', name);
        else
            hit = find(cellfun(@(p) strncmp(name, p, length(p)), known(:, 1)), 1);
            if ~isempty(hit)
                nknown = nknown + 1;
                fprintf('known %s: %s\n', name, known{hit, 2});
            elseif undecoded(want)
                % the reference left a compressed payload undecoded: a codec it lacks here (zstd,
                % lz4 or blosc2 without a zmat that has them); nothing to compare jdai with
                nnocodec = nnocodec + 1;
                fprintf('note %s: the .m code cannot decompress it here\n', name);
            else
                nfail = nfail + 1;
                fprintf('FAIL %s: differs at %s\n', name, where);
            end
        end
    end

    fprintf(['jdai vs %s.m: %d same, %d differ, %d known differences, %d where only jdai returns the saved value, ' ...
             '%d left to the .m code, %d the .m code cannot decompress here (of %d)\n'], ...
            op, nok, nfail, nknown, nrefbad, nskip, nnocodec, numel(cases));

    if nfail
        error('test_jdai: %d inputs differ', nfail);
    end

end

function test_save(savefun, op, loadfun, filter)
    jdaifun = str2func(['jdai.' op]);
    % the saved bytes must read back (through the .m reader) as the .m writer's do
    vals = sample_values();
    optsets = {{}, {'Compression', ''}, {'Compression', 'zlib', 'CompressArraySize', 0}, {'SoAFormat', 'row'}, ...
               {'ArrayToStruct', 1}, {'SingletArray', 1}, {'SingletCell', 0}, {'SoAThreshold', 0}, {'KeepType', 1}, ...
               {'FormatVersion', 3}, {'ForceRootName', 1}};
    if strcmp(op, 'savejson')
        optsets = {{}, {'Compression', ''}, {'Compression', 'zlib', 'CompressArraySize', 0}, {'Compact', 1}, ...
                   {'ArrayToStruct', 1}, {'SingletArray', 1}, {'SingletCell', 0}, {'FloatFormat', '%.5g'}, ...
                   {'ParseLogical', 1}, {'EmptyArrayAsNull', 1}, {'ArrayIndent', 0}, {'ForceRootName', 1}, ...
                   {'NaN', 'null', 'Inf', '1e999'}, {'Compression', 'zstd', 'Compact', 1, 'SingletArray', 1}};
    end
    if strcmp(op, 'saveyaml')
        optsets = {{}, {'Compression', ''}, {'Compression', 'zlib', 'CompressArraySize', 0}, {'ArrayToStruct', 1}, ...
                   {'SingletArray', 1}, {'SingletCell', 0}, {'FloatFormat', '%.5g'}, {'IntFormat', '%d'}, ...
                   {'ParseLogical', 1}, {'Indent', 4}, {'FlowStyle', 1}, {'EmptyArrayAsNull', 1}, {'ForceRootName', 1}};
    end
    if strcmp(op, 'savemsgpack')
        optsets = {{}, {'Compression', ''}, {'Compression', 'zlib', 'CompressArraySize', 0}, {'PackedArray', 1}, ...
                   {'PackedArray', 1, 'Compression', ''}, {'KeepType', 1}, {'ForceRootName', 1}, {'UnpackHex', 0}};
    end
    roots = {'', 'obj'};
    nok = 0;
    nfail = 0;
    nskip = 0;
    nbytes = 0;
    ntot = 0;
    nknown = 0;
    for k = 1:numel(vals)
        for o = 1:numel(optsets)
            for r = 1:numel(roots)
                name = sprintf('%s %s root=%s', vals{k}{1}, opt_text(optsets{o}), roots{r});
                if ~isempty(filter) && ~strcmp(filter, 'full') && isempty(strfind(name, filter))
                    continue
                end
                try
                    ref = savefun(roots{r}, vals{k}{2}, optsets{o}{:}, 'Backend', 'm');
                catch
                    continue
                end
                try
                    got = jdaifun(roots{r}, vals{k}{2}, varargin2struct(optsets{o}{:}));
                catch err
                    if strcmp(err.identifier, 'jdai:unsupported')
                        nskip = nskip + 1;
                        if ~isempty(getenv('JDAIMEX_SHOWSKIP'))
                            fprintf('skip %s: %s\n', name, err.message);
                        end
                    else
                        nfail = nfail + 1;
                        fprintf('FAIL %s: jdai errors: %s\n', name, err.message);
                    end
                    continue
                end
                ntot = ntot + 1;
                nbytes = nbytes + isequal(char(ref), char(got));
                if strcmp(op, 'savemsgpack')
                    % bytes: the same bytes (jsonlab's own compressor does the compressing), or a failure
                    if isequal(char(ref), char(got))
                        nok = nok + 1;
                    else
                        nfail = nfail + 1;
                        r = double(ref);
                        g = double(got);
                        at = find([r(1:min(end, numel(g))) ~= g(1:min(end, numel(r))), true], 1);
                        fprintf('FAIL %s: bytes differ at %d (lengths %d, %d)\n', name, at, numel(r), numel(g));
                    end
                    continue
                end
                if strcmp(op, 'savejson')
                    % text: the same characters, or it is a failure
                    if isequal(char(ref), char(got))
                        nok = nok + 1;
                    elseif same_but_zipdata(char(ref), char(got))
                        nok = nok + 1;          % only the compressed bytes differ, not what they hold
                    else
                        nfail = nfail + 1;
                        r = char(ref);
                        g = char(got);
                        at = find([r(1:min(end, numel(g))) ~= g(1:min(end, numel(r))), true], 1);
                        fprintf('FAIL %s: text differs at %d (lengths %d, %d)\n  .m:  %s\n  mex: %s\n', name, at, ...
                                numel(r), numel(g), ...
                                strrep(r(max(1, at - 30):min(end, at + 40)), sprintf('\n'), '|'), ...
                                strrep(g(max(1, at - 30):min(end, at + 40)), sprintf('\n'), '|'));
                    end
                    continue
                end
                if strcmp(op, 'saveyaml') && isequal(char(ref), char(got))
                    nok = nok + 1;              % the same text (whether or not loadyaml.m reads it back)
                    continue
                end
                try
                    a = loadfun(char(ref), 'Backend', 'm');
                    b = loadfun(char(got), 'Backend', 'm');
                catch err
                    nfail = nfail + 1;
                    fprintf('FAIL %s: reading back: %s\n', name, err.message);
                    continue
                end
                [same, where] = strict_equal(a, b, '');
                orig = vals{k}{2};
                if ~isempty(roots{r})
                    % the value under its name (when the reader gave one back)
                    if isstruct(b) && isfield(b, roots{r})
                        b = b.(roots{r});
                    end
                    if isstruct(a) && isfield(a, roots{r})
                        a = a.(roots{r});
                    end
                end
                if same
                    nok = nok + 1;
                elseif strcmp(op, 'savebj') && strncmp(name, 'unicode', 7) && ~exist('OCTAVE_VERSION', 'builtin')
                    nknown = nknown + 1;
                    fprintf('known %s: savebj.m keeps only the low byte of non-ASCII characters\n', name);
                elseif loose_equal(b, orig) && ~loose_equal(a, orig)
                    nok = nok + 1;
                    fprintf('note %s: only jdai''s output reads back as the saved value\n', name);
                else
                    nfail = nfail + 1;
                    fprintf('FAIL %s: reads back differently at %s\n', name, where);
                end
            end
        end
    end
    fprintf(['jdai %s vs %s.m: %d read back the same (%d of %d byte for byte), %d differ, %d known, ' ...
             '%d left to the .m code\n'], ...
            op, op, nok, nbytes, ntot, nfail, nknown, nskip);
    if nfail
        error('test_jdai: %d outputs differ', nfail);
    end
end

function test_loadmsgpack(root)
    % MessagePack inputs: msgpack's own packings (python-msgpack), savemsgpack.m's output of the sample
    % values in both layouts, and hand-made bytes (lists for loadbj's join rule, 0xc1 typed arrays and
    % containers of unknown length, errors)
    cases = {};
    files = dir(fullfile(root, 'tests', 'reference', 'python-msgpack', 'msgpack', '*.msgpack'));
    for k = 1:numel(files)
        cases{end + 1} = {files(k).name, fullfile(files(k).folder, files(k).name), {}, []};
    end
    vals = sample_values();
    optsets = {{}, {'PackedArray', 1}, {'Compression', ''}, {'KeepType', 1}};
    for k = 1:numel(vals)
        for o = 1:numel(optsets)
            try
                b = savemsgpack('', vals{k}{2}, optsets{o}{:}, 'Backend', 'm');
            catch
                continue
            end
            cases{end + 1} = {sprintf('%s %s', vals{k}{1}, opt_text(optsets{o})), uint8(b), {}, vals(k)};
        end
    end
    hex = {'93010203', '9291019102', '9292010292030492', '92920102920304', '929292010292030492920506920708', ...
           '9201cd03e8', ...
           '9201a161', '9105', '90', '80', '82a16101a16102', '83a3612062010102a003', 'c4030102fa', 'd40541', ...
           '01a161', ...
           '92c3c2', '92c0c0', '9290 90', 'c1d102000000020000000200010002fed40004', 'c1cc01000000030102fa', ...
           'c1cc03000000020000000100000003010203040506', 'c1cf000000010000000000', 'c1c301a161c1c2', 'c1c3c1c2', ...
           'c101a16101a162c1c30102c1c2c100', '92c1cc01000000020102c1cc01000000020304', 'c19201', '92c1c2', 'a568', ...
           'c7', ...
           '92ca3fc00000cb3ff8000000000000', ...
           '9292cb3ff0000000000000cb400000000000000092cb4008000000000000cb4010000000000000'};
    for k = 1:numel(hex)
        cases{end + 1} = {['hex ' hex{k}], uint8(sscanf(hex{k}, '%2x')'), {}, []};
    end
    cases{end + 1} = {'SimplifyCell 0', uint8(sscanf('92920102920304', '%2x')'), {'SimplifyCell', 0}, []};
    run_cases(cases, @loadmsgpack, 'loadmsgpack');
end

function test_loadyaml(jl)
    % YAML: jsonlab's YAML files, saveyaml's output of the sample values, and the subset loadyaml reads
    global JDAIMEX_TEST_FILTER
    cases = {};
    files = [dir(fullfile(jl, 'test', '*.yaml')); dir(fullfile(jl, 'examples', '*.yaml')); ...
             dir(fullfile(jl, 'examples', '*.yml'))];
    for k = 1:numel(files)
        if files(k).bytes <= 2e5 || strcmp(JDAIMEX_TEST_FILTER, 'full')
            cases{end + 1} = {files(k).name, fullfile(files(k).folder, files(k).name), {}, []};
        end
    end
    vals = sample_values();
    optsets = {{}, {'Compression', 'zlib'}, {'FlowStyle', 1}, {'Indent', 4}, {'SingletArray', 1}};
    for k = 1:numel(vals)
        for o = 1:numel(optsets)
            try
                t = saveyaml('', vals{k}{2}, optsets{o}{:}, 'Backend', 'm');
            catch
                continue
            end
            cases{end + 1} = {sprintf('%s %s', vals{k}{1}, opt_text(optsets{o})), t, {}, vals(k)};
        end
    end
    nl = sprintf('\n');
    texts = {'a: 1', 'a: 1\nb: two\nc: [1, 2, 3]', '- 1\n- 2\n- 3', '- a\n- b', '- [1, 2]\n- [3, 4]', ...
             'x:\n  - id: 1\n    v: 1.5\n  - id: 2\n    v: 2.5', 'k: "quoted: text"', 'k: ''single''''s''', ...
             'b: [true, false]', 'n: ~\nm: null', 'f: .inf\ng: -.inf\nh: .nan', 'h: 0x1F\no: 0o17', ...
             'y: yes\nz: no\nu: on\nw: off', '# a comment\na: 1  # trailing', 'm: {a: 1, b: [2, 3]}', ...
             'e: []\nf: {}', 's: ""', '- - 1\n  - 2\n- - 3\n  - 4', 'nested:\n  deep:\n    v: [1.5e3, -2, 0.25]', ...
             '---\na: 1\n---\nb: 2', 'a: 1\n...', 'list:\n- 1\n- 2', '"key with space": 1', 'a b: 1', ...
             'v: [[1, 2], [3, 4]]', 'v: [[1], [2, 3]]', 'v: [[]]', 'v: [[7]]', 'k: it''s', 'm: -0\nn: 1e10'};
    for k = 1:numel(texts)
        cases{end + 1} = {sprintf('yaml %s', strrep(texts{k}, '\n', '|')), strrep(texts{k}, '\n', nl), {}, []};
    end
    run_cases(cases, @loadyaml, 'loadyaml');
end

function test_loadjson(root, jl)
    global JDAIMEX_TEST_FILTER
    cases = {};
    files = [dir(fullfile(root, 'tests', 'reference', 'led-bjdata', 'bjdata', '*.json')); ...
             dir(fullfile(root, 'tests', 'reference', 'python-msgpack', 'msgpack', '*.json')); ...
             dir(fullfile(jl, 'test', '*.json')); dir(fullfile(jl, 'examples', '*.json')); ...
             dir(fullfile(jl, 'examples', '*.jnii')); dir(fullfile(jl, 'examples', '*.jmsh'))];
    for k = 1:numel(files)
        if (files(k).bytes <= 2e5 || strcmp(JDAIMEX_TEST_FILTER, 'full')) && isempty(strfind(files(k).name, 'profile'))
            cases{end + 1} = {files(k).name, fullfile(files(k).folder, files(k).name), {}, []};
        end
    end
    vals = sample_values();
    optsets = {{}, {'Compression', 'zlib'}, {'Compact', 1}, {'NestArray', 1}, {'ArrayToStruct', 1}, ...
               {'SingletArray', 1}, {'SingletCell', 1}, {'ParseLogical', 1}, {'FloatFormat', '%.16g'}};
    for k = 1:numel(vals)
        for o = 1:numel(optsets)
            try
                t = savejson('', vals{k}{2}, optsets{o}{:});
            catch
                continue
            end
            cases{end + 1} = {sprintf('%s %s', vals{k}{1}, opt_text(optsets{o})), t, {}, vals(k)};
        end
    end
    lists = {'[1,2,3]', '[[1,2,3],[4,5,6]]', '[[1],[2]]', '[[[1,2],[3,4]],[[5,6],[7,8]]]', '[1,"_NaN_",2]', ...
             '[true,false]', '[null,null]', '[]', '[[]]', '[[],[]]', '[[[]]]', '[[[]],[[]]]', '[[7]]', '[[[7]]]', ...
             '[[[[7]]]]', ...
             '[[7.5]]', '[[[7],[8]]]', '[[[1,2]],[[3]]]', '[[[7]],1]', '[[],[7]]', '[[1],[2,3]]', '["a","bc"]', ...
             '[[1,2]]', '[[1],[2],[3]]', '[[1,2],[3]]', ...
             '[{"a":1},{"a":2}]', '[{"a":1},{"b":2}]', '{}', '{"":1}', '{"a":1,"a":2}', '{"1ab":1,"a b":2}', ...
             '[1,"a"]', '[["a","b"],["c"]]', '["a:b","c"]', '[1,null]', '[{"a":[1,2]},{"a":[3,4]}]', ...
             '[[1,2],{"a":1}]', ...
             '{"x":[1,2,3],"y":"t","z":null,"w":true,"v":{"u":[]}}', '["it''s"]', '["a\"b"]', '[1.5e3,-2,0.25]', ...
             '[[[1]],[[2]]]', '{"a":[[1,2],[3,4]],"b":[["x"],["y"]]}', '[1,[2,3]]', '[[1,[2]],[3,[4]]]', ...
             '{"a":{"b":{"c":[]}}}', ...
             '{"_ArrayType_":"double","_ArraySize_":[2,3],"_ArrayData_":[1,2,3,4,5,6]}', ...
             '[{"_ArrayType_":"uint8","_ArraySize_":[1,2],"_ArrayData_":[1,2]}]'};
    for k = 1:numel(lists)
        cases{end + 1} = {sprintf('json %s', lists{k}), lists{k}, {}, []};
    end
    run_cases(cases, @loadjson, 'loadjson');
end

function t = opt_text(o)
    t = '';
    for k = 1:2:numel(o)
        v = o{k + 1};
        if isnumeric(v)
            v = num2str(v);
        end
        t = [t, sprintf('%s=%s ', o{k}, v)];
    end
end

function v = sample_values()
    v = {};
    v{end + 1} = {'int8', int8(-5)};
    v{end + 1} = {'uint64', uint64(18446744073709551615)};
    v{end + 1} = {'row', [1 2 3]};
    v{end + 1} = {'col', [1; 2; 3]};
    v{end + 1} = {'matrix', [1 2; 3 4; 5 6]};
    v{end + 1} = {'nd', reshape(int16(1:24), 2, 3, 4)};
    v{end + 1} = {'nd4', reshape(single(1:120) / 7, 2, 3, 4, 5)};
    v{end + 1} = {'floats', [0.5 -1.25 1e300 pi]};
    v{end + 1} = {'single', single([1.5 2.5; 3.5 4.5])};
    v{end + 1} = {'special', [NaN Inf -Inf 1]};
    v{end + 1} = {'logical', [true false true]};
    v{end + 1} = {'logicalmat', logical([1 0; 0 1; 1 1])};
    v{end + 1} = {'complex', [1 + 2i 3 - 4i]};
    v{end + 1} = {'complexmat', [1 + 2i 3 - 4i; 5 6i]};
    v{end + 1} = {'text', 'hello world'};
    v{end + 1} = {'charmat', ['ab'; 'cd']};
    v{end + 1} = {'cell', {1, 'two', [3 4], {5, 'six'}}};
    v{end + 1} = {'struct', struct('a', 1, 'b', 'x', 'c', struct('d', [1 2]))};
    v{end + 1} = {'structarray', struct('id', {uint8(1), uint8(2), uint8(3)}, 'v', {1.5, 2.5, 3.5}, ...
                                        'ok', {true, false, true})};
    v{end + 1} = {'structtext', struct('s', {'on', 'off', 'on', 'on'})};
    v{end + 1} = {'structnested', struct('pos', {struct('x', 1, 'y', 2), struct('x', 3, 'y', 4)}, ...
                                         'n', {int32(7), int32(8)})};
    v{end + 1} = {'structnd', repmat(struct('a', uint8(1), 'b', 2.5), 2, 3)};
    v{end + 1} = {'structvec', struct('p', {[1 2 3], [4 5 6]}, 'q', {uint16(1), uint16(2)})};
    v{end + 1} = {'sparse', sparse([1 3 2], [1 1 3], [5 6 7], 3, 3)};
    v{end + 1} = {'sparsecol', sparse([0; 2; 0; 3])};
    v{end + 1} = {'sparsecomplex', sparse([1 2], [2 1], [1 + 1i, 2 - 2i], 2, 2)};
    v{end + 1} = {'sparselogical', sparse(logical([1 0; 0 1]))};
    v{end + 1} = {'empty', {[], '', {}}};
    v{end + 1} = {'emptystruct', struct('a', {})};
    v{end + 1} = {'zeros', zeros(20, 30)};
    v{end + 1} = {'bigint', reshape(uint32(1:1000), 10, 100)};
    v{end + 1} = {'mixed', struct('m', magic(4), 't', 'name', 'c', {{1, 'a'}}, 'z', [])};
    v{end + 1} = {'names', struct('a_b', 1, 'A1', 2, 'longername_with_digits_123', 3)};
    v{end + 1} = {'int64s', int64([-9007199254740993 5 -7])};
    v{end + 1} = {'deep', {{{1}}, {{2, 3}}}};
    v{end + 1} = {'numcell', {1, 2, 3}};
    v{end + 1} = {'rowcell', {[1 2], [3 4]}};
    v{end + 1} = {'colvec_int', int8([1; -2; 3])};
    v{end + 1} = {'escapes', ['q"b\t' sprintf('\t\n\r') 'x\u00e9y\\u0041' char(1)]};
    v{end + 1} = {'unicode', native2unicode(uint8([195 169 228 184 173 32 97]), 'UTF-8')};
    v{end + 1} = {'cellmat', {1, 'a'; [2 3], {}}};
    v{end + 1} = {'empty0x3', zeros(0, 3)};
    v{end + 1} = {'emptyname', struct('x0x0_', 1, 'x0x24_d', 'v')};
    v{end + 1} = {'structmat', repmat(struct('k', 'v'), 2, 2)};
    v{end + 1} = {'scalarbool', true};
    v{end + 1} = {'onecell', {7}};
    v{end + 1} = {'bigrow', (1:500) / 3};
    v{end + 1} = {'nofields', struct()};
end

function tf = undecoded(v)
    % v (a reference result) still holds a compressed JData array: a struct with an _ArrayZipType_
    % field, at any depth of cells and structs
    tf = false;
    if isstruct(v)
        if isfield(v, encodevarname('_ArrayZipType_')) || isfield(v, '_ArrayZipType_')
            tf = true;
            return
        end
        f = fieldnames(v);
        for i = 1:numel(v)
            for k = 1:numel(f)
                if undecoded(v(i).(f{k}))
                    tf = true;
                    return
                end
            end
        end
    elseif iscell(v)
        for i = 1:numel(v)
            if undecoded(v{i})
                tf = true;
                return
            end
        end
    end
end

function same = loose_equal(a, b)
    % the same values whatever their numeric class or storage (full/sparse)
    if (isnumeric(a) || islogical(a) || ischar(a)) && (isnumeric(b) || islogical(b) || ischar(b))
        same = isequal(size(a), size(b)) && isequaln(double(full(a)), double(full(b)));
    elseif iscell(a) && iscell(b)
        same = isequal(size(a), size(b)) && all(cellfun(@loose_equal, a(:), b(:)));
    elseif isstruct(a) && isstruct(b)
        same = isequal(size(a), size(b)) && isequal(sort(fieldnames(a)), sort(fieldnames(b)));
        f = fieldnames(a);
        for k = 1:numel(a)
            for j = 1:numel(f)
                same = same && loose_equal(a(k).(f{j}), b(k).(f{j}));
            end
        end
    else
        same = isequaln(a, b);
    end
end

function [same, where] = strict_equal(a, b, path)
    same = false;
    where = path;
    if ~strcmp(class(a), class(b))
        where = sprintf('%s (class %s vs %s)', path, class(a), class(b));
        return
    end
    if ~isequal(size(a), size(b))
        where = sprintf('%s (size %s vs %s)', path, mat2str(size(a)), mat2str(size(b)));
        return
    end
    if isnumeric(a) || islogical(a) || ischar(a)
        if issparse(a) ~= issparse(b)
            where = sprintf('%s (sparse vs full)', path);
            return
        end
        if isnumeric(a) && (isreal(a) ~= isreal(b))
            where = sprintf('%s (complex vs real)', path);
            return
        end
        same = isequaln(a, b);
        if ~same
            where = sprintf('%s (values)', path);
        end
        return
    end
    if iscell(a)
        for k = 1:numel(a)
            [s, w] = strict_equal(a{k}, b{k}, sprintf('%s{%d}', path, k));
            if ~s
                where = w;
                return
            end
        end
        same = true;
        return
    end
    if isstruct(a)
        fa = fieldnames(a);
        fb = fieldnames(b);
        if ~isequal(fa, fb)
            where = sprintf('%s (fields %s vs %s)', path, strjoin(fa', ','), strjoin(fb', ','));
            return
        end
        for k = 1:numel(a)
            for f = 1:numel(fa)
                [s, w] = strict_equal(a(k).(fa{f}), b(k).(fa{f}), sprintf('%s(%d).%s', path, k, fa{f}));
                if ~s
                    where = w;
                    return
                end
            end
        end
        same = true;
        return
    end
    same = isequaln(a, b);
    if ~same
        where = sprintf('%s (%s values)', path, class(a));
    end
end

function same = same_but_zipdata(r, g)
    % the texts agree outside "_ArrayZipData_":"..." and the payloads inflate to the same bytes
    pat = '"_ArrayZipData_":"([^"]*)"';
    [tr, sr] = regexp(r, pat, 'tokens', 'split');
    [tg, sg] = regexp(g, pat, 'tokens', 'split');
    same = numel(tr) == numel(tg) && isequal(sr, sg);
    if ~same
        return
    end
    zt = regexp(r, '"_ArrayZipType_":"([^"]*)"', 'tokens');
    if isempty(zt)
        same = false;
        return
    end
    % jsonlab's decoder for the method (zlibdecode, ...: zmat when it is there, else MATLAB's or
    % Octave's JVM for zlib and gzip); the reference wrote the payload, so it can read it back
    inflate = str2func([zt{1}{1} 'decode']);
    for k = 1:numel(tr)
        a = inflate(base64decode(tr{k}{1}));
        b = inflate(base64decode(tg{k}{1}));
        if ~isequal(a(:), b(:))
            same = false;
            return
        end
    end
end

function test_mmap(root, jl, filter)
    % the JSON-Mmap tables (MmapOnly) of loadbj.m/loadjson.m against jdai's, file by file; known:
    % loadjson.m does not measure the white space before a list's first item or a root, and before
    % jsonlab's fix (2026-11-24) it counted the white space after a value in its length
    files = [dir(fullfile(jl, 'examples', '*.json')); dir(fullfile(jl, 'examples', '*.bjd')); ...
             dir(fullfile(jl, 'examples', '*.jdb')); ...
             dir(fullfile(jl, 'test', '*.bjd')); dir(fullfile(jl, 'test', '*.json')); ...
             dir(fullfile(root, 'tests', 'reference', 'led-bjdata', 'bjdata', '*.bjd')); ...
             dir(fullfile(root, 'tests', 'reference', 'led-bjdata', 'bjdata', '*.json'))];
    nsame = 0;
    nknown = 0;
    nfail = 0;
    nskip = 0;
    for k = 1:numel(files)
        f = fullfile(files(k).folder, files(k).name);
        if (files(k).bytes > 2e5 && ~strcmp(filter, 'full')) || ...
           (~isempty(filter) && ~strcmp(filter, 'full') && isempty(strfind(f, filter)))
            continue
        end
        isjson = ~isempty(regexp(f, '\.json$', 'once'));
        try
            if isjson
                a = loadjson(f, 'MmapOnly', 1, 'Backend', 'm');
            else
                a = loadbj(f, 'MmapOnly', 1, 'Backend', 'm');
            end
        catch
            nskip = nskip + 1;              % the .m reader refuses it (a scalar root in JSON, ...)
            continue
        end
        try
            if isjson
                b = jdai.loadjson(f, struct('MmapOnly', 1));
            else
                b = jdai.loadbj(f, struct('MmapOnly', 1));
            end
        catch err
            nfail = nfail + 1;
            fprintf('FAIL %s: jdai errors: %s\n', files(k).name, err.message);
            continue
        end
        a = a(:)';
        b = b(:)';
        if isequal(a, b)
            nsame = nsame + 1;
            continue
        end
        explained = numel(a) == numel(b);
        txt = [];
        for i = 1:min(numel(a), numel(b))
            if ~explained
                break
            end
            if isequal(a{i}, b{i})
                continue
            end
            la = a{i}{2};
            lb = b{i}{2};
            % loadjson.m does not measure the white space before a list's first item or a root
            first = numel(la) == 2 && (~isempty(regexp(a{i}{1}, '\[0\]$', 'once')) || isempty(regexp(a{i}{1}, ...
                                                                                                     '[.\[]', 'once')));
            same_start = strcmp(a{i}{1}, b{i}{1}) && la(1) == lb(1) && (isequal(la(3:end), lb(3:end)) || first);
            if same_start && isjson && la(2) == lb(2)
                explained = first;
            elseif same_start && isjson && la(2) > lb(2)
                if isempty(txt)
                    txt = fileread(f);
                end
                explained = all(isspace(txt(lb(1) + lb(2):la(1) + la(2) - 1)));
            else
                explained = false;
            end
            if ~explained
                fprintf('FAIL %s: entry %d: .m {%s, %s}, jdai {%s, %s}\n', files(k).name, i, a{i}{1}, mat2str(la), ...
                        b{i}{1}, mat2str(lb));
            end
        end
        if explained
            nknown = nknown + 1;
        else
            nfail = nfail + 1;
            if numel(a) ~= numel(b)
                fprintf('FAIL %s: %d entries, jdai %d\n', files(k).name, numel(a), numel(b));
            end
        end
    end
    fprintf(['jdai mmap vs loadbj.m/loadjson.m: %d same, %d differ, %d known ' ...
             '(loadjson.m: no white space before a first item or a root; ' ...
             'before jsonlab''s fix, lengths with trailing white space), %d refused by the .m code\n'], ...
            nsame, nfail, nknown, nskip);
    if nfail
        error('test_jdai: %d tables differ', nfail);
    end
end

function test_corners()
    % corners the corpus does not reach: joins of lists, extensions, options left to the .m code,
    % output files, number-like text in YAML, usage errors
    nfail = 0;
    nok = 0;

    % readers, against the .m readers (run_cases: the same value, or both refuse)
    big = repmat('k', 1, 70);
    cpx = '{"_ArrayType_":"double","_ArraySize_":[1,1],"_ArrayIsComplex_":true,"_ArrayData_":[[%d],[%d]]}';
    cpxs = strrep(cpx, 'double', 'single');
    json = {'[{"a":1,"b":2},{"a":3,"b":4}]', '[[{"a":1}],[{"a":2}]]', '[[{"a":1},{"a":2}],[{"a":3},{"a":4}]]', ...
            '[{"a":1},{"b":2}]', '[{"a":1},2]', '[[1,2],[3,4]]', '[[true,false],[false,true]]', ...
            '[["ab","cd"],["ef","gh"]]', '[[1,2],[3]]', '[[[1,2],[3,4]],[[5,6],[7,8]]]', '[[1],[2],[3]]', ...
            ['[' sprintf(cpx, 1, 2) ',' sprintf(cpx, 3, 4) ']'], ...
            ['[' sprintf(cpxs, 1, 2) ',' sprintf(cpxs, 3, 4) ']'], ...
            ['[' sprintf(cpx, 1, 2) ',5]'], ['[[' sprintf(cpx, 1, 2) '],[' sprintf(cpx, 3, 4) ']]'], ...
            '{"s":"\ud83d\ude00 \u00e9"}', '{"a":1}{"b":2}', '[1,2]\n[3,4]', ['{"' big '":1}'], ...
            '[{"a":[1,2]},{"a":[3,4]}]', '[{"a":"x"},{"a":"y"}]', '[{"a":{"b":1}},{"a":{"b":2}}]', ...
            '[[],[]]', '[{},{}]', '[null,null]', '[[null],[1]]', '{"a":[[1,2],[3,4]],"b":[]}', ...
            '[9223372036854775807,-1]', '[18446744073709551615,1]', '[[9223372036854775807,1],[2,3]]', ...
            '[-9223372036854775808,18446744073709551615]', '[[18446744073709551615],[1]]', ...
            ['{"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayIsSparse_":true,' ...
             '"_ArrayData_":[[1,1,2],[1,1,2],[5,6,7]]}'], ...
            ['{"_ArrayType_":"logical","_ArraySize_":[2,2],"_ArrayIsSparse_":true,' ...
             '"_ArrayData_":[[1,1,2],[1,1,2],[1,1,1]]}']};
    cases = {};
    for k = 1:numel(json)
        t = strrep(json{k}, '\n', sprintf('\n'));
        cases{end + 1} = {sprintf('corner %s', json{k}), t, {}, []};
    end
    cases{end + 1} = {'corner SimplifyCell=0', '[[1,2],[3,4]]', {'SimplifyCell', 0}, []};
    cases{end + 1} = {'corner FastArrayParser=0', '[[1,2],[3,4]]', {'FastArrayParser', 0}, []};
    cases{end + 1} = {'corner UseMap=1', '{"a":1}', {'UseMap', 1}, []};
    cases{end + 1} = {'corner ParseStringArray=1', '["a","b"]', {'ParseStringArray', 1}, []};
    if ~exist('OCTAVE_VERSION', 'builtin')
        % MATLAB: text given as UTF-16 chars, with a surrogate pair
        cases{end + 1} = {'corner utf-16 input', ['{"s":"caf' char(233) ' ' char([55357 56832]) '"}'], {}, []};
    end
    run_cases(cases, @loadjson, 'loadjson');

    e9 = sprintf('EU\\x09U\\x10%s', repmat('\x00', 1, 7));
    bj = {'[EU\x08U\x08\x00\x00\x80\x3f\x00\x00\x00\x40]', ...
          '[EU\x09U\x10\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\x40]', ...
          '{U\x01aEU\x09U\x10\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\x40}', ...
          '[EU\x05U\x02\x01\x02]', ['{U\x46' big 'U\x01}'], ...
          '{U\x0b_ByteStream_HU\x03abc}', '[[$D#U\x01\x00\x00\x00\x00\x00\x00\xf0\x3f][U\x02]]', ...
          '[$h#U\x02\x00\x3c\x00\x40]', '[h\x00\x3ch\x00\x40]', ...
          '[${U\x02idUU\x01m[[UUU][UUU]]}#U\x02\x01\x0b\x0c\x0d\x0e\x0f\x10\x02\x15\x16\x17\x18\x19\x1a', ...
          '{${U\x02idUU\x01m[[UUU][UUU]]}#U\x02\x01\x02\x0b\x15\x0c\x16\x0d\x17\x0e\x18\x0f\x19\x10\x1a', ...
          '[${U\x02idUU\x01m[UU]}#U\x02\x01\x05\x06\x02\x07\x08'};
    cases = {};
    for k = 1:numel(bj)
        cases{end + 1} = {sprintf('corner %s', bj{k}), char(sprintf(strrep(bj{k}, '%', '%%'))), {}, []};
    end
    cases{end + 1} = {'corner UseMap=1', char(sprintf('{U\\x01aU\\x01}')), {'UseMap', 1}, []};
    cases{end + 1} = {'corner FormatVersion=1', char(sprintf('[U\\x01]')), {'FormatVersion', 1}, []};
    run_cases(cases, @loadbj, 'loadbj');
    e9 = [];                                %#ok

    cases = {{'corner msgpack UseMap=1', char([129 161 97 1]), {'UseMap', 1}, []}};
    run_cases(cases, @loadmsgpack, 'loadmsgpack');

    % writers, against the .m writers: the same text or bytes
    s2 = struct('a', {1, 2; 3, 4});
    s3 = repmat(struct('a', 1), [2 1 3]);
    s4 = repmat(struct('a', 1), [1 1 3]);
    grown = struct('a', 1);
    grown(3).b = 2;                         % unset fields: NULL in the MEX API
    looks = {'0x1F', '1.5', '.5', '1e5', '1e', '1e+', '+3', '-2.', '1_000', '0o17', '12:30', 'Inf', 'nan', ...
             '.inf', '-.nan', 'true', 'no', '~', 'null', '-', '0x', '0xg', '1.', '-.5e-3', 'e5', ''};
    vals = {{'looks like numbers', looks}, ...
            {'looks like numbers struct', cell2struct(looks(1:5), {'a', 'b', 'c', 'd', 'e'}, 2)}, ...
            {'inf and nan', [Inf -Inf NaN 1]}, {'matrix', [1 2 3; 4 5 6]}, {'matrix in cell', {[1 2; 3 4], 'x'}}, ...
            {'struct 2x2', s2}, {'struct 2x1x3', s3}, {'struct 1x1x3', s4}, {'long text', repmat('a', 1, 200)}, ...
            {'text 40', repmat('b', 1, 40)}, {'sparse', sparse([1 0; 0 2])}, {'complex', [1 + 2i, 3]}, ...
            {'empty cell', {}}, {'empty struct', struct([])}, {'cell of empties', {[], '', {}}}, ...
            {'logical matrix', [true false; false true]}, {'int matrix', int16([1 2; 3 4])}, ...
            {'map', containers.Map({'a', 'b'}, {1, 'x'})}, {'map numeric keys', containers.Map([1 2], {'x', 'y'})}, ...
            {'integers', {200, -100, 1000, 70000, -40000, 5e9, -5e9, 127, -32, -33, 255, 65535, 65536}}, ...
            {'annotated', struct('x0x5F_ArrayType_', 'uint8', 'x0x5F_ArraySize_', [1 3], ...
                                 'x0x5F_ArrayData_', uint8([1 2 3]))}, ...
            {'control chars', char([97 8 98 12 99 9 100 13 10 101 0 102 1 103])}, {'grown struct', grown}, ...
            {'matrix in struct', struct('m', [1 2; 3 4], 'v', [1 2 3])}, {'fractions', [0.5 1.25 -3]}, ...
            {'label image', uint8(magic(6) > 18) + 1}};
    if ~exist('OCTAVE_VERSION', 'builtin')
        % MATLAB's chars are UTF-16: accents, CJK and a pair of surrogates (U+1F600); and strings
        u = ['caf' char(233) ' ' char(20013) ' ' char([55357 56832])];
        vals = [vals, {{'utf-16 text', u}, {'utf-16 in struct', struct('k', u, 'c', {{u, 'x'}})}, ...
                       {'string', string('abc')}, {'string array', string({'a', 'bc'})}}];
    end
    writers = {{@savejson, 'savejson', {{}, {'Compact', 1}, {'FloatFormat', '%.3f'}, {'ArrayToStruct', 1}, ...
                                        {'FloatFormat', '%d'}}}, ...
               {@saveyaml, 'saveyaml', {{}, {'FlowStyle', 1}, {'MultiDocument', 1}, {'Encoding', 'utf-8'}}}, ...
               {@savemsgpack, 'savemsgpack', {{}, {'PackedArray', 1}, {'Compression', 'labelac'}, {'KeepType', 1}}}, ...
               {@savebj, 'savebj', {{}, {'SoAFormat', 'row'}}}};
    for w = 1:numel(writers)
        jdaifun = str2func(['jdai.' writers{w}{2}]);
        for k = 1:numel(vals)
            for o = 1:numel(writers{w}{3})
                opt = writers{w}{3}{o};
                name = sprintf('corner %s %s %s', writers{w}{2}, vals{k}{1}, opt_text(opt));
                try
                    ref = writers{w}{1}('', vals{k}{2}, opt{:}, 'Backend', 'm');
                catch
                    continue
                end
                try
                    got = jdaifun('', vals{k}{2}, varargin2struct(opt{:}));
                catch err
                    if ~strcmp(err.identifier, 'jdai:unsupported')
                        fprintf('FAIL %s: jdai errors: %s\n', name, err.message);
                        nfail = nfail + 1;
                    end
                    continue
                end
                if isequal(char(ref), char(got)) || ...
                        (strcmp(writers{w}{2}, 'savejson') && same_but_zipdata(char(ref), char(got)))
                    nok = nok + 1;
                elseif strncmp(name, 'corner savejson annotated ArrayToStruct', 39)
                    fprintf('known %s: savejson.m annotates the arrays inside an annotation too\n', name);
                else
                    fprintf('FAIL %s: the output differs from the .m writer''s\n', name);
                    nfail = nfail + 1;
                end
            end
        end
    end

    % output files: the same file as the .m writer's (and Append adds to it)
    f1 = [tempname '.out'];
    f2 = [tempname '.out'];
    files = {{@savejson, 'savejson', {}}, {@savejson, 'savejson', {'Append', 1}}, {@saveyaml, 'saveyaml', {}}, ...
             {@savemsgpack, 'savemsgpack', {}}, {@savebj, 'savebj', {}}};
    for k = 1:numel(files)
        jdaifun = str2func(['jdai.' files{k}{2}]);
        opt = files{k}{3};
        for pass = 1:2
            files{k}{1}('x', [1 2 3], 'FileName', f1, opt{:}, 'Backend', 'm');
            jdaifun('x', [1 2 3], varargin2struct('FileName', f2, opt{:}));
        end
        name = sprintf('corner %s FileName %s', files{k}{2}, opt_text(opt));
        if isequal(read_bytes(f1), read_bytes(f2))
            nok = nok + 1;
        else
            fprintf('FAIL %s: the files differ\n', name);
            nfail = nfail + 1;
        end
        delete(f1);
        delete(f2);
    end

    % version and threads
    v = jdai.version();
    n0 = jdai.threads();
    jdai.threads(2);
    n2 = jdai.threads();
    jdai.threads(n0);
    if ischar(v) && ~isempty(v) && n2 == 2
        nok = nok + 1;
    else
        fprintf('FAIL corner version/threads: version ''%s'', threads(2) gives %d\n', v, n2);
        nfail = nfail + 1;
    end

    % errors: usage, and inputs jdai refuses
    errs = {{'no command', @() jdai_mex(), 'jdai:usage'}, {'unknown command', @() jdai_mex('nosuch'), 'jdai:usage'}, ...
            {'loadjson no input', @() jdai_mex('loadjson'), 'jdai:usage'}, ...
            {'loadmsgpack no input', @() jdai_mex('loadmsgpack'), 'jdai:usage'}, ...
            {'loadyaml no input', @() jdai_mex('loadyaml'), 'jdai:usage'}, ...
            {'loadbj no input', @() jdai_mex('loadbj'), 'jdai:usage'}, ...
            {'savebj usage', @() jdai_mex('savebj', ''), 'jdai:usage'}, ...
            {'savejson usage', @() jdai_mex('savejson', ''), 'jdai:usage'}, ...
            {'savemsgpack usage', @() jdai_mex('savemsgpack', ''), 'jdai:usage'}, ...
            {'saveyaml usage', @() jdai_mex('saveyaml', ''), 'jdai:usage'}, ...
            {'zip usage', @() jdai_mex('zip', uint8(1)), 'jdai:usage'}, ...
            {'zip input', @() jdai_mex('zip', {1}, 'zlib'), 'jdai:usage'}, ...
            {'loadbj input', @() jdai_mex('loadbj', {1}, struct()), 'jdai:input'}, ...
            {'zip method', @() jdai.zip(uint8(1:10), 'nosuch'), ''}};
    for k = 1:numel(errs)
        try
            errs{k}{2}();
            fprintf('FAIL corner %s: no error\n', errs{k}{1});
            nfail = nfail + 1;
        catch err
            if isempty(errs{k}{3}) || strcmp(err.identifier, errs{k}{3})
                nok = nok + 1;
            else
                fprintf('FAIL corner %s: error %s (%s), expected %s\n', errs{k}{1}, err.identifier, ...
                        err.message, errs{k}{3});
                nfail = nfail + 1;
            end
        end
    end

    fprintf('jdai corners: %d as the .m code, %d differ\n', nok, nfail);
    if nfail
        error('test_jdai: %d corner cases differ', nfail);
    end
end

function b = read_bytes(f)
    fid = fopen(f, 'rb');
    b = fread(fid, inf, 'uint8=>uint8')';
    fclose(fid);
end

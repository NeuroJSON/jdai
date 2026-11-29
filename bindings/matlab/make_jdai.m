function make_jdai(lib)
% make_jdai: build the jdai MEX file (the compiled backend of jsonlab) for MATLAB or GNU Octave
%
%   make_jdai                  % links ../../build/libjdai.a (cmake -B build && cmake --build build)
%   make_jdai('/path/libjdai.a')
%
% The result (jdai.mexa64/.mexw64/.mexmaci64 in MATLAB, jdai.mex in Octave) goes next to
% this file; put that folder on the path and loadbj/loadjson/savebj/savejson use it.

here = fileparts(mfilename('fullpath'));
inc = fullfile(here, '..', '..', 'include');
if nargin < 1
    lib = fullfile(here, '..', '..', 'build', 'libjdai.a');
end
if ~exist(lib, 'file')
    error('make_jdai: %s not found; build jdai first (cmake -B build && cmake --build build)', lib);
end

src = fullfile(here, 'jdai_mex.cpp');
old = cd(here);
restore = onCleanup(@() cd(old));

if exist('OCTAVE_VERSION', 'builtin')
    args = {'--mex', '-O2', '-std=c++11', ['-I' inc], '-o', 'jdai.mex', src, lib};
    if ~ispc
        args{end + 1} = '-lpthread';
    end
    mkoctfile(args{:});
else
    flags = 'CXXFLAGS=$CXXFLAGS -std=c++11 -fexceptions -pthread';
    args = {'-O', flags, ['-I' inc], '-output', 'jdai', src, lib};
    if ~ispc
        args{end + 1} = '-lpthread';
    end
    mex(args{:});
end

fprintf('jdai built: %s\n', which('jdai'));

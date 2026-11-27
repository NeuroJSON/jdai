function make_jdi(lib)
% make_jdi: build the jdi MEX file (the compiled backend of jsonlab) for MATLAB or GNU Octave
%
%   make_jdi                  % links ../../build/libjdi.a (cmake -B build && cmake --build build)
%   make_jdi('/path/libjdi.a')
%
% The result (jdi.mexa64/.mexw64/.mexmaci64 in MATLAB, jdi.mex in Octave) goes next to
% this file; put that folder on the path and loadbj/loadjson/savebj/savejson use it.

here = fileparts(mfilename('fullpath'));
inc = fullfile(here, '..', '..', 'include');
if nargin < 1
    lib = fullfile(here, '..', '..', 'build', 'libjdi.a');
end
if ~exist(lib, 'file')
    error('make_jdi: %s not found; build jdi first (cmake -B build && cmake --build build)', lib);
end

src = fullfile(here, 'jdi_mex.cpp');
old = cd(here);
restore = onCleanup(@() cd(old));

if exist('OCTAVE_VERSION', 'builtin')
    args = {'--mex', '-O2', '-std=c++11', ['-I' inc], '-o', 'jdi.mex', src, lib};
    if ~ispc
        args{end + 1} = '-lpthread';
    end
    mkoctfile(args{:});
else
    flags = 'CXXFLAGS=$CXXFLAGS -std=c++11 -fexceptions -pthread';
    args = {'-O', flags, ['-I' inc], '-output', 'jdi', src, lib};
    if ~ispc
        args{end + 1} = '-lpthread';
    end
    mex(args{:});
end

fprintf('jdi built: %s\n', which('jdi'));

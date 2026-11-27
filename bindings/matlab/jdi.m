function varargout = jdi(varargin)
% jdi: the compiled backend of jsonlab (from the jdi library), a MEX file for MATLAB and GNU Octave
%
% jsonlab's loadbj, loadjson, savebj and savejson use it by themselves when it is on the path
% (their 'Backend' option: 'auto', the default; 'mex' requires it; 'm' never uses it). It can also
% be called directly:
%
%   [data, needdecode] = jdi('loadbj', input, opt)        % BJData (input: a file name, or the bytes)
%   [data, needdecode] = jdi('loadubjson', input, opt)    % UBJSON
%   [data, needdecode] = jdi('loadjson', input, opt)      % JSON (a file name, or the text)
%   [data, needdecode, mmap] = jdi('loadbj', input, opt)  % also the JSON-Mmap table (loadjson as well);
%                                                         % opt.MmapOnly: data is the table
%   bytes = jdi('savebj', rootname, obj, opt)             % BJData; opt.FileName writes a file
%   text  = jdi('savejson', rootname, obj, opt)           % JSON
%   ver   = jdi('version')
%   n     = jdi('threads')  /  jdi('threads', n)          % threads for compression and decoding
%
% opt is a struct of jsonlab's options for the matching .m function (names are case-insensitive).
% The results are the ones the .m functions give. needdecode is true when annotations that jdi
% leaves to jsonlab (maps, tables, graphs, ...) remain: run jdatadecode on data then. An option or
% value jdi does not handle raises the error 'jdi:unsupported', and the .m code is used instead.
%
% Build: make_jdi (in this folder), after building the jdi library with CMake.
%
% -- this file is part of jdi (https://github.com/NeuroJSON/jdi); the help of the MEX file of the
%    same name, which MATLAB and Octave run instead of this file when it is built

error('jdi:notbuilt', 'jdi: the MEX file is not built; run make_jdi in %s', fileparts(mfilename('fullpath')));

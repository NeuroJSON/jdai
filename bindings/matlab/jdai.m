function varargout = jdai(varargin)
% jdai: the compiled backend of jsonlab (from the jdai library), a MEX file for MATLAB and GNU Octave
%
% jsonlab's loadbj, loadjson, savebj and savejson use it by themselves when it is on the path
% (their 'Backend' option: 'auto', the default; 'mex' requires it; 'm' never uses it). It can also
% be called directly:
%
%   [data, needdecode] = jdai('loadbj', input, opt)        % BJData (input: a file name, or the bytes)
%   [data, needdecode] = jdai('loadubjson', input, opt)    % UBJSON
%   [data, needdecode] = jdai('loadjson', input, opt)      % JSON (a file name, or the text)
%   [data, needdecode, mmap] = jdai('loadbj', input, opt)  % also the JSON-Mmap table (loadjson as well);
%                                                         % opt.MmapOnly: data is the table
%   bytes = jdai('savebj', rootname, obj, opt)             % BJData; opt.FileName writes a file
%   text  = jdai('savejson', rootname, obj, opt)           % JSON
%   ver   = jdai('version')
%   n     = jdai('threads')  /  jdai('threads', n)          % threads for compression and decoding
%
% opt is a struct of jsonlab's options for the matching .m function (names are case-insensitive).
% The results are the ones the .m functions give. needdecode is true when annotations that jdai
% leaves to jsonlab (maps, tables, graphs, ...) remain: run jdatadecode on data then. An option or
% value jdai does not handle raises the error 'jdai:unsupported', and the .m code is used instead.
%
% Build: make_jdai (in this folder), after building the jdai library with CMake.
%
% -- this file is part of jdai (https://github.com/NeuroJSON/jdai); the help of the MEX file of the
%    same name, which MATLAB and Octave run instead of this file when it is built

error('jdai:notbuilt', 'jdai: the MEX file is not built; run make_jdai in %s', fileparts(mfilename('fullpath')));

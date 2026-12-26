# Security policy

## Supported versions

Security fixes go into the latest release of jdai (the C++/C library, the single headers, `jdaiconv`,
and the Python, MATLAB/Octave, Fortran and WebAssembly bindings) and into `main`. Projects that embed
a copy of `single_include/jdai.hpp` get them by copying the new header.

## Reporting a vulnerability

Please report vulnerabilities privately, not in a public issue: on GitHub, open the repository's
**Security** tab and choose **Report a vulnerability**
(<https://github.com/NeuroJSON/jdai/security/advisories/new>).

Include what is affected (version or commit), how to reproduce it (a program, an input file or a
test case), and what happens: a crash, a hang, memory use without bound, wrong output, or anything
that reads or writes outside what was asked for. Input files are meant to be untrusted: a memory
error, a stack overflow or an unbounded allocation on hostile input counts as a vulnerability.

You can expect an answer within a week. Once a fix is released, the advisory is published with
credit to the reporter, unless you prefer otherwise.

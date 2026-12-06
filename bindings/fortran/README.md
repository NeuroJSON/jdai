# jdai for Fortran

`jdai.f90` is a Fortran 2008 module (`use jdai`) over jdai's C interface (`include/jdai/jdai.h`).
It reads and writes JSON, BJData, UBJSON and MessagePack documents, with JData annotations
decoded and encoded on the way: N-D, complex and compressed (`zlib`, `gzip`, `zstd`, `lz4`, ...)
arrays arrive as ordinary Fortran arrays.

## Reading

```fortran
use jdai
type(jd_value) :: cfg
real(8), allocatable :: node(:,:)
integer, allocatable :: elem(:,:)
complex(8), allocatable :: phi(:,:)
character(len=:), allocatable :: id
real(8) :: omega
integer :: st

cfg = jd_load('input.json')                          ! or jd_parse('{"a":1}'); .bjd/.jdb/.pmat read too
if (.not. jd_ok(cfg)) stop jd_error()
call jd_get(cfg, '$.Session.ID', id)                 ! JSON-Mmap path, JSON Pointer or member name
call jd_get(cfg, '$.Forward.Omega', omega, default=0d0)
call jd_get_array(cfg, '$.Mesh.MeshNode', node)      ! [[x,y,z],...] or an annotated array -> node(Nn,3)
call jd_get_array(cfg, '$.Mesh.MeshElem', elem, stat=st)
call jd_get_array(cfg, '$.Data.DetPhi', phi)         ! complex
call jd_free(cfg)
```

- `jd_get(v, path, out [, default] [, stat])`: `integer`, `integer(8)`, `real(4)`, `real(8)`,
  `logical`, `complex(8)` (from a complex array, `[re, im]` or a real number) and
  `character(len=:), allocatable`. A missing value takes `default`; without `default`, `stat`
  is set to -1, and without `stat` the program stops with a message.
- `jd_get_array(v, path, arr [, stat])`: allocatable 1-D and 2-D `real(8)`, `integer` and
  `complex(8)` arrays, and 3-D `real(8)`. A 1-D list read as 2-D is one row (`1 x n`); a scalar
  is a 1-element array; `[]` and `null` are empty arrays.
- `jd_has`, `jd_kind`, `jd_len`, `jd_ndim`, `jd_shape`, `jd_is_complex`; `jd_find` (a borrowed
  part of a document), `jd_key`/`jd_member` and `jd_item` to walk objects and arrays (1-based).

Documents are read with `JDAI_NUMERIC_ARRAYS + JDAI_LOAD_COLMAJOR` (`JD_DEFAULT_FLAGS`): a
rectangular list `[[1,2,3],[4,5,6]]` and an array annotated `"_ArraySize_":[2,3]` both give
`a(2,3)` with `a(1,:) = [1,2,3]`, in the memory order Fortran uses. Documents read with other
flags (`jd_load(path, flags=...)`) are reordered when their arrays are read.

## Writing

```fortran
type(jd_value) :: out, info
out = jd_object()
info = jd_object()
call jd_set(info, 'ID', 'demo')
call jd_set(out, 'Info', info)               ! out takes info; info is empty afterwards
call jd_set(out, 'MeshNode', node)           ! real, integer and complex arrays, 1-D to 3-D
call jd_set(out, 'DetPhi', phi)
call jd_save('out.jdb', out, compression='zlib')     ! format from the file name
call jd_save('out.json', out, indent=2)
print *, jd_dumps(jd_find(out, 'Info'))
call jd_free(out)
```

A value set into an object or appended to an array belongs to it, and the handle that held it is
cleared; look the member up again with `jd_find` to change it. Borrowed values (`jd_find`,
`jd_item`, `jd_member`) stay valid until their container is changed.

## Building

With CMake: `cmake -S . -B build -DJDAI_BUILD_FORTRAN=ON` builds `libjdai_fortran.a` and
`jdai.mod` (target `jdai_fortran`, which links `jdai_static`), the test `test_jdai_fortran` and
the example `examples/fortran/hello_jdata.f90`.

With a plain Makefile, compile the single header once and link the C++ runtime:

```make
jdai_impl.o: jdai_impl.cpp      # #define JDAI_IMPLEMENTATION + #include "jdai.hpp"
	$(CXX) -std=c++11 -O2 -I$(JDAI)/single_include -c $< -o $@
jdai.o: $(JDAI)/bindings/fortran/jdai.f90
	$(FC) -O2 -c $< -o $@
myprog: myprog.o jdai.o jdai_impl.o
	$(FC) $^ -lstdc++ -lpthread -o $@
```

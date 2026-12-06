!> @file jdai.f90
!> @brief jdai for Fortran 2003+: read and write JSON, BJData, UBJSON and MessagePack documents with
!>        JData annotations (N-D, complex and compressed arrays) through the jdai C interface (jdai.h)
!>
!> Copyright (c) 2026 Qianqian Fang. Dual-licensed under BSD-3-Clause or GPL-3.0-or-later;
!> see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
!>
!> Two layers:
!>   - the C functions themselves (jdai_load_file, jdai_get, jdai_nd_data, ...) as bind(C) interfaces,
!>     for code that wants them as they are;
!>   - a Fortran layer over them: type(jd_value), jd_load/jd_parse, jd_get (scalars, strings),
!>     jd_get_array (allocatable 1-D/2-D integer, real and complex arrays), jd_object/jd_set/
!>     jd_append to build documents, and jd_save/jd_dumps to write them.
!>
!> Documents are read by default with JDAI_NUMERIC_ARRAYS and JDAI_LOAD_COLMAJOR, so that a
!> rectangular JSON list such as [[1,2,3],[4,5,6]] and an annotated array with
!> "_ArraySize_":[2,3] both arrive as a 2x3 column-major array: arr(2,3) in Fortran, with
!> arr(1,:) = [1,2,3]. Arrays are written column-major, and read back in the same shape.
!>
!> Paths: a member name ("Mesh"), a JSON-Mmap path ("$.Mesh.MeshNode", "$.list[2]") or a
!> JSON Pointer ("/Mesh/MeshNode").

module jdai
    use iso_c_binding
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_negative_inf
    implicit none
    private

    !------------------------------------------------------------------------------------------
    ! constants of jdai.h
    !------------------------------------------------------------------------------------------

    ! value kinds (jdai_kind)
    integer(c_int), parameter, public :: JDAI_NULL = 0, JDAI_BOOL = 1, JDAI_NUMBER = 2, JDAI_STRING = 3, &
                                         JDAI_ARRAY = 4, JDAI_OBJECT = 5, JDAI_NDARRAY = 6, JDAI_EXT = 7, &
                                         JDAI_BIGNUM = 8
    ! element types (jdai_dtype)
    integer(c_int), parameter, public :: JDAI_INT8 = 0, JDAI_UINT8 = 1, JDAI_INT16 = 2, JDAI_UINT16 = 3, &
                                         JDAI_INT32 = 4, JDAI_UINT32 = 5, JDAI_INT64 = 6, JDAI_UINT64 = 7, &
                                         JDAI_HALF = 8, JDAI_SINGLE = 9, JDAI_DOUBLE = 10, JDAI_LOGICAL = 11, &
                                         JDAI_CHAR = 12, JDAI_BYTE = 13
    ! file formats (jdai_format)
    integer(c_int), parameter, public :: JDAI_AUTO = 0, JDAI_JSON = 1, JDAI_BJDATA = 2, JDAI_UBJSON = 3, &
                                         JDAI_MSGPACK = 4
    ! memory orders (jdai_order)
    integer(c_int), parameter, public :: JDAI_ROWMAJOR = 0, JDAI_COLMAJOR = 1
    ! load flags
    integer(c_int), parameter, public :: JDAI_NO_DECODE = 1, JDAI_LOAD_ROWMAJOR = 2, JDAI_LOAD_COLMAJOR = 4, &
                                         JDAI_NUMERIC_ARRAYS = 8, JDAI_SOA_COLUMNS = 16, JDAI_ZERO_COPY = 32
    !> the flags jd_load and jd_parse use when none are given
    integer(c_int), parameter, public :: JD_DEFAULT_FLAGS = JDAI_NUMERIC_ARRAYS + JDAI_LOAD_COLMAJOR

    !> save settings (jdai_save_options); jdai_save_options_init fills in the defaults
    type, bind(C), public :: jdai_save_options
        integer(c_int) :: format = 0
        integer(c_int) :: encode = 1
        type(c_ptr) :: compression = c_null_ptr
        integer(c_int) :: level = 0
        integer(c_int64_t) :: compress_min = 300
        integer(c_int) :: shuffle = 0
        integer(c_int) :: compact = 0
        integer(c_int) :: keep_order = 1
        integer(c_int) :: soa = 1
        integer(c_int) :: indent = 0
        integer(c_int) :: float_digits = 0
        integer(c_int) :: align = 0
        integer(c_int) :: reserved(7) = 0
    end type jdai_save_options

    !------------------------------------------------------------------------------------------
    ! the C interface
    !------------------------------------------------------------------------------------------

    public :: jdai_version, jdai_last_error, jdai_save_options_init, jdai_load_file, jdai_load_buffer, &
              jdai_save_file, jdai_save_with, jdai_free_buffer, jdai_free, jdai_copy, jdai_kind_of, jdai_size, &
              jdai_equal, jdai_get_bool, jdai_get_double, jdai_get_int64, jdai_number_dtype, jdai_get_string, &
              jdai_array_get, jdai_object_key, jdai_object_value, jdai_object_find, jdai_nd_dtype, jdai_nd_ndim, &
              jdai_nd_dims, jdai_nd_order, jdai_nd_is_complex, jdai_nd_data, jdai_new_null, jdai_new_bool, &
              jdai_new_double, jdai_new_int64, jdai_new_string, jdai_new_array, jdai_new_object, &
              jdai_new_ndarray, jdai_array_append, jdai_object_set, jdai_parse, jdai_dumps, jdai_get

    interface
        function jdai_version() bind(C, name="jdai_version")
            import :: c_ptr
            type(c_ptr) :: jdai_version
        end function
        function jdai_last_error() bind(C, name="jdai_last_error")
            import :: c_ptr
            type(c_ptr) :: jdai_last_error
        end function
        subroutine jdai_save_options_init(o) bind(C, name="jdai_save_options_init")
            import :: jdai_save_options
            type(jdai_save_options), intent(inout) :: o
        end subroutine
        function jdai_load_file(path, format, flags) bind(C, name="jdai_load_file")
            import :: c_ptr, c_char, c_int
            character(kind=c_char), intent(in) :: path(*)
            integer(c_int), value :: format, flags
            type(c_ptr) :: jdai_load_file
        end function
        function jdai_load_buffer(data, n, format, flags) bind(C, name="jdai_load_buffer")
            import :: c_ptr, c_char, c_int, c_size_t
            character(kind=c_char), intent(in) :: data(*)
            integer(c_size_t), value :: n
            integer(c_int), value :: format, flags
            type(c_ptr) :: jdai_load_buffer
        end function
        function jdai_save_file(path, v, o) bind(C, name="jdai_save_file")
            import :: c_ptr, c_char, c_int, jdai_save_options
            character(kind=c_char), intent(in) :: path(*)
            type(c_ptr), value :: v
            type(jdai_save_options), intent(in) :: o
            integer(c_int) :: jdai_save_file
        end function
        function jdai_save_with(path, v, o) bind(C, name="jdai_save_with")
            import :: c_ptr, c_char, c_int, jdai_save_options
            character(kind=c_char), intent(in) :: path(*)
            type(c_ptr), value :: v
            type(jdai_save_options), intent(in) :: o
            integer(c_int) :: jdai_save_with
        end function
        subroutine jdai_free_buffer(p) bind(C, name="jdai_free_buffer")
            import :: c_ptr
            type(c_ptr), value :: p
        end subroutine
        subroutine jdai_free(v) bind(C, name="jdai_free")
            import :: c_ptr
            type(c_ptr), value :: v
        end subroutine
        function jdai_copy(v) bind(C, name="jdai_copy")
            import :: c_ptr
            type(c_ptr), value :: v
            type(c_ptr) :: jdai_copy
        end function
        function jdai_kind_of(v) bind(C, name="jdai_kind_of")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_kind_of
        end function
        function jdai_size(v) bind(C, name="jdai_size")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t) :: jdai_size
        end function
        function jdai_equal(a, b) bind(C, name="jdai_equal")
            import :: c_ptr, c_int
            type(c_ptr), value :: a, b
            integer(c_int) :: jdai_equal
        end function
        function jdai_get_bool(v) bind(C, name="jdai_get_bool")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_get_bool
        end function
        function jdai_get_double(v) bind(C, name="jdai_get_double")
            import :: c_ptr, c_double
            type(c_ptr), value :: v
            real(c_double) :: jdai_get_double
        end function
        function jdai_get_int64(v) bind(C, name="jdai_get_int64")
            import :: c_ptr, c_int64_t
            type(c_ptr), value :: v
            integer(c_int64_t) :: jdai_get_int64
        end function
        function jdai_number_dtype(v) bind(C, name="jdai_number_dtype")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_number_dtype
        end function
        function jdai_get_string(v, len) bind(C, name="jdai_get_string")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t), intent(out) :: len
            type(c_ptr) :: jdai_get_string
        end function
        function jdai_array_get(v, i) bind(C, name="jdai_array_get")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t), value :: i
            type(c_ptr) :: jdai_array_get
        end function
        function jdai_object_key(v, i, len) bind(C, name="jdai_object_key")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t), value :: i
            integer(c_size_t), intent(out) :: len
            type(c_ptr) :: jdai_object_key
        end function
        function jdai_object_value(v, i) bind(C, name="jdai_object_value")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t), value :: i
            type(c_ptr) :: jdai_object_value
        end function
        function jdai_object_find(v, key) bind(C, name="jdai_object_find")
            import :: c_ptr, c_char
            type(c_ptr), value :: v
            character(kind=c_char), intent(in) :: key(*)
            type(c_ptr) :: jdai_object_find
        end function
        function jdai_nd_dtype(v) bind(C, name="jdai_nd_dtype")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_nd_dtype
        end function
        function jdai_nd_ndim(v) bind(C, name="jdai_nd_ndim")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t) :: jdai_nd_ndim
        end function
        subroutine jdai_nd_dims(v, dims) bind(C, name="jdai_nd_dims")
            import :: c_ptr, c_int64_t
            type(c_ptr), value :: v
            integer(c_int64_t), intent(out) :: dims(*)
        end subroutine
        function jdai_nd_order(v) bind(C, name="jdai_nd_order")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_nd_order
        end function
        function jdai_nd_is_complex(v) bind(C, name="jdai_nd_is_complex")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int) :: jdai_nd_is_complex
        end function
        function jdai_nd_data(v, nbytes) bind(C, name="jdai_nd_data")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: v
            integer(c_size_t), intent(out) :: nbytes
            type(c_ptr) :: jdai_nd_data
        end function
        function jdai_new_null() bind(C, name="jdai_new_null")
            import :: c_ptr
            type(c_ptr) :: jdai_new_null
        end function
        function jdai_new_bool(b) bind(C, name="jdai_new_bool")
            import :: c_ptr, c_int
            integer(c_int), value :: b
            type(c_ptr) :: jdai_new_bool
        end function
        function jdai_new_double(d) bind(C, name="jdai_new_double")
            import :: c_ptr, c_double
            real(c_double), value :: d
            type(c_ptr) :: jdai_new_double
        end function
        function jdai_new_int64(i) bind(C, name="jdai_new_int64")
            import :: c_ptr, c_int64_t
            integer(c_int64_t), value :: i
            type(c_ptr) :: jdai_new_int64
        end function
        function jdai_new_string(s, len) bind(C, name="jdai_new_string")
            import :: c_ptr, c_char, c_size_t
            character(kind=c_char), intent(in) :: s(*)
            integer(c_size_t), value :: len
            type(c_ptr) :: jdai_new_string
        end function
        function jdai_new_array() bind(C, name="jdai_new_array")
            import :: c_ptr
            type(c_ptr) :: jdai_new_array
        end function
        function jdai_new_object() bind(C, name="jdai_new_object")
            import :: c_ptr
            type(c_ptr) :: jdai_new_object
        end function
        function jdai_new_ndarray(t, ndim, dims, order, cplx, data) bind(C, name="jdai_new_ndarray")
            import :: c_ptr, c_int, c_size_t, c_int64_t
            integer(c_int), value :: t
            integer(c_size_t), value :: ndim
            integer(c_int64_t), intent(in) :: dims(*)
            integer(c_int), value :: order, cplx
            type(c_ptr), value :: data
            type(c_ptr) :: jdai_new_ndarray
        end function
        function jdai_array_append(arr, item) bind(C, name="jdai_array_append")
            import :: c_ptr, c_int
            type(c_ptr), value :: arr, item
            integer(c_int) :: jdai_array_append
        end function
        function jdai_object_set(obj, key, item) bind(C, name="jdai_object_set")
            import :: c_ptr, c_char, c_int
            type(c_ptr), value :: obj
            character(kind=c_char), intent(in) :: key(*)
            type(c_ptr), value :: item
            integer(c_int) :: jdai_object_set
        end function
        function jdai_parse(json) bind(C, name="jdai_parse")
            import :: c_ptr, c_char
            character(kind=c_char), intent(in) :: json(*)
            type(c_ptr) :: jdai_parse
        end function
        function jdai_dumps(v, indent) bind(C, name="jdai_dumps")
            import :: c_ptr, c_int
            type(c_ptr), value :: v
            integer(c_int), value :: indent
            type(c_ptr) :: jdai_dumps
        end function
        function jdai_get(v, path) bind(C, name="jdai_get")
            import :: c_ptr, c_char
            type(c_ptr), value :: v
            character(kind=c_char), intent(in) :: path(*)
            type(c_ptr) :: jdai_get
        end function
        function c_strlen(s) bind(C, name="strlen")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: s
            integer(c_size_t) :: c_strlen
        end function
    end interface

    !------------------------------------------------------------------------------------------
    ! the Fortran layer
    !------------------------------------------------------------------------------------------

    !> a jdai value: a document this program owns (owned=.true.: release it with jd_free), or a part of
    !> one (owned=.false.: valid while the document lives)
    type, public :: jd_value
        type(c_ptr) :: p = c_null_ptr
        logical :: owned = .false.
    end type jd_value

    public :: jd_load, jd_parse, jd_free, jd_copy, jd_error, jd_version, jd_find, jd_has, jd_ok, jd_kind, &
              jd_len, jd_ndim, jd_shape, jd_is_complex, jd_item, jd_key, jd_member, jd_get, jd_get_array, &
              jd_object, jd_array, jd_null, jd_scalar, jd_set, jd_append, jd_save, jd_dumps, jd_equal

    !> read a scalar or a string: call jd_get(doc, path, out [, default] [, stat])
    interface jd_get
        module procedure jd_get_i4, jd_get_i8, jd_get_r8, jd_get_r4, jd_get_l, jd_get_str, jd_get_c8
    end interface jd_get

    !> read an array into an allocatable: call jd_get_array(doc, path, arr [, stat])
    interface jd_get_array
        module procedure jd_get_r8_1d, jd_get_r8_2d, jd_get_i4_1d, jd_get_i4_2d, jd_get_c8_1d, jd_get_c8_2d, &
                         jd_get_r8_3d
    end interface jd_get_array

    !> make a value of a Fortran scalar, string or array (the caller owns it)
    interface jd_scalar
        module procedure jd_new_i4, jd_new_i8, jd_new_r8, jd_new_l, jd_new_str, jd_new_c8, &
                         jd_new_r8_1d, jd_new_r8_2d, jd_new_i4_1d, jd_new_i4_2d, jd_new_c8_1d, jd_new_c8_2d, &
                         jd_new_r8_3d
    end interface jd_scalar

    !> set a member of an object: call jd_set(obj, key, value), where value is a scalar, a string,
    !> an array or a jd_value (which the object then owns)
    interface jd_set
        module procedure jd_set_v, jd_set_i4, jd_set_i8, jd_set_r8, jd_set_l, jd_set_str, jd_set_c8, &
                         jd_set_r8_1d, jd_set_r8_2d, jd_set_i4_1d, jd_set_i4_2d, jd_set_c8_1d, jd_set_c8_2d, &
                         jd_set_r8_3d
    end interface jd_set

    !> append to an array: call jd_append(arr, value)
    interface jd_append
        module procedure jd_append_v, jd_append_i4, jd_append_r8, jd_append_str, jd_append_l
    end interface jd_append

contains

    !==========================================================================================
    ! strings
    !==========================================================================================

    !> a Fortran string as a NUL-terminated C string
    pure function c_str(s) result(cs)
        character(len=*), intent(in) :: s
        character(kind=c_char, len=len(s) + 1) :: cs
        cs = s//c_null_char
    end function c_str

    !> a Fortran string of n bytes at a C address (n < 0: up to the NUL)
    function f_str(p, n) result(s)
        type(c_ptr), intent(in) :: p
        integer(c_size_t), intent(in), optional :: n
        character(len=:), allocatable :: s
        character(kind=c_char), pointer :: chars(:)
        integer(c_size_t) :: len, i
        if (.not. c_associated(p)) then
            s = ''
            return
        end if
        if (present(n)) then
            len = n
        else
            len = c_strlen(p)
        end if
        call c_f_pointer(p, chars, [len])
        allocate (character(len=len) :: s)
        do i = 1, len
            s(i:i) = chars(i)
        end do
    end function f_str

    !> the message of the last error on this thread ("" when none)
    function jd_error() result(msg)
        character(len=:), allocatable :: msg
        msg = f_str(jdai_last_error())
    end function jd_error

    !> the jdai version, "major.minor.patch"
    function jd_version() result(ver)
        character(len=:), allocatable :: ver
        ver = f_str(jdai_version())
    end function jd_version

    !==========================================================================================
    ! documents
    !==========================================================================================

    !> read a file (JSON, BJData, UBJSON or MessagePack, from the name or the content), JData decoded;
    !> on failure jd_ok(v) is .false. and jd_error() says why
    function jd_load(path, flags) result(v)
        character(len=*), intent(in) :: path
        integer, intent(in), optional :: flags
        type(jd_value) :: v
        integer(c_int) :: f
        f = JD_DEFAULT_FLAGS
        if (present(flags)) f = int(flags, c_int)
        v%p = jdai_load_file(c_str(path), JDAI_AUTO, f)
        v%owned = c_associated(v%p)
    end function jd_load

    !> read JSON text, JData decoded
    function jd_parse(text, flags) result(v)
        character(len=*), intent(in) :: text
        integer, intent(in), optional :: flags
        type(jd_value) :: v
        integer(c_int) :: f
        f = JD_DEFAULT_FLAGS
        if (present(flags)) f = int(flags, c_int)
        v%p = jdai_load_buffer(text, int(len(text), c_size_t), JDAI_JSON, f)
        v%owned = c_associated(v%p)
    end function jd_parse

    !> release a document this program owns (parts of documents are left alone)
    subroutine jd_free(v)
        type(jd_value), intent(inout) :: v
        if (v%owned .and. c_associated(v%p)) call jdai_free(v%p)
        v%p = c_null_ptr
        v%owned = .false.
    end subroutine jd_free

    !> a deep copy (owned)
    function jd_copy(v) result(c)
        type(jd_value), intent(in) :: v
        type(jd_value) :: c
        c%p = jdai_copy(v%p)
        c%owned = c_associated(c%p)
    end function jd_copy

    !> .true. when v holds a value
    logical function jd_ok(v)
        type(jd_value), intent(in) :: v
        jd_ok = c_associated(v%p)
    end function jd_ok

    !> .true. when a and b hold equal values
    logical function jd_equal(a, b)
        type(jd_value), intent(in) :: a, b
        jd_equal = jdai_equal(a%p, b%p) /= 0
    end function jd_equal

    !==========================================================================================
    ! looking up
    !==========================================================================================

    !> a member ("key"), a JSON-Mmap path ("$.a.b[2]") or a JSON Pointer ("/a/b/2") of v; borrowed.
    !> An empty path is v itself. Not found: jd_ok() of the result is .false.
    function jd_find(v, path) result(sub)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        type(jd_value) :: sub
        sub%owned = .false.
        if (.not. c_associated(v%p)) return
        if (len_trim(path) == 0 .or. trim(path) == '$') then
            sub%p = v%p
        else if (jdai_kind_of(v%p) /= JDAI_OBJECT .and. jdai_kind_of(v%p) /= JDAI_ARRAY) then
            sub%p = c_null_ptr
        else
            sub%p = jdai_get(v%p, c_str(trim(path)))
        end if
    end function jd_find

    !> .true. when the path names a value (null counts as no value)
    logical function jd_has(v, path)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        type(jd_value) :: sub
        sub = jd_find(v, path)
        jd_has = c_associated(sub%p)
        if (jd_has) jd_has = jdai_kind_of(sub%p) /= JDAI_NULL
    end function jd_has

    !> the kind of a value (JDAI_NULL ... JDAI_BIGNUM); JDAI_NULL when there is none
    integer function jd_kind(v, path)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: path
        type(jd_value) :: sub
        sub = v
        if (present(path)) sub = jd_find(v, path)
        jd_kind = JDAI_NULL
        if (c_associated(sub%p)) jd_kind = jdai_kind_of(sub%p)
    end function jd_kind

    !> items (array), members (object), elements (N-D array); 1 for scalars, 0 for null or none
    integer function jd_len(v, path)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: path
        type(jd_value) :: sub
        sub = v
        if (present(path)) sub = jd_find(v, path)
        jd_len = 0
        if (c_associated(sub%p)) jd_len = int(jdai_size(sub%p))
    end function jd_len

    !> the number of dimensions: of an N-D array, 1 for a list, 0 for a scalar or none
    integer function jd_ndim(v, path)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: path
        type(jd_value) :: sub
        sub = v
        if (present(path)) sub = jd_find(v, path)
        jd_ndim = 0
        if (.not. c_associated(sub%p)) return
        select case (jdai_kind_of(sub%p))
        case (JDAI_NDARRAY)
            jd_ndim = int(jdai_nd_ndim(sub%p))
        case (JDAI_ARRAY)
            jd_ndim = 1
        end select
    end function jd_ndim

    !> the dimensions (logical order: as Fortran declares the array); [n] for a list, [] for a scalar
    function jd_shape(v, path) result(dims)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: path
        integer(c_int64_t), allocatable :: dims(:)
        type(jd_value) :: sub
        sub = v
        if (present(path)) sub = jd_find(v, path)
        allocate (dims(0))
        if (.not. c_associated(sub%p)) return
        select case (jdai_kind_of(sub%p))
        case (JDAI_NDARRAY)
            deallocate (dims)
            allocate (dims(jdai_nd_ndim(sub%p)))
            if (size(dims) > 0) call jdai_nd_dims(sub%p, dims)
        case (JDAI_ARRAY)
            dims = [int(jdai_size(sub%p), c_int64_t)]
        end select
    end function jd_shape

    !> .true. for a complex N-D array
    logical function jd_is_complex(v, path)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: path
        type(jd_value) :: sub
        sub = v
        if (present(path)) sub = jd_find(v, path)
        jd_is_complex = .false.
        if (.not. c_associated(sub%p)) return
        if (jdai_kind_of(sub%p) == JDAI_NDARRAY) jd_is_complex = jdai_nd_is_complex(sub%p) /= 0
    end function jd_is_complex

    !> the i-th item (1-based) of an array; borrowed
    function jd_item(v, i) result(sub)
        type(jd_value), intent(in) :: v
        integer, intent(in) :: i
        type(jd_value) :: sub
        sub%owned = .false.
        sub%p = c_null_ptr
        if (.not. c_associated(v%p)) return
        if (jdai_kind_of(v%p) /= JDAI_ARRAY) return
        if (i < 1 .or. i > int(jdai_size(v%p))) return
        sub%p = jdai_array_get(v%p, int(i - 1, c_size_t))
    end function jd_item

    !> the key of the i-th member (1-based) of an object
    function jd_key(v, i) result(key)
        type(jd_value), intent(in) :: v
        integer, intent(in) :: i
        character(len=:), allocatable :: key
        integer(c_size_t) :: n
        type(c_ptr) :: p
        key = ''
        if (.not. c_associated(v%p)) return
        if (jdai_kind_of(v%p) /= JDAI_OBJECT) return
        if (i < 1 .or. i > int(jdai_size(v%p))) return
        p = jdai_object_key(v%p, int(i - 1, c_size_t), n)
        key = f_str(p, n)
    end function jd_key

    !> the value of the i-th member (1-based) of an object; borrowed
    function jd_member(v, i) result(sub)
        type(jd_value), intent(in) :: v
        integer, intent(in) :: i
        type(jd_value) :: sub
        sub%owned = .false.
        sub%p = c_null_ptr
        if (.not. c_associated(v%p)) return
        if (jdai_kind_of(v%p) /= JDAI_OBJECT) return
        if (i < 1 .or. i > int(jdai_size(v%p))) return
        sub%p = jdai_object_value(v%p, int(i - 1, c_size_t))
    end function jd_member

    !==========================================================================================
    ! scalars
    !==========================================================================================

    !> the first element of a number, boolean, 1-element array or list, as a double; ok=.false. if none
    recursive subroutine scalar_value(p, re, im, ok)
        type(c_ptr), intent(in) :: p
        real(c_double), intent(out) :: re, im
        logical, intent(out) :: ok
        real(c_double), allocatable :: buf(:)
        type(c_ptr) :: q
        character(len=:), allocatable :: s
        integer(c_size_t) :: n
        re = 0
        im = 0
        ok = .false.
        if (.not. c_associated(p)) return
        select case (jdai_kind_of(p))
        case (JDAI_NUMBER, JDAI_BIGNUM)
            re = jdai_get_double(p)
            ok = .true.
        case (JDAI_BOOL)
            re = merge(1.0_c_double, 0.0_c_double, jdai_get_bool(p) /= 0)
            ok = .true.
        case (JDAI_STRING)
            ! JData special values
            s = f_str(jdai_get_string(p, n), n)
            select case (s)
            case ('_NaN_')
                re = ieee_value(re, ieee_quiet_nan)
                ok = .true.
            case ('_Inf_', '+_Inf_')
                re = ieee_value(re, ieee_positive_inf)
                ok = .true.
            case ('-_Inf_')
                re = ieee_value(re, ieee_negative_inf)
                ok = .true.
            end select
        case (JDAI_NDARRAY)
            if (jdai_size(p) >= 1) then
                call nd_to_double(p, buf, im_part=.false.)
                re = buf(1)
                if (jdai_nd_is_complex(p) /= 0) then
                    call nd_to_double(p, buf, im_part=.true.)
                    im = buf(1)
                end if
                ok = .true.
            end if
        case (JDAI_ARRAY)
            ! [re, im] for a complex number, or a 1-element list
            if (jdai_size(p) >= 1) then
                q = jdai_array_get(p, 0_c_size_t)
                call scalar_value(q, re, im, ok)
                if (ok .and. jdai_size(p) >= 2) then
                    q = jdai_array_get(p, 1_c_size_t)
                    if (jdai_kind_of(q) == JDAI_NUMBER) im = jdai_get_double(q)
                end if
            end if
        end select
    end subroutine scalar_value

    !> common handling of a missing value: default if given, else stat=-1 (or stop when stat is absent)
    subroutine missing(path, has_default, stat)
        character(len=*), intent(in) :: path
        logical, intent(in) :: has_default
        integer, intent(out), optional :: stat
        if (has_default) then
            if (present(stat)) stat = 0
            return
        end if
        if (present(stat)) then
            stat = -1
        else
            write (*, '(3A)') 'jdai: no value at "', trim(path), '"'
            error stop 1
        end if
    end subroutine missing

    subroutine jd_get_r8(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(8), intent(out) :: out
        real(8), intent(in), optional :: default
        integer, intent(out), optional :: stat
        real(c_double) :: re, im
        logical :: ok
        type(jd_value) :: sub
        sub = jd_find(v, path)
        call scalar_value(sub%p, re, im, ok)
        if (ok) then
            out = re
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_r8

    subroutine jd_get_r4(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(4), intent(out) :: out
        real(4), intent(in), optional :: default
        integer, intent(out), optional :: stat
        real(8) :: d
        integer :: st
        call jd_get_r8(v, path, d, stat=st)
        if (st == 0) then
            out = real(d, 4)
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_r4

    subroutine jd_get_i8(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        integer(8), intent(out) :: out
        integer(8), intent(in), optional :: default
        integer, intent(out), optional :: stat
        type(jd_value) :: sub
        real(c_double) :: re, im
        logical :: ok
        sub = jd_find(v, path)
        ok = .false.
        if (c_associated(sub%p)) then
            if (jdai_kind_of(sub%p) == JDAI_NUMBER) then
                out = jdai_get_int64(sub%p)
                ok = .true.
            end if
        end if
        if (.not. ok) then
            call scalar_value(sub%p, re, im, ok)
            if (ok) out = nint(re, 8)
        end if
        if (ok) then
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_i8

    subroutine jd_get_i4(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        integer(4), intent(out) :: out
        integer(4), intent(in), optional :: default
        integer, intent(out), optional :: stat
        integer(8) :: i8
        integer :: st
        call jd_get_i8(v, path, i8, stat=st)
        if (st == 0) then
            out = int(i8, 4)
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_i4

    !> a boolean; a number is .true. when not 0, a string when "true", "yes", "y", "on" or "1"
    subroutine jd_get_l(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        logical, intent(out) :: out
        logical, intent(in), optional :: default
        integer, intent(out), optional :: stat
        type(jd_value) :: sub
        real(c_double) :: re, im
        logical :: ok
        character(len=:), allocatable :: s
        integer(c_size_t) :: n
        sub = jd_find(v, path)
        ok = .false.
        if (c_associated(sub%p)) then
            if (jdai_kind_of(sub%p) == JDAI_STRING) then
                s = lower(f_str(jdai_get_string(sub%p, n), n))
                out = (s == 'true' .or. s == 'yes' .or. s == 'y' .or. s == 'on' .or. s == '1')
                ok = .true.
            end if
        end if
        if (.not. ok) then
            call scalar_value(sub%p, re, im, ok)
            if (ok) out = abs(re) > 0
        end if
        if (ok) then
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_l

    !> a string; a number is written with list-directed formatting
    subroutine jd_get_str(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        character(len=:), allocatable, intent(out) :: out
        character(len=*), intent(in), optional :: default
        integer, intent(out), optional :: stat
        type(jd_value) :: sub
        integer(c_size_t) :: n
        character(len=64) :: buf
        logical :: ok
        sub = jd_find(v, path)
        ok = .false.
        if (c_associated(sub%p)) then
            select case (jdai_kind_of(sub%p))
            case (JDAI_STRING, JDAI_BIGNUM)
                out = f_str(jdai_get_string(sub%p, n), n)
                ok = .true.
            case (JDAI_NUMBER)
                write (buf, '(G0)') jdai_get_double(sub%p)
                out = trim(adjustl(buf))
                ok = .true.
            case (JDAI_BOOL)
                out = merge('true ', 'false', jdai_get_bool(sub%p) /= 0)
                out = trim(out)
                ok = .true.
            end select
        end if
        if (ok) then
            if (present(stat)) stat = 0
        else
            if (present(default)) then
                out = default
            else
                out = ''
            end if
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_str

    !> a complex number: a complex N-D array's first element, [re, im], or a real number
    subroutine jd_get_c8(v, path, out, default, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        complex(8), intent(out) :: out
        complex(8), intent(in), optional :: default
        integer, intent(out), optional :: stat
        type(jd_value) :: sub
        real(c_double) :: re, im
        logical :: ok
        real(c_double), allocatable :: buf(:)
        sub = jd_find(v, path)
        call scalar_value(sub%p, re, im, ok)
        if (ok .and. c_associated(sub%p)) then
            ! [re, im] read as a real 2-vector
            if (jdai_kind_of(sub%p) == JDAI_NDARRAY .and. jdai_size(sub%p) == 2) then
                if (jdai_nd_is_complex(sub%p) == 0) then
                    call nd_to_double(sub%p, buf, .false.)
                    re = buf(1)
                    im = buf(2)
                end if
            end if
        end if
        if (ok) then
            out = cmplx(re, im, kind=8)
            if (present(stat)) stat = 0
        else
            if (present(default)) out = default
            call missing(path, present(default), stat)
        end if
    end subroutine jd_get_c8

    pure function lower(s) result(t)
        character(len=*), intent(in) :: s
        character(len=len(s)) :: t
        integer :: i
        t = s
        do i = 1, len(s)
            if (s(i:i) >= 'A' .and. s(i:i) <= 'Z') t(i:i) = achar(iachar(s(i:i)) + 32)
        end do
    end function lower

    !==========================================================================================
    ! arrays: reading
    !==========================================================================================

    !> the elements of an N-D array as doubles, in column-major order (the real or the imaginary part)
    subroutine nd_to_double(p, out, im_part)
        type(c_ptr), intent(in) :: p
        real(c_double), allocatable, intent(out) :: out(:)
        logical, intent(in) :: im_part
        integer(c_size_t) :: n, nb, stride, off, i
        type(c_ptr) :: data
        integer(c_int8_t), pointer :: i8(:)
        integer(c_int16_t), pointer :: i16(:)
        integer(c_int32_t), pointer :: i32(:)
        integer(c_int64_t), pointer :: i64(:)
        real(c_float), pointer :: f32(:)
        real(c_double), pointer :: f64(:)
        integer(c_int64_t), allocatable :: dims(:)
        logical :: cplx
        real(c_double), allocatable :: tmp(:)

        n = jdai_size(p)
        allocate (out(n))
        if (n == 0) return
        cplx = jdai_nd_is_complex(p) /= 0
        if (im_part .and. .not. cplx) then
            out = 0
            return
        end if
        stride = merge(2_c_size_t, 1_c_size_t, cplx)
        off = merge(1_c_size_t, 0_c_size_t, im_part)
        data = jdai_nd_data(p, nb)
        select case (jdai_nd_dtype(p))
        case (JDAI_INT8, JDAI_LOGICAL, JDAI_CHAR, JDAI_BYTE)
            call c_f_pointer(data, i8, [n * stride])
            out = [(real(i8(1 + off + (i - 1) * stride), c_double), i=1, n)]
        case (JDAI_UINT8)
            call c_f_pointer(data, i8, [n * stride])
            out = [(real(iand(int(i8(1 + off + (i - 1) * stride), 8), 255_8), c_double), i=1, n)]
        case (JDAI_INT16)
            call c_f_pointer(data, i16, [n * stride])
            out = [(real(i16(1 + off + (i - 1) * stride), c_double), i=1, n)]
        case (JDAI_UINT16)
            call c_f_pointer(data, i16, [n * stride])
            out = [(real(iand(int(i16(1 + off + (i - 1) * stride), 8), 65535_8), c_double), i=1, n)]
        case (JDAI_INT32)
            call c_f_pointer(data, i32, [n * stride])
            out = [(real(i32(1 + off + (i - 1) * stride), c_double), i=1, n)]
        case (JDAI_UINT32)
            call c_f_pointer(data, i32, [n * stride])
            out = [(real(iand(int(i32(1 + off + (i - 1) * stride), 8), 4294967295_8), c_double), i=1, n)]
        case (JDAI_INT64, JDAI_UINT64)
            call c_f_pointer(data, i64, [n * stride])
            out = [(real(i64(1 + off + (i - 1) * stride), c_double), i=1, n)]
        case (JDAI_SINGLE)
            call c_f_pointer(data, f32, [n * stride])
            out = [(real(f32(1 + off + (i - 1) * stride), c_double), i=1, n)]
        case (JDAI_DOUBLE)
            call c_f_pointer(data, f64, [n * stride])
            out = [(f64(1 + off + (i - 1) * stride), i=1, n)]
        case default
            write (*, '(A)') 'jdai: unsupported array element type (half)'
            out = 0
        end select

        ! a row-major array (a document read without JDAI_LOAD_COLMAJOR): reorder to column-major
        if (jdai_nd_order(p) == JDAI_ROWMAJOR .and. jdai_nd_ndim(p) > 1) then
            allocate (dims(jdai_nd_ndim(p)))
            call jdai_nd_dims(p, dims)
            tmp = out
            call rowmajor_to_colmajor(tmp, dims, out)
        end if
    end subroutine nd_to_double

    !> reorder the elements of an N-D array of these (logical) dims from row-major to column-major
    subroutine rowmajor_to_colmajor(src, dims, dst)
        real(c_double), intent(in) :: src(:)
        integer(c_int64_t), intent(in) :: dims(:)
        real(c_double), intent(inout) :: dst(:)
        integer(c_int64_t) :: idx(size(dims)), i, k, rlin, clin, rstride, cstride
        integer :: d, nd
        nd = size(dims)
        idx = 0
        do i = 1, size(src, kind=c_int64_t)
            ! idx: the subscript of the i-th element in column-major order
            clin = i - 1
            do d = 1, nd
                idx(d) = mod(clin, dims(d))
                clin = clin / dims(d)
            end do
            rlin = 0
            rstride = 1
            do d = nd, 1, -1
                rlin = rlin + idx(d) * rstride
                rstride = rstride * dims(d)
            end do
            dst(i) = src(rlin + 1)
        end do
        if (.false.) then
            k = 0
            cstride = 0
        end if
    end subroutine rowmajor_to_colmajor

    !> the value at a path as a flat list of doubles (real and imaginary parts) with its dims;
    !> found=.false. when there is none. Lists of numbers (and of [re,im] pairs) are accepted too.
    recursive subroutine flat_values(p, re, im, dims, cplx, found)
        type(c_ptr), intent(in) :: p
        real(c_double), allocatable, intent(out) :: re(:), im(:)
        integer(c_int64_t), allocatable, intent(out) :: dims(:)
        logical, intent(out) :: cplx, found
        integer(c_size_t) :: n, i
        type(c_ptr) :: q
        real(c_double) :: r, m
        logical :: ok
        found = .false.
        cplx = .false.
        allocate (re(0), im(0), dims(0))
        if (.not. c_associated(p)) return
        select case (jdai_kind_of(p))
        case (JDAI_NDARRAY)
            call nd_to_double(p, re, .false.)
            cplx = jdai_nd_is_complex(p) /= 0
            call nd_to_double(p, im, .true.)
            deallocate (dims)
            allocate (dims(jdai_nd_ndim(p)))
            if (size(dims) > 0) call jdai_nd_dims(p, dims)
            found = .true.
        case (JDAI_NUMBER, JDAI_BOOL, JDAI_BIGNUM, JDAI_STRING)
            call scalar_value(p, r, m, ok)
            if (.not. ok) return
            re = [r]
            im = [m]
            dims = [1_c_int64_t]
            found = .true.
        case (JDAI_ARRAY)
            ! an empty or a non-rectangular list: take the numbers it holds, in order
            n = jdai_size(p)
            deallocate (re, im)
            allocate (re(n), im(n))
            do i = 1, n
                q = jdai_array_get(p, i - 1)
                call scalar_value(q, r, m, ok)
                if (.not. ok) then
                    r = 0
                    m = 0
                end if
                re(i) = r
                im(i) = m
                if (abs(m) > 0) cplx = .true.
            end do
            dims = [int(n, c_int64_t)]
            found = .true.
        case (JDAI_NULL)
            dims = [0_c_int64_t]
            found = .true.
        end select
    end subroutine flat_values

    !> the 2-D shape for values of these dims: a 1-D list of n is one row (1 x n); 3-D and higher fold
    !> the trailing dimensions into the second
    subroutine shape2d(dims, n, n1, n2)
        integer(c_int64_t), intent(in) :: dims(:)
        integer(c_size_t), intent(in) :: n
        integer, intent(out) :: n1, n2
        select case (size(dims))
        case (0)
            n1 = int(min(n, 1_c_size_t))
            n2 = n1
        case (1)
            n1 = merge(1, 0, n > 0)
            n2 = int(n)
        case default
            n1 = int(dims(1))
            if (n1 > 0) then
                n2 = int(n / n1)
            else
                n2 = 0
            end if
        end select
    end subroutine shape2d

    subroutine get_flat(v, path, re, im, dims, cplx, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(c_double), allocatable, intent(out) :: re(:), im(:)
        integer(c_int64_t), allocatable, intent(out) :: dims(:)
        logical, intent(out) :: cplx
        integer, intent(out), optional :: stat
        type(jd_value) :: sub
        logical :: found
        sub = jd_find(v, path)
        call flat_values(sub%p, re, im, dims, cplx, found)
        if (found) then
            if (present(stat)) stat = 0
        else
            call missing(path, .false., stat)
        end if
    end subroutine get_flat

    subroutine jd_get_r8_1d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(8), allocatable, intent(out) :: arr(:)
        integer, intent(out), optional :: stat
        real(c_double), allocatable :: re(:), im(:)
        integer(c_int64_t), allocatable :: dims(:)
        logical :: cplx
        integer :: st
        call get_flat(v, path, re, im, dims, cplx, st)
        if (present(stat)) stat = st
        if (st /= 0) then
            allocate (arr(0))
            if (.not. present(stat)) call missing(path, .false.)
            return
        end if
        arr = re
    end subroutine jd_get_r8_1d

    subroutine jd_get_r8_2d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(8), allocatable, intent(out) :: arr(:, :)
        integer, intent(out), optional :: stat
        real(c_double), allocatable :: re(:), im(:)
        integer(c_int64_t), allocatable :: dims(:)
        logical :: cplx
        integer :: st, n1, n2
        call get_flat(v, path, re, im, dims, cplx, st)
        if (present(stat)) stat = st
        if (st /= 0) then
            allocate (arr(0, 0))
            if (.not. present(stat)) call missing(path, .false.)
            return
        end if
        call shape2d(dims, size(re, kind=c_size_t), n1, n2)
        allocate (arr(n1, n2))
        if (n1 * n2 > 0) arr = reshape(re(1:n1 * n2), [n1, n2])
    end subroutine jd_get_r8_2d

    subroutine jd_get_r8_3d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        real(8), allocatable, intent(out) :: arr(:, :, :)
        integer, intent(out), optional :: stat
        real(c_double), allocatable :: re(:), im(:)
        integer(c_int64_t), allocatable :: dims(:)
        integer :: d3(3)
        logical :: cplx
        integer :: st
        call get_flat(v, path, re, im, dims, cplx, st)
        if (present(stat)) stat = st
        if (st /= 0) then
            allocate (arr(0, 0, 0))
            if (.not. present(stat)) call missing(path, .false.)
            return
        end if
        d3 = 1
        if (size(dims) >= 1) d3(1) = int(dims(1))
        if (size(dims) >= 2) d3(2) = int(dims(2))
        if (size(dims) >= 3) d3(3) = int(size(re) / max(1, d3(1) * d3(2)))
        if (size(re) == 0) d3 = 0
        allocate (arr(d3(1), d3(2), d3(3)))
        if (size(arr) > 0) arr = reshape(re(1:size(arr)), d3)
    end subroutine jd_get_r8_3d

    subroutine jd_get_i4_1d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        integer, allocatable, intent(out) :: arr(:)
        integer, intent(out), optional :: stat
        real(8), allocatable :: d(:)
        integer :: st
        call jd_get_r8_1d(v, path, d, st)
        if (present(stat)) stat = st
        if (st /= 0 .and. .not. present(stat)) call missing(path, .false.)
        arr = nint(d)
    end subroutine jd_get_i4_1d

    subroutine jd_get_i4_2d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        integer, allocatable, intent(out) :: arr(:, :)
        integer, intent(out), optional :: stat
        real(8), allocatable :: d(:, :)
        integer :: st
        call jd_get_r8_2d(v, path, d, st)
        if (present(stat)) stat = st
        if (st /= 0 .and. .not. present(stat)) call missing(path, .false.)
        allocate (arr(size(d, 1), size(d, 2)))
        arr = nint(d)
    end subroutine jd_get_i4_2d

    subroutine jd_get_c8_1d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        complex(8), allocatable, intent(out) :: arr(:)
        integer, intent(out), optional :: stat
        real(c_double), allocatable :: re(:), im(:)
        integer(c_int64_t), allocatable :: dims(:)
        logical :: cplx
        integer :: st
        call get_flat(v, path, re, im, dims, cplx, st)
        if (present(stat)) stat = st
        if (st /= 0) then
            allocate (arr(0))
            if (.not. present(stat)) call missing(path, .false.)
            return
        end if
        arr = cmplx(re, im, kind=8)
    end subroutine jd_get_c8_1d

    subroutine jd_get_c8_2d(v, path, arr, stat)
        type(jd_value), intent(in) :: v
        character(len=*), intent(in) :: path
        complex(8), allocatable, intent(out) :: arr(:, :)
        integer, intent(out), optional :: stat
        real(c_double), allocatable :: re(:), im(:)
        integer(c_int64_t), allocatable :: dims(:)
        logical :: cplx
        integer :: st, n1, n2
        call get_flat(v, path, re, im, dims, cplx, st)
        if (present(stat)) stat = st
        if (st /= 0) then
            allocate (arr(0, 0))
            if (.not. present(stat)) call missing(path, .false.)
            return
        end if
        call shape2d(dims, size(re, kind=c_size_t), n1, n2)
        allocate (arr(n1, n2))
        if (n1 * n2 > 0) arr = reshape(cmplx(re(1:n1 * n2), im(1:n1 * n2), kind=8), [n1, n2])
    end subroutine jd_get_c8_2d

    !==========================================================================================
    ! building
    !==========================================================================================

    !> a new, empty object (owned)
    function jd_object() result(v)
        type(jd_value) :: v
        v%p = jdai_new_object()
        v%owned = .true.
    end function jd_object

    !> a new, empty array (owned)
    function jd_array() result(v)
        type(jd_value) :: v
        v%p = jdai_new_array()
        v%owned = .true.
    end function jd_array

    !> a null (owned)
    function jd_null() result(v)
        type(jd_value) :: v
        v%p = jdai_new_null()
        v%owned = .true.
    end function jd_null

    function wrap(p) result(v)
        type(c_ptr), intent(in) :: p
        type(jd_value) :: v
        v%p = p
        v%owned = .true.
    end function wrap

    function jd_new_i4(x) result(v)
        integer(4), intent(in) :: x
        type(jd_value) :: v
        v = wrap(jdai_new_int64(int(x, c_int64_t)))
    end function jd_new_i4

    function jd_new_i8(x) result(v)
        integer(8), intent(in) :: x
        type(jd_value) :: v
        v = wrap(jdai_new_int64(int(x, c_int64_t)))
    end function jd_new_i8

    function jd_new_r8(x) result(v)
        real(8), intent(in) :: x
        type(jd_value) :: v
        v = wrap(jdai_new_double(real(x, c_double)))
    end function jd_new_r8

    function jd_new_l(x) result(v)
        logical, intent(in) :: x
        type(jd_value) :: v
        v = wrap(jdai_new_bool(merge(1_c_int, 0_c_int, x)))
    end function jd_new_l

    function jd_new_str(x) result(v)
        character(len=*), intent(in) :: x
        type(jd_value) :: v
        v = wrap(jdai_new_string(x, int(len(x), c_size_t)))
    end function jd_new_str

    !> a complex scalar, as a 1-element complex array
    function jd_new_c8(x) result(v)
        complex(8), intent(in) :: x
        type(jd_value) :: v
        complex(c_double_complex), target :: buf(1)
        integer(c_int64_t) :: dims(1)
        buf(1) = x
        dims = 1
        v = wrap(jdai_new_ndarray(JDAI_DOUBLE, 1_c_size_t, dims, JDAI_COLMAJOR, 1_c_int, c_loc(buf)))
    end function jd_new_c8

    function nd(t, dims, cplx, data) result(v)
        integer(c_int), intent(in) :: t
        integer(c_int64_t), intent(in) :: dims(:)
        logical, intent(in) :: cplx
        type(c_ptr), intent(in) :: data
        type(jd_value) :: v
        v = wrap(jdai_new_ndarray(t, size(dims, kind=c_size_t), dims, JDAI_COLMAJOR, merge(1_c_int, 0_c_int, cplx), data))
    end function nd

    function jd_new_r8_1d(x) result(v)
        real(8), intent(in) :: x(:)
        type(jd_value) :: v
        real(c_double), allocatable, target :: buf(:)
        buf = x
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_DOUBLE, [size(x, kind=c_int64_t)], .false., c_loc(buf))
    end function jd_new_r8_1d

    function jd_new_r8_2d(x) result(v)
        real(8), intent(in) :: x(:, :)
        type(jd_value) :: v
        real(c_double), allocatable, target :: buf(:)
        buf = reshape(x, [size(x)])
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_DOUBLE, [size(x, 1, kind=c_int64_t), size(x, 2, kind=c_int64_t)], .false., c_loc(buf))
    end function jd_new_r8_2d

    function jd_new_r8_3d(x) result(v)
        real(8), intent(in) :: x(:, :, :)
        type(jd_value) :: v
        real(c_double), allocatable, target :: buf(:)
        buf = reshape(x, [size(x)])
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_DOUBLE, [size(x, 1, kind=c_int64_t), size(x, 2, kind=c_int64_t), size(x, 3, kind=c_int64_t)], &
               .false., c_loc(buf))
    end function jd_new_r8_3d

    function jd_new_i4_1d(x) result(v)
        integer, intent(in) :: x(:)
        type(jd_value) :: v
        integer(c_int32_t), allocatable, target :: buf(:)
        buf = int(x, c_int32_t)
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_INT32, [size(x, kind=c_int64_t)], .false., c_loc(buf))
    end function jd_new_i4_1d

    function jd_new_i4_2d(x) result(v)
        integer, intent(in) :: x(:, :)
        type(jd_value) :: v
        integer(c_int32_t), allocatable, target :: buf(:)
        buf = int(reshape(x, [size(x)]), c_int32_t)
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_INT32, [size(x, 1, kind=c_int64_t), size(x, 2, kind=c_int64_t)], .false., c_loc(buf))
    end function jd_new_i4_2d

    function jd_new_c8_1d(x) result(v)
        complex(8), intent(in) :: x(:)
        type(jd_value) :: v
        complex(c_double_complex), allocatable, target :: buf(:)
        buf = x
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_DOUBLE, [size(x, kind=c_int64_t)], .true., c_loc(buf))
    end function jd_new_c8_1d

    function jd_new_c8_2d(x) result(v)
        complex(8), intent(in) :: x(:, :)
        type(jd_value) :: v
        complex(c_double_complex), allocatable, target :: buf(:)
        buf = reshape(x, [size(x)])
        if (size(buf) == 0) then
            v = jd_array()
            return
        end if
        v = nd(JDAI_DOUBLE, [size(x, 1, kind=c_int64_t), size(x, 2, kind=c_int64_t)], .true., c_loc(buf))
    end function jd_new_c8_2d

    !> set obj[key] = item; the object takes item, and item is then empty (jd_ok(item) is .false.).
    !> To change the member afterwards, look it up again: jd_find(obj, key). Borrowed values (from
    !> jd_find, jd_item, jd_member) are valid until their container is changed.
    subroutine jd_set_v(obj, key, item)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        type(jd_value), intent(inout) :: item
        integer(c_int) :: rc
        if (.not. c_associated(obj%p) .or. .not. c_associated(item%p)) return
        rc = jdai_object_set(obj%p, c_str(key), item%p)
        ! the object took the value and released its handle
        item%p = c_null_ptr
        item%owned = .false.
    end subroutine jd_set_v

    subroutine jd_set_i4(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        integer(4), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_i4(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_i4

    subroutine jd_set_i8(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        integer(8), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_i8(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_i8

    subroutine jd_set_r8(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        real(8), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_r8(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_r8

    subroutine jd_set_l(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        logical, intent(in) :: x
        type(jd_value) :: item
        item = jd_new_l(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_l

    subroutine jd_set_str(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        character(len=*), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_str(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_str

    subroutine jd_set_c8(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        complex(8), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_c8(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_c8

    subroutine jd_set_r8_1d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        real(8), intent(in) :: x(:)
        type(jd_value) :: item
        item = jd_new_r8_1d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_r8_1d

    subroutine jd_set_r8_2d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        real(8), intent(in) :: x(:, :)
        type(jd_value) :: item
        item = jd_new_r8_2d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_r8_2d

    subroutine jd_set_r8_3d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        real(8), intent(in) :: x(:, :, :)
        type(jd_value) :: item
        item = jd_new_r8_3d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_r8_3d

    subroutine jd_set_i4_1d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        integer, intent(in) :: x(:)
        type(jd_value) :: item
        item = jd_new_i4_1d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_i4_1d

    subroutine jd_set_i4_2d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        integer, intent(in) :: x(:, :)
        type(jd_value) :: item
        item = jd_new_i4_2d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_i4_2d

    subroutine jd_set_c8_1d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        complex(8), intent(in) :: x(:)
        type(jd_value) :: item
        item = jd_new_c8_1d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_c8_1d

    subroutine jd_set_c8_2d(obj, key, x)
        type(jd_value), intent(inout) :: obj
        character(len=*), intent(in) :: key
        complex(8), intent(in) :: x(:, :)
        type(jd_value) :: item
        item = jd_new_c8_2d(x)
        call jd_set_v(obj, key, item)
    end subroutine jd_set_c8_2d

    !> append item to an array; the array takes item, and item is then empty
    subroutine jd_append_v(arr, item)
        type(jd_value), intent(inout) :: arr
        type(jd_value), intent(inout) :: item
        integer(c_int) :: rc
        if (.not. c_associated(arr%p) .or. .not. c_associated(item%p)) return
        rc = jdai_array_append(arr%p, item%p)
        ! the array took the value and released its handle
        item%p = c_null_ptr
        item%owned = .false.
    end subroutine jd_append_v

    subroutine jd_append_i4(arr, x)
        type(jd_value), intent(inout) :: arr
        integer(4), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_i4(x)
        call jd_append_v(arr, item)
    end subroutine jd_append_i4

    subroutine jd_append_r8(arr, x)
        type(jd_value), intent(inout) :: arr
        real(8), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_r8(x)
        call jd_append_v(arr, item)
    end subroutine jd_append_r8

    subroutine jd_append_str(arr, x)
        type(jd_value), intent(inout) :: arr
        character(len=*), intent(in) :: x
        type(jd_value) :: item
        item = jd_new_str(x)
        call jd_append_v(arr, item)
    end subroutine jd_append_str

    subroutine jd_append_l(arr, x)
        type(jd_value), intent(inout) :: arr
        logical, intent(in) :: x
        type(jd_value) :: item
        item = jd_new_l(x)
        call jd_append_v(arr, item)
    end subroutine jd_append_l

    !==========================================================================================
    ! writing
    !==========================================================================================

    !> write v to a file: JSON (.json/.jdt/.jnii/.jmsh), BJData (.bjd/.jdb/.bnii/.bmsh/.pmat), UBJSON
    !> (.ubj) or MessagePack (.msgpack), from the name; compression: "zlib", "gzip", "lz4", "zstd", ...
    !> for arrays of more than compress_min (300) elements; indent: JSON spaces per level (0 compact);
    !> rowmajor: write arrays in row-major order, for readers without column-major support.
    !> stat: 0 on success (without stat, a failure stops the program)
    subroutine jd_save(path, v, compression, indent, compress_min, rowmajor, stat)
        character(len=*), intent(in) :: path
        type(jd_value), intent(in) :: v
        character(len=*), intent(in), optional :: compression
        integer, intent(in), optional :: indent, compress_min
        logical, intent(in), optional :: rowmajor
        integer, intent(out), optional :: stat
        type(jdai_save_options) :: o
        character(kind=c_char, len=:), allocatable, target :: zip
        integer(c_int) :: rc
        call jdai_save_options_init(o)
        if (present(compression)) then
            if (len_trim(compression) > 0) then
                zip = c_str(trim(compression))
                o%compression = c_loc(zip)
            end if
        end if
        if (present(indent)) o%indent = int(indent, c_int)
        if (present(compress_min)) o%compress_min = int(compress_min, c_int64_t)
        if (present(rowmajor)) then
            if (rowmajor) o%keep_order = 0
        end if
        rc = jdai_save_with(c_str(path), v%p, o)
        if (present(stat)) then
            stat = int(rc)
        else if (rc /= 0) then
            write (*, '(4A)') 'jdai: can not write "', trim(path), '": ', jd_error()
            error stop 1
        end if
    end subroutine jd_save

    !> v as JSON text; indent < 0: compact, else spaces per level
    function jd_dumps(v, indent) result(text)
        type(jd_value), intent(in) :: v
        integer, intent(in), optional :: indent
        character(len=:), allocatable :: text
        type(c_ptr) :: p
        integer(c_int) :: ind
        ind = -1
        if (present(indent)) ind = int(indent, c_int)
        p = jdai_dumps(v%p, ind)
        text = f_str(p)
        if (c_associated(p)) call jdai_free_buffer(p)
    end function jd_dumps

end module jdai

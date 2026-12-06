!> tests of the jdai Fortran binding: exits with status 1 when a check fails
program test_jdai_fortran
    use jdai
    implicit none

    integer :: nfail = 0, ncheck = 0

    call test_scalars()
    call test_lists()
    call test_jdata_arrays()
    call test_roundtrip('jdai_fortran_test.json', '')
    call test_roundtrip('jdai_fortran_test.jdb', 'zlib')
    call test_roundtrip('jdai_fortran_test_z.json', 'zlib')
    call test_errors()
    call test_iterate()

    write (*, '(A,I0,A,I0,A)') 'jdai Fortran binding: ', ncheck - nfail, ' of ', ncheck, ' checks passed'
    if (nfail > 0) error stop 1

contains

    subroutine check(cond, what)
        logical, intent(in) :: cond
        character(len=*), intent(in) :: what
        ncheck = ncheck + 1
        if (.not. cond) then
            nfail = nfail + 1
            write (*, '(2A)') 'FAILED: ', what
        end if
    end subroutine check

    subroutine test_scalars()
        type(jd_value) :: doc
        integer :: i, st
        integer(8) :: i8
        real(8) :: d
        logical :: b
        character(len=:), allocatable :: s
        complex(8) :: z

        doc = jd_parse('{"Session":{"ID":"demo","Photons":1e6,"Seed":-27182820,"DoIt":true,"Flag":"y"},' // &
                       '"Forward":{"Omega":4.398e8,"N0":[1.5,2]},"Big":9007199254740993,"Nan":"_NaN_",' // &
                       '"Z":[1,-2],"Null":null}')
        call check(jd_ok(doc), 'parse a document')
        call jd_get(doc, '$.Session.ID', s)
        call check(s == 'demo', 'string by JSON-Mmap path')
        call jd_get(doc, '/Session/Photons', d)
        call check(d == 1d6, 'double by JSON Pointer')
        call jd_get(doc, '$.Session.Seed', i)
        call check(i == -27182820, 'int32')
        call jd_get(doc, 'Big', i8)
        call check(i8 == 9007199254740993_8, 'int64 beyond double precision')
        call jd_get(doc, '$.Session.DoIt', b)
        call check(b, 'boolean')
        call jd_get(doc, '$.Session.Flag', b)
        call check(b, 'boolean from "y"')
        call jd_get(doc, '$.Forward.N0', d)
        call check(d == 1.5d0, 'first element of a list as a scalar')
        call jd_get(doc, 'Z', z)
        call check(z == (1d0, -2d0), 'complex from [re,im]')
        call jd_get(doc, 'Nan', d)
        call check(d /= d, '"_NaN_"')
        call jd_get(doc, '$.Session.Missing', d, default=3.5d0)
        call check(d == 3.5d0, 'default for a missing value')
        call jd_get(doc, '$.Session.Missing', i, stat=st)
        call check(st /= 0, 'stat for a missing value')
        call check(.not. jd_has(doc, 'Null'), 'null is no value')
        call check(jd_has(doc, '$.Forward.Omega'), 'jd_has')
        call check(.not. jd_has(doc, '$.Forward.T0'), 'jd_has a missing member')
        call jd_get(doc, '$.Session.Photons', s)
        call check(len(s) > 0, 'number as a string')
        call jd_free(doc)
        call check(.not. jd_ok(doc), 'jd_free')
    end subroutine test_scalars

    subroutine test_lists()
        type(jd_value) :: doc
        real(8), allocatable :: a1(:), a2(:, :)
        integer, allocatable :: i2(:, :), i1(:)
        integer :: st

        doc = jd_parse('{"node":[[1,2,3],[4,5,6.5]],"elem":[[1,2,3,4,1],[2,3,4,5,2]],"pos":[30,20,0],' // &
                       '"one":7,"empty":[],"ragged":[1,[2,3],4]}')
        call jd_get_array(doc, 'node', a2)
        call check(all(shape(a2) == [2, 3]), 'nested list shape')
        call check(all(a2(1, :) == [1d0, 2d0, 3d0]) .and. all(a2(2, :) == [4d0, 5d0, 6.5d0]), 'nested list values')
        call jd_get_array(doc, 'elem', i2)
        call check(all(shape(i2) == [2, 5]) .and. i2(2, 4) == 5, 'integer matrix')
        call jd_get_array(doc, 'pos', a2)
        call check(all(shape(a2) == [1, 3]) .and. a2(1, 2) == 20d0, '1-D list as one row')
        call jd_get_array(doc, 'pos', a1)
        call check(size(a1) == 3 .and. a1(1) == 30d0, '1-D list')
        call jd_get_array(doc, 'one', i1)
        call check(size(i1) == 1 .and. i1(1) == 7, 'scalar as a 1-element array')
        call jd_get_array(doc, 'empty', a1)
        call check(size(a1) == 0, 'empty list')
        call jd_get_array(doc, 'empty', a2)
        call check(size(a2) == 0, 'empty list as 2-D')
        call jd_get_array(doc, 'missing', a1, stat=st)
        call check(st /= 0 .and. size(a1) == 0, 'missing array')
        call jd_get_array(doc, 'node', a1)
        call check(all(a1 == [1d0, 4d0, 2d0, 5d0, 3d0, 6.5d0]), '2-D as 1-D (column-major)')
        call check(all(jd_shape(doc, 'node') == [2, 3]), 'jd_shape')
        call check(jd_ndim(doc, 'node') == 2 .and. jd_ndim(doc, 'one') == 0, 'jd_ndim')
        call jd_free(doc)
    end subroutine test_lists

    subroutine test_jdata_arrays()
        type(jd_value) :: doc
        real(8), allocatable :: a2(:, :)
        integer, allocatable :: i2(:, :)
        complex(8), allocatable :: z1(:), z2(:, :)

        ! a 2x3 int32 and a base64 + zlib 2x2 double ("_ArrayZipData_" of [[1,2],[3,4]] as row-major doubles)
        doc = jd_parse('{"a":{"_ArrayType_":"int32","_ArraySize_":[2,3],"_ArrayData_":[1,2,3,4,5,6]},' // &
                       '"z":{"_ArrayType_":"double","_ArraySize_":[2],"_ArrayIsComplex_":true,' // &
                       '"_ArrayData_":[[1,2],[3,4]]},' // &
                       '"zc":{"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayIsComplex_":true,' // &
                       '"_ArrayData_":[[1,2,3,4],[5,6,7,8]]},' // &
                       '"u8":{"_ArrayType_":"uint8","_ArraySize_":[1,3],"_ArrayData_":[0,128,255]}}')
        call check(jd_ok(doc), 'parse annotated arrays: '//jd_error())
        call jd_get_array(doc, 'a', i2)
        call check(all(shape(i2) == [2, 3]), 'annotated array shape')
        call check(all(i2(1, :) == [1, 2, 3]) .and. all(i2(2, :) == [4, 5, 6]), 'annotated array values (row-major data)')
        call jd_get_array(doc, 'z', z1)
        call check(size(z1) == 2, 'complex vector size')
        call check(z1(1) == (1d0, 3d0) .and. z1(2) == (2d0, 4d0), 'complex vector values')
        call check(jd_is_complex(doc, 'z'), 'jd_is_complex')
        call jd_get_array(doc, 'zc', z2)
        call check(all(shape(z2) == [2, 2]), 'complex matrix shape')
        call check(z2(1, 2) == (2d0, 6d0) .and. z2(2, 1) == (3d0, 7d0), 'complex matrix values')
        call jd_get_array(doc, 'u8', a2)
        call check(all(a2(1, :) == [0d0, 128d0, 255d0]), 'uint8')
        call jd_free(doc)

        ! row-major documents (read without JDAI_LOAD_COLMAJOR) are reordered on reading
        doc = jd_parse('{"a":{"_ArrayType_":"int32","_ArraySize_":[2,3],"_ArrayData_":[1,2,3,4,5,6]}}', &
                       flags=JDAI_NUMERIC_ARRAYS + JDAI_LOAD_ROWMAJOR)
        call jd_get_array(doc, 'a', a2)
        call check(all(a2(1, :) == [1d0, 2d0, 3d0]) .and. all(a2(2, :) == [4d0, 5d0, 6d0]), 'row-major document')
        call jd_free(doc)
    end subroutine test_jdata_arrays

    subroutine test_roundtrip(fname, zip)
        character(len=*), intent(in) :: fname, zip
        type(jd_value) :: doc, sub, list, back
        real(8), allocatable :: big(:, :), big2(:, :), r1(:)
        integer, allocatable :: elem(:, :), elem2(:, :)
        complex(8), allocatable :: z(:, :), z2(:, :)
        real(8) :: d
        character(len=:), allocatable :: s
        integer :: i, j, st
        logical :: b

        allocate (big(1000, 3), elem(500, 5), z(3, 4))
        do i = 1, 1000
            big(i, :) = [i * 0.5d0, -i * 1d0, i * 1d-3]
        end do
        do i = 1, 500
            elem(i, :) = [i, i + 1, i + 2, i + 3, mod(i, 3)]
        end do
        do j = 1, 4
            do i = 1, 3
                z(i, j) = cmplx(i, -j, kind=8)
            end do
        end do

        doc = jd_object()
        sub = jd_object()
        call jd_set(sub, 'ID', 'round trip')
        call jd_set(sub, 'Photons', 1000000)
        call jd_set(sub, 'DoIt', .true.)
        call jd_set(doc, 'Session', sub)
        call jd_set(doc, 'MeshNode', big)
        call jd_set(doc, 'MeshElem', elem)
        call jd_set(doc, 'DetPhi', z)
        call jd_set(doc, 'Omega', 4.398d8)
        call jd_set(doc, 'Vec', [1d0, 2d0, 3d0])
        call jd_set(doc, 'Empty', [real(8) ::])
        list = jd_array()
        call jd_append(list, 1)
        call jd_append(list, 'two')
        call jd_append(list, 3.5d0)
        call jd_set(doc, 'List', list)
        call check(.not. jd_ok(sub) .and. .not. jd_ok(list), 'set/append take ownership')
        sub = jd_find(doc, 'Session')
        call jd_set(sub, 'Added', 'later')
        call check(jd_has(doc, '$.Session.Added'), 'a set value can still be changed')

        call jd_save(fname, doc, compression=zip, indent=2, stat=st)
        call check(st == 0, 'save '//fname//': '//jd_error())
        back = jd_load(fname)
        call check(jd_ok(back), 'load '//fname//': '//jd_error())

        call jd_get(back, '$.Session.ID', s)
        call check(s == 'round trip', fname//': string')
        call jd_get(back, '$.Session.Added', s)
        call check(s == 'later', fname//': changed after set')
        call jd_get(back, '$.Session.Photons', i)
        call check(i == 1000000, fname//': integer')
        call jd_get(back, '$.Session.DoIt', b)
        call check(b, fname//': boolean')
        call jd_get(back, 'Omega', d)
        call check(d == 4.398d8, fname//': double')
        call jd_get_array(back, 'MeshNode', big2)
        call check(all(shape(big2) == [1000, 3]), fname//': matrix shape')
        call check(all(big2 == big), fname//': matrix values')
        call jd_get_array(back, 'MeshElem', elem2)
        call check(all(shape(elem2) == [500, 5]) .and. all(elem2 == elem), fname//': integer matrix')
        call jd_get_array(back, 'DetPhi', z2)
        call check(all(shape(z2) == [3, 4]) .and. all(z2 == z), fname//': complex matrix')
        call jd_get_array(back, 'Vec', r1)
        call check(all(r1 == [1d0, 2d0, 3d0]), fname//': vector')
        call check(jd_len(back, 'List') == 3, fname//': list length')
        call jd_get(back, '$.List[1]', s)
        call check(s == 'two', fname//': list item')
        call jd_free(back)
        call jd_free(doc)
    end subroutine test_roundtrip

    subroutine test_errors()
        type(jd_value) :: doc
        doc = jd_parse('{"a":[1,2')
        call check(.not. jd_ok(doc), 'invalid JSON fails')
        call check(len(jd_error()) > 0, 'error message: '//jd_error())
        doc = jd_load('/nonexistent/file.json')
        call check(.not. jd_ok(doc), 'missing file fails')
        call check(.not. jd_has(doc, 'a'), 'lookups in no document')
    end subroutine test_errors

    subroutine test_iterate()
        type(jd_value) :: doc, m
        character(len=:), allocatable :: keys, text
        integer :: i
        doc = jd_parse('{"690":[[1,2]],"830":[[3,4]],"list":["a","b"]}')
        keys = ''
        do i = 1, jd_len(doc)
            keys = keys//jd_key(doc, i)//','
        end do
        call check(keys == '690,830,list,', 'member keys in order')
        m = jd_member(doc, 3)
        call check(jd_kind(m) == JDAI_ARRAY .and. jd_len(m) == 2, 'member value')
        call check(jd_kind(jd_item(m, 2)) == JDAI_STRING, 'array item')
        call check(.not. jd_ok(jd_item(m, 3)), 'array item out of range')
        text = jd_dumps(doc)
        call check(index(text, '"830"') > 0, 'jd_dumps')
        call check(len(jd_version()) > 0, 'jd_version '//jd_version())
        call jd_free(doc)
    end subroutine test_iterate

end program test_jdai_fortran

# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# jdaiconv's command line: every option, its error messages, the --print summary, standard input
# and output, and conversions that are read back (newlines may be \r\n: Windows' text-mode stdout).
# Run by CTest:
#   cmake -DJDAICONV=<path> -DREF=<tests/reference> -DOUT=<scratch dir> -P jdaiconv_cli.cmake

cmake_minimum_required(VERSION 3.10)
set(failed 0)
file(MAKE_DIRECTORY ${OUT})

# jd(<exit code> <regex for stdout+stderr, or "">  args...): run jdaiconv, check its status and output
function(jd code regex)
    execute_process(COMMAND ${JDAICONV} ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e
                    INPUT_FILE ${stdin})
    set(all "${o}${e}")
    if(NOT rc STREQUAL "${code}")
        message("FAIL (exit ${rc}, expected ${code}): jdaiconv ${ARGN}\n${all}")
        set(failed 1 PARENT_SCOPE)
    elseif(NOT regex STREQUAL "" AND NOT all MATCHES "${regex}")
        message("FAIL (no match for '${regex}'): jdaiconv ${ARGN}\n${all}")
        set(failed 1 PARENT_SCOPE)
    endif()
    set(last "${all}" PARENT_SCOPE)
endfunction()

set(stdin ${REF}/led-bjdata/bjdata/nd.json)   # what jdaiconv reads when it is given '-'

# ---- help, version, usage and option errors (exit 2) ----
jd(0 "usage: jdaiconv" --help)
jd(0 "usage: jdaiconv" -h)
jd(0 "^jdaiconv [0-9]" --version)
jd(0 "^jdaiconv [0-9]" -V)
jd(2 "usage: jdaiconv")
jd(2 "usage: jdaiconv" ${REF}/led-bjdata/bjdata/nd.bjd)                    # no output, no -v or -p
jd(2 "unknown option '--bogus'" --bogus x.json)
jd(2 "too many file names" a.json b.json c.json)
foreach(opt -f --from -t --to -z --compress -l --level -m --min --chunks --align -i --indent --soa)
    jd(2 "${opt} needs a value" x.json ${opt})
endforeach()
jd(2 "unknown format 'nope'" -t nope a.json b.json)
jd(2 "unknown format 'nope'" -f nope a.json b.json)
jd(2 "unknown compression method 'nosuch'" -z nosuch a.json b.json)
jd(2 "unknown compression method 'base64'" -z base64 a.json b.json)
foreach(bad 0 4,,4 4xq ,4 4,)
    jd(2 "--chunks takes 'auto'" --chunks ${bad} a.json b.json)
endforeach()
jd(2 "--align takes 0 to 65536" --align 70000 a.json b.json)
jd(2 "--align takes 0 to 65536" --align -1 a.json b.json)

# ---- files that cannot be read (exit 1) ----
jd(1 "^jdaiconv: " -v ${OUT}/no_such_file.json)
jd(1 "^jdaiconv: " -v ${CMAKE_CURRENT_LIST_FILE})

# ---- --print: every kind of value ----
file(WRITE ${OUT}/kinds.json [=[
{"nul":null,"yes":true,"no":false,"neg":-5,"big":18446744073709551615,"pi":1.5,
 "long":"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ",
 "list":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],
 "deep":{"a":{"b":{"c":{"d":{"e":1}}}}},
 "fort":{"_ArrayType_":"double","_ArraySize_":[2,3],"_ArrayOrder_":"c","_ArrayData_":[1,2,3,4,5,6]},
 "cplx":{"_ArrayType_":"single","_ArraySize_":[2],"_ArrayIsComplex_":true,"_ArrayData_":[[1,2],[3,4]]}}
]=])
jd(0 "object {11}" -p ${OUT}/kinds.json)
foreach(re "nul: null" "yes: true" "no: false" "neg: double -5" "big: uint64 18446744073709551615"
           "pi: double 1.5" "long: string \"abcdefghijklmnopqrstuvwxyz0123456789A[.][.][.]\""
           "list: array \\[25\\]" "[.][.][.] 5 more" "c: object {1}" "fort: double array 2x3 \\(column-major\\)"
           "cplx: complex single array 2")
    if(NOT last MATCHES "${re}")
        message("FAIL: --print has no '${re}'\n${last}")
        set(failed 1)
    endif()
endforeach()
if(last MATCHES "d: object")
    message("FAIL: --print went below 4 levels\n${last}")
    set(failed 1)
endif()
jd(0 "int8 -5" -p ${REF}/led-bjdata/bjdata/int.bjd)

# a 30-member object (the "more" line of objects), an extension type, a high-precision number
set(members "")
foreach(k RANGE 1 30)
    string(APPEND members "\"m${k}\":${k},")
endforeach()
string(REGEX REPLACE ",$" "" members "${members}")
file(WRITE ${OUT}/wide.json "{${members}}")
jd(0 "[.][.][.] 10 more" -p ${OUT}/wide.json)
string(ASCII 212 5 65 ext)                    # msgpack fixext 1: type 5, one byte
file(WRITE ${OUT}/ext.msgpack "${ext}")
jd(0 "extension type 5, 1 bytes" -p ${OUT}/ext.msgpack)
string(ASCII 85 30 hp)                        # BJData H, length 30 (uint8)
file(WRITE ${OUT}/bignum.bjd "H${hp}123456789012345678901234567890")
jd(0 "bignum 123456789012345678901234567890" -p ${OUT}/bignum.bjd)

# ---- standard input and output ----
jd(0 "_ArraySize_" - -)                       # JSON to the terminal by default
jd(0 "ok" -v -)
jd(0 "" -t bjdata - ${OUT}/stdin.bjd)
jd(0 "ok" -v ${OUT}/stdin.bjd)
file(WRITE ${OUT}/row3.json "[1,2,3]")
jd(0 "^\\[1,2,3\\]\r?\n$" -t json ${OUT}/row3.json -)
jd(0 "^{\"_ArrayType_\":\"double\",\"_ArraySize_\":\\[3\\]" -n ${OUT}/row3.json -)

# ---- every format there and back ----
foreach(fmt json bjdata ubjson msgpack yaml)
    jd(0 "" -t ${fmt} ${OUT}/kinds.json ${OUT}/kinds.${fmt}.out)
    jd(0 "fort: double array 2x3" -f ${fmt} -p ${OUT}/kinds.${fmt}.out)
endforeach()

# ---- JSON: numeric arrays, indentation ----
file(WRITE ${OUT}/mat.json "[[1,2,3],[4,5,6]]")
jd(0 "^double array 2x3" -n -p ${OUT}/mat.json)
jd(0 "^array \\[2\\]" -p ${OUT}/mat.json)
jd(0 "" -i 2 ${OUT}/kinds.json ${OUT}/indent2.json)
file(READ ${OUT}/indent2.json t)
if(NOT t MATCHES "\r?\n  \"nul\": null")
    message("FAIL: -i 2 gave\n${t}")
    set(failed 1)
endif()
jd(0 "" --indent -1 ${OUT}/kinds.json ${OUT}/tab.json)
file(READ ${OUT}/tab.json t)
if(NOT t MATCHES "\r?\n\t\"nul\": null")
    message("FAIL: -i -1 gave\n${t}")
    set(failed 1)
endif()

# ---- compression, chunks, chunk index and constants, the mmap table ----
set(rows "")
foreach(r RANGE 1 40)
    set(row "")
    foreach(c RANGE 1 30)
        math(EXPR x "(${r} * 7 + ${c} * 3) % 11")
        if(r GREATER 30)
            set(x 0)                          # a block of zeros: constant chunks
        endif()
        string(APPEND row "${x},")
    endforeach()
    string(REGEX REPLACE ",$" "" row "${row}")
    string(APPEND rows "[${row}],")
endforeach()
string(REGEX REPLACE ",$" "" rows "${rows}")
file(WRITE ${OUT}/grid.json "{\"grid\":[${rows}],\"name\":\"g\"}")

jd(0 "" -n -z zlib -s -l 6 -m 0 --chunks 8,8 --chunk-index --chunk-constants --mmap
   ${OUT}/grid.json ${OUT}/grid.bjd)
jd(0 "grid: double array 40x30" -p ${OUT}/grid.bjd)
jd(0 "_ArrayChunkIndex_" --raw -p ${OUT}/grid.bjd)            # raw: the annotation as stored
file(READ ${OUT}/grid.bjd head LIMIT 2 HEX)
if(NOT head STREQUAL "5b5b")                  # "[[": the table's first record
    message("FAIL: --mmap gave no table first")
    set(failed 1)
endif()
jd(0 "" -n -z zlib -m 0 --chunks 6x5 ${OUT}/grid.json ${OUT}/grid_x.bjd)
jd(0 "grid: double array 40x30" -p ${OUT}/grid_x.bjd)
jd(0 "" -n -z zlib -m 0 --chunks 100 ${OUT}/grid.json ${OUT}/grid_1d.bjd)
jd(0 "grid: double array 40x30" -p ${OUT}/grid_1d.bjd)
jd(0 "" -n -z zlib --chunks auto ${OUT}/grid.json ${OUT}/grid_auto.bjd)
jd(0 "grid: double array 40x30" -p ${OUT}/grid_auto.bjd)
jd(0 "" -n -z lz4 -m 0 ${OUT}/grid.json ${OUT}/grid.pmat)     # .pmat: a table by default
jd(0 "grid: double array 40x30" -p ${OUT}/grid.pmat)
jd(0 "" -n --no-mmap ${OUT}/grid.json ${OUT}/grid_nommap.pmat)
file(READ ${OUT}/grid_nommap.pmat head LIMIT 1 HEX)
if(NOT head STREQUAL "7b")                    # "{": the document itself
    message("FAIL: --no-mmap still wrote a table")
    set(failed 1)
endif()
jd(0 "" -c --align 16 -n ${OUT}/grid.json ${OUT}/grid_c.bjd)
jd(0 "grid: uint8 array 40x30" -p ${OUT}/grid_c.bjd)          # -c: the smallest integer type
# label codecs (left out of some builds): whole and in tiles, read back as the plain file is
foreach(lac labelac slabelac)
    execute_process(COMMAND ${JDAICONV} -n -z ${lac} -m 0 --chunks 16,16 ${OUT}/grid.json ${OUT}/grid_${lac}.bjd
                    RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
    if(rc EQUAL 2 AND e MATCHES "the ${lac} codec is not in this build")
        continue()
    endif()
    jd(0 "grid: double array 40x30" -p ${OUT}/grid_${lac}.bjd)
    jd(0 "_ArrayZipType_: string \"${lac}\"" --raw -p ${OUT}/grid_${lac}.bjd)
    jd(0 "" -n ${OUT}/grid_${lac}.bjd ${OUT}/grid_${lac}.json)
    jd(0 "" -n ${OUT}/grid.json ${OUT}/grid_plain.json)
    file(READ ${OUT}/grid_${lac}.json a)
    file(READ ${OUT}/grid_plain.json b)
    if(NOT a STREQUAL b)
        message("FAIL: -z ${lac} did not read back")
        set(failed 1)
    endif()
endforeach()

# ---- records, memory order, raw ----
foreach(mode col row off)
    jd(0 "" --soa ${mode} ${REF}/led-bjdata/bjdata/soa_nested.json ${OUT}/soa_${mode}.bjd)
    jd(0 "n: double 7" -p ${OUT}/soa_${mode}.bjd)
endforeach()
jd(0 "" --row-major ${OUT}/kinds.json ${OUT}/rowmajor.bjd)
jd(0 "fort: double array 2x3\r?\n" -p ${OUT}/rowmajor.bjd)        # no "(column-major)" left
jd(0 "" --raw ${OUT}/kinds.json ${OUT}/raw.json)
jd(0 "fort: object {4}" --raw -p ${OUT}/raw.json)

if(failed)
    message(FATAL_ERROR "jdaiconv_cli: some checks failed")
endif()
message("jdaiconv_cli: all checks passed")

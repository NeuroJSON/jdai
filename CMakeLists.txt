cmake_minimum_required(VERSION 3.10)
project(jdi VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 99)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)   # the shared library's C++ and C entry points on Windows

if(MSVC)
    add_compile_options(/utf-8 /bigobj)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS -DNOMINMAX)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(JDI_BUILD_TESTS "Build the jdi tests" ON)
option(JDI_BUILD_TOOLS "Build the jdiconv command line tool" ON)
option(JDI_BUILD_SHARED "Build libjdi as a shared library too" ON)
option(JDI_BUILD_PYTHON "Build the Python module (needs pybind11)" OFF)
option(JDI_BUILD_BENCH "Build the benchmark (bench/)" OFF)
option(JDI_BUILD_EXAMPLES "Build the C++ examples (examples/cpp; run by ctest with the tests)" ON)

find_package(Threads REQUIRED)

# bundled third-party C code (licensing.json): LZ4 (BSD-2-Clause), LZMA SDK (public domain),
# Ryu (Apache-2.0 or BSL-1.0); fast_float (header-only) is included by src/json.cpp
file(GLOB JDI_LZ4_SRC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/lz4/*.c)
file(GLOB JDI_LZMA_SRC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/lzma-sdk/*.c)
# SwapBytes.c (the SDK's byte-swap utility) is not used by the codecs, and its SIMD code needs GCC 4.9+
list(FILTER JDI_LZMA_SRC EXCLUDE REGEX "SwapBytes\\.c$")
set(JDI_RYU_SRC third_party/ryu/ryu/d2s.c third_party/ryu/ryu/f2s.c)
add_library(jdi_thirdparty OBJECT ${JDI_LZ4_SRC} ${JDI_LZMA_SRC} ${JDI_RYU_SRC})
target_include_directories(jdi_thirdparty PRIVATE third_party/lz4 third_party/lzma-sdk third_party/ryu)
if(NOT MSVC)
    target_compile_options(jdi_thirdparty PRIVATE -w)
endif()

set(JDI_SRC
    src/deflate.cpp
    src/zstd.cpp
    src/lzcodecs.cpp
    src/zmat.cpp
    src/threads.cpp
    src/value.cpp
    src/ndops.cpp
    src/bjdata_read.cpp
    src/bjdata_write.cpp
    src/fileio.cpp
    src/msgpack.cpp
    src/json.cpp
    src/chunks.cpp
    src/jdata.cpp
    src/mmap.cpp
    src/builder.cpp
    src/api.cpp
    src/capi.cpp
    src/jdata_class.cpp
    src/capi_struct.c
)

add_library(jdi_objs OBJECT ${JDI_SRC})
target_include_directories(jdi_objs PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(jdi_objs SYSTEM PRIVATE third_party/lz4 third_party/lzma-sdk third_party/ryu third_party/fast_float/include)
if(NOT MSVC)
    target_compile_options(jdi_objs PRIVATE -Wall -Wextra -pedantic)
endif()

add_library(jdi_static STATIC $<TARGET_OBJECTS:jdi_objs> $<TARGET_OBJECTS:jdi_thirdparty>)
if(MSVC)
    # MSVC names a static library and a DLL's import library both jdi.lib, in the same folder: the
    # shared build's import library would replace the static one, and what links jdi_static
    # would then need jdi.dll at run time
    set_target_properties(jdi_static PROPERTIES OUTPUT_NAME jdi_static)
else()
    set_target_properties(jdi_static PROPERTIES OUTPUT_NAME jdi)
endif()
target_include_directories(jdi_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(jdi_static PUBLIC Threads::Threads)
add_library(jdi::jdi ALIAS jdi_static)

if(JDI_BUILD_SHARED)
    add_library(jdi_shared SHARED $<TARGET_OBJECTS:jdi_objs> $<TARGET_OBJECTS:jdi_thirdparty>)
    set_target_properties(jdi_shared PROPERTIES OUTPUT_NAME jdi VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
    target_include_directories(jdi_shared PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
    target_link_libraries(jdi_shared PUBLIC Threads::Threads)
    if(WIN32)
        # data (the C interface's JData struct) is exported only when marked: functions are
        # exported by CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS, data needs dllexport here, dllimport in users
        target_compile_definitions(jdi_objs PRIVATE JDI_SHARED_BUILD)
        target_compile_definitions(jdi_shared INTERFACE JDI_SHARED)
    endif()
endif()

if(JDI_BUILD_TOOLS)
    add_executable(jdiconv tools/jdiconv.cpp)
    target_link_libraries(jdiconv PRIVATE jdi_static)
    install(TARGETS jdiconv RUNTIME DESTINATION bin)
endif()

if(JDI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(JDI_BUILD_EXAMPLES)
    foreach(e hello_jdata arrays user_types)
        add_executable(example_${e} examples/cpp/${e}.cpp)
        target_link_libraries(example_${e} PRIVATE jdi_static)
        if(JDI_BUILD_TESTS)
            add_test(NAME example_${e} COMMAND example_${e} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        endif()
    endforeach()
    # the C example, as C99 (JData) and C11 (JDI_VAL too)
    foreach(std 99 11)
        add_executable(example_c_hello_jdata_c${std} examples/c/hello_jdata.c)
        target_link_libraries(example_c_hello_jdata_c${std} PRIVATE jdi_static)
        set_target_properties(example_c_hello_jdata_c${std} PROPERTIES LINKER_LANGUAGE CXX C_STANDARD ${std} C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        if(JDI_BUILD_TESTS)
            add_test(NAME example_c_hello_jdata_c${std} COMMAND example_c_hello_jdata_c${std} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        endif()
    endforeach()
endif()

if(JDI_BUILD_PYTHON)
    add_subdirectory(bindings/python)
endif()

if(JDI_BUILD_BENCH)
    add_executable(bench_jdi bench/bench_jdi.cpp)
    target_link_libraries(bench_jdi PRIVATE jdi_static)
    # neurojson::jdata against nlohmann/json, when its header is found (-DJDI_NLOHMANN_INCLUDE=dir)
    add_executable(bench_cxx_api bench/bench_cxx_api.cpp)
    target_link_libraries(bench_cxx_api PRIVATE jdi_static)
    find_path(JDI_NLOHMANN_INCLUDE nlohmann/json.hpp)
    if(JDI_NLOHMANN_INCLUDE)
        target_include_directories(bench_cxx_api SYSTEM PRIVATE ${JDI_NLOHMANN_INCLUDE})
        target_compile_definitions(bench_cxx_api PRIVATE JDI_WITH_NLOHMANN)
    endif()
endif()

if(SKBUILD)
    return()                                # a Python wheel holds only the module
endif()

install(DIRECTORY include/jdi DESTINATION include)
install(TARGETS jdi_static ARCHIVE DESTINATION lib)
if(JDI_BUILD_SHARED)
    install(TARGETS jdi_shared LIBRARY DESTINATION lib RUNTIME DESTINATION bin ARCHIVE DESTINATION lib)
endif()

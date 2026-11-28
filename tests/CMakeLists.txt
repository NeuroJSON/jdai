set(JDI_TESTS test_codec test_value test_bjdata test_json test_jdata test_api test_mmap test_jdata_class)

foreach(t ${JDI_TESTS})
    add_executable(${t} ${t}.cpp)
    target_link_libraries(${t} PRIVATE jdi_static)
    target_compile_definitions(${t} PRIVATE JDI_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}" JDI_TEST_OUT="${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# the C interface, as C99
add_executable(test_capi test_capi.c)
target_link_libraries(test_capi PRIVATE jdi_static)
set_target_properties(test_capi PROPERTIES LINKER_LANGUAGE CXX C_STANDARD 99 C_STANDARD_REQUIRED ON)
if(NOT MSVC)
    target_compile_options(test_capi PRIVATE -Wall -Wextra -pedantic)
    target_link_libraries(test_capi PRIVATE m)
endif()
add_test(NAME test_capi COMMAND test_capi WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# the command line tool
if(JDI_BUILD_TOOLS)
    set(REF ${CMAKE_CURRENT_SOURCE_DIR}/reference)
    add_test(NAME jdiconv_validate COMMAND jdiconv -v ${REF}/led-bjdata/bjdata/soa_nested.bjd)
    add_test(NAME jdiconv_to_json COMMAND jdiconv -z zlib ${REF}/led-bjdata/bjdata/nd.bjd ${CMAKE_CURRENT_BINARY_DIR}/nd.json)
    add_test(NAME jdiconv_back COMMAND jdiconv -c ${CMAKE_CURRENT_BINARY_DIR}/nd.json ${CMAKE_CURRENT_BINARY_DIR}/nd.bjd)
    set_tests_properties(jdiconv_back PROPERTIES DEPENDS jdiconv_to_json)
    add_test(NAME jdiconv_bad COMMAND jdiconv -v ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt)
    set_tests_properties(jdiconv_bad PROPERTIES WILL_FAIL TRUE)
endif()

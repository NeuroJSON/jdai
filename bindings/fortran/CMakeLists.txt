# jdai for Fortran: the module (jdai.mod) and its objects in libjdai_fortran, over jdai_static
enable_language(Fortran)

add_library(jdai_fortran STATIC jdai.f90)
set_target_properties(jdai_fortran PROPERTIES Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod)
target_include_directories(jdai_fortran PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/mod> $<INSTALL_INTERFACE:include>)
target_link_libraries(jdai_fortran PUBLIC jdai_static)
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(jdai_fortran PRIVATE -Wall -std=f2008)
endif()

if(JDAI_BUILD_TESTS)
    add_executable(test_jdai_fortran test_jdai_fortran.f90)
    target_link_libraries(test_jdai_fortran PRIVATE jdai_fortran)
    set_target_properties(test_jdai_fortran PROPERTIES LINKER_LANGUAGE Fortran)
    add_test(NAME fortran_binding COMMAND test_jdai_fortran WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(JDAI_BUILD_EXAMPLES)
    add_executable(example_fortran_hello_jdata ${PROJECT_SOURCE_DIR}/examples/fortran/hello_jdata.f90)
    target_link_libraries(example_fortran_hello_jdata PRIVATE jdai_fortran)
    if(JDAI_BUILD_TESTS)
        add_test(NAME example_fortran_hello_jdata COMMAND example_fortran_hello_jdata WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    endif()
endif()

install(TARGETS jdai_fortran ARCHIVE DESTINATION lib)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/mod/jdai.mod DESTINATION include)

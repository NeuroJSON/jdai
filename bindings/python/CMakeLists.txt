# The jdi Python module (pybind11); built with -DJDI_BUILD_PYTHON=ON, or as a wheel through
# scikit-build-core (pyproject.toml at the top of the repository).

if(NOT pybind11_FOUND)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT pybind11_DIR)
        execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                        OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    find_package(pybind11 CONFIG REQUIRED)
endif()

pybind11_add_module(jdi_python MODULE jdi_python.cpp)
set_target_properties(jdi_python PROPERTIES OUTPUT_NAME jdi)
target_link_libraries(jdi_python PRIVATE jdi_static)

if(SKBUILD)
    install(TARGETS jdi_python LIBRARY DESTINATION .)
endif()

# the pytest suite (tests/python), run against the module just built
if(JDI_BUILD_TESTS AND NOT SKBUILD)
    add_test(NAME python_jdi COMMAND ${Python_EXECUTABLE} -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/tests/python)
    set_tests_properties(python_jdi PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:jdi_python>")
    # the Python examples (examples/python), run the same way
    if(JDI_BUILD_EXAMPLES)
        foreach(e hello_jdi arrays tables)
            add_test(NAME example_py_${e} COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/examples/python/${e}.py)
            set_tests_properties(example_py_${e} PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:jdi_python>")
        endforeach()
    endif()
endif()

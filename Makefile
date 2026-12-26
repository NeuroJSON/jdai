# jdai is built with CMake (see README.md); this Makefile formats the sources and measures the tests:
#   make pretty    astyle (C/C++), black (Python) and mh_style (MATLAB/Octave), in place
#   make coverage  line coverage of the C++ and Python tests into coverage.xml (needs GCC and gcovr);
#                  the MEX file, tested in MATLAB and Octave, is not measured, nor is third_party/
# For make pretty, the CI's format job runs it and fails when it changes anything. Versions it is written for:
# astyle 3.1 (Ubuntu 22.04), black 23.12.1, miss_hit 0.9.44. Left alone: third_party/,
# tests/reference/ (other projects' code), single_include/ (generated: python3 tools/amalgamate.py)
# and bench/results/.

ASTYLE_FLAGS := --style=attach --indent=spaces=4 --indent-modifiers \
                --indent-switches --indent-preproc-block --indent-preproc-define \
                --indent-col1-comments --pad-oper --pad-header --align-pointer=type \
                --align-reference=type --add-brackets --convert-tabs --close-templates \
                --lineend=linux --preserve-date --suffix=none --formatted --break-blocks

PRETTY_CPP := $(wildcard src/*.cpp src/*.hpp src/*.c include/jdai/*.hpp include/jdai/*.h \
                bindings/python/*.cpp bindings/matlab/*.cpp bindings/wasm/*.cpp \
                examples/cpp/*.cpp examples/c/*.c tests/*.cpp tests/*.hpp tests/*.c \
                tests/single_header/*.cpp tests/single_header/*.c tests/single_header/*.h \
                bench/*.cpp tools/*.cpp)

PRETTY_PY := $(wildcard tools/*.py bench/*.py examples/python/*.py tests/python/*.py)

PRETTY_M := $(wildcard bindings/matlab/*.m)

pretty:
	astyle $(ASTYLE_FLAGS) $(PRETTY_CPP)
	python3 -m black -l 100 $(PRETTY_PY)
	mh_style --fix $(PRETTY_M)

# -fprofile-update=atomic: jdai's worker threads share the counters
COV_DIR ?= build-coverage
COV_JOBS ?= 4
GCOV ?= gcov
COV_FLAGS := --coverage -O1 -fprofile-update=atomic

coverage:
	cmake -S . -B $(COV_DIR) -DCMAKE_BUILD_TYPE=Debug -DJDAI_BUILD_PYTHON=ON -DJDAI_BUILD_SHARED=OFF \
	    -DCMAKE_C_FLAGS="$(COV_FLAGS)" -DCMAKE_CXX_FLAGS="$(COV_FLAGS)"
	cmake --build $(COV_DIR) -j $(COV_JOBS)
	find $(COV_DIR) -name '*.gcda' -delete
	ctest --test-dir $(COV_DIR) --output-on-failure -j $(COV_JOBS)
	python3 -m gcovr -j $(COV_JOBS) --root . --object-directory $(COV_DIR) --gcov-executable "$(GCOV)" \
	    --filter src/ --filter include/jdai/ --filter bindings/python/ --filter tools/ \
	    --exclude-directories '.*CompilerId.*' --merge-mode-functions=merge-use-line-min \
	    --gcov-ignore-parse-errors=negative_hits.warn --print-summary \
	    --cobertura coverage.xml $(COV_DIR) > $(COV_DIR)/coverage.txt
	tail -5 $(COV_DIR)/coverage.txt

.PHONY: pretty coverage

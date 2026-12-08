# jdai is built with CMake (see README.md); this Makefile only formats the sources:
#   make pretty    astyle (C/C++), black (Python) and mh_style (MATLAB/Octave), in place
# The CI's format job runs it and fails when it changes anything. Versions it is written for:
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

.PHONY: pretty

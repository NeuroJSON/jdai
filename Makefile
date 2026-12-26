# jdai is built with CMake (see README.md); this Makefile formats the sources and measures the tests:
#   make pretty    astyle (C/C++), black (Python) and mh_style (MATLAB/Octave), in place
#   make coverage  line coverage of the C++ and Python tests into coverage.xml (needs GCC and gcovr);
#                  the MEX file, tested in MATLAB and Octave, is not measured, nor is third_party/
#   make fuzz      each libFuzzer target of tests/fuzz for FUZZ_TIME seconds, under ASan and UBSan
#                  (needs Clang); an input that fails is written to $(FUZZ_DIR)/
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
                examples/cpp/*.cpp examples/c/*.c tests/*.cpp tests/*.hpp tests/*.c tests/fuzz/*.cpp \
                tests/single_header/*.cpp tests/single_header/*.c tests/single_header/*.h \
                bench/*.cpp tools/*.cpp)

PRETTY_PY := $(wildcard tools/*.py bench/*.py examples/python/*.py tests/python/*.py tests/fuzz/*.py)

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

FUZZ_DIR ?= build-fuzz
FUZZ_TIME ?= 60
FUZZ_JOBS ?= 4
FUZZ_CC ?= clang
FUZZ_CXX ?= clang++
# without address randomization: with it, older Clangs' ASan crashes at random on newer kernels
FUZZ_WRAP ?= $(shell command -v setarch > /dev/null 2>&1 && echo setarch -R)
FUZZ_FLAGS := -g -O1 -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined
# memory in use is limited, not address space: arrays are reserved at the size a payload declares
FUZZ_ENV := ASAN_OPTIONS=allocator_may_return_null=1
FUZZ_RUN := -max_total_time=$(FUZZ_TIME) -rss_limit_mb=2048 -malloc_limit_mb=1000000 -timeout=10 -max_len=65536 -print_final_stats=1

fuzz:
	cmake -S . -B $(FUZZ_DIR) -DCMAKE_BUILD_TYPE=None -DJDAI_BUILD_FUZZ=ON -DJDAI_BUILD_SHARED=OFF -DJDAI_BUILD_TESTS=OFF \
	    -DJDAI_BUILD_TOOLS=OFF -DJDAI_BUILD_EXAMPLES=OFF -DCMAKE_C_COMPILER=$(FUZZ_CC) -DCMAKE_CXX_COMPILER=$(FUZZ_CXX) \
	    -DCMAKE_C_FLAGS="$(FUZZ_FLAGS)" -DCMAKE_CXX_FLAGS="$(FUZZ_FLAGS)"
	cmake --build $(FUZZ_DIR) -j $(FUZZ_JOBS)
	python3 tests/fuzz/seeds.py $(FUZZ_DIR)/seeds
	@cd $(FUZZ_DIR) && pids=; for t in load codecs; do mkdir -p corpus/$$t; \
	    $(FUZZ_ENV) $(FUZZ_WRAP) ./fuzz_$$t $(FUZZ_RUN) -artifact_prefix=$$t- corpus/$$t seeds/$$t > fuzz_$$t.log 2>&1 & pids="$$pids $$!"; done; \
	    bad=0; for p in $$pids; do wait $$p || bad=1; done; \
	    for t in load codecs; do echo "== fuzz_$$t"; if [ $$bad = 0 ]; then tail -8 fuzz_$$t.log; else tail -60 fuzz_$$t.log; fi; done; exit $$bad

.PHONY: pretty coverage fuzz

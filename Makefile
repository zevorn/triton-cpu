# This is not the build system, just a helper to run common development commands.
# Make sure to first initialize the build system with:
#     make dev-install

PYTHON ?= python3
ROOT_DIR := $(realpath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := $(shell PYTHONPATH="$(ROOT_DIR)/python" $(PYTHON) -c 'from build_helpers import get_cmake_dir; print(get_cmake_dir())')
INSTALL_DIR ?= $(dir $(BUILD_DIR))install
TRITON_OPT := $(BUILD_DIR)/bin/triton-opt
PYTEST := $(PYTHON) -m pytest
LLVM_BUILD_PATH ?= "$(ROOT_DIR)/.llvm-project/build"
NUM_PROCS ?= 8

# Incremental builds

.PHONY: all
all:
	ninja -C $(BUILD_DIR)

.PHONY: triton-opt
triton-opt:
	ninja -C $(BUILD_DIR) triton-opt

# Testing

.PHONY: test-lit
test-lit:
	ninja -C $(BUILD_DIR) check-triton-lit-tests

.PHONY: test-cpp
test-cpp:
	ninja -C $(BUILD_DIR) check-triton-unit-tests

.PHONY: test-unit
test-unit: all
	cd python/test/unit && $(PYTEST) -n $(NUM_PROCS) --ignore-glob='plugins/*' --ignore=test_debug.py
	$(PYTEST) -n $(NUM_PROCS) python/test/unit/test_debug.py
	$(PYTEST) -n 6 python/triton_kernels/tests/
	# Run attention separately to avoid out of gpu memory
	$(PYTEST) python/tutorials/06-fused-attention.py
	TRITON_ALWAYS_COMPILE=1 TRITON_DISABLE_LINE_INFO=0 LLVM_PASS_PLUGIN_PATH=python/triton/instrumentation/libGPUInstrumentationTestLib.so \
		$(PYTEST) --capture=tee-sys -rfs -vvv python/test/unit/instrumentation/test_gpuhello.py
	TRITON_PLUGIN_PATHS=python/triton/plugins/libTritonPluginsTestLib.so \
		$(PYTEST) -vvv python/test/unit/plugins/test_plugin.py
	TRITON_PLUGIN_PATHS=python/triton/plugins/libMLIRDialectPlugin.so \
		$(PYTEST) -vvv python/test/unit/plugins/test_dialect_plugin.py
	TRITON_PLUGIN_PATHS=python/triton/plugins/libMLIRDialectPlugin.so \
		$(PYTEST) -s -vvv python/test/unit/plugins/custom_ops.py

.PHONY: test-gluon
test-gluon: all
	$(PYTEST) -n $(NUM_PROCS) python/test/gluon/ python/tutorials/gluon/
	$(PYTEST) -n 2 python/examples/gluon/

.PHONY: test-gsan
test-gsan: all
	TRITON_DISABLE_LINE_INFO=0 $(PYTEST) -n $(NUM_PROCS) python/test/gsan

.PHONY: test-regression
test-regression: all
	$(PYTEST) -n $(NUM_PROCS) python/test/regression

.PHONY: test-microbenchmark
test-microbenchmark: all
	$(PYTHON) python/test/microbenchmark/launch_overhead.py

.PHONY: test-interpret
test-interpret: all
	cd python/test/unit && TRITON_INTERPRET=1 $(PYTEST) -n 16 -m interpreter cuda language/test_core.py language/test_standard.py \
		language/test_random.py language/test_block_pointer.py language/test_subprocess.py language/test_line_info.py \
		language/test_tuple.py runtime/test_launch.py runtime/test_autotuner.py::test_kwargs[False] \
		../../tutorials/06-fused-attention.py::test_op --device=cpu

.PHONY: test-proton
test-proton: all
	$(PYTEST) -n 8 third_party/proton/test --ignore=third_party/proton/test/test_override.py -k "not test_overhead and not test_hw_trace"
	$(PYTEST) third_party/proton/test/test_profile.py::test_hw_trace
	$(PYTEST) third_party/proton/test/test_override.py
	$(PYTEST) third_party/proton/test/test_instrumentation.py::test_overhead

# RISC-V 64-bit cross-compilation

RISCV64_SLEEF_NATIVE_DIR := $(ROOT_DIR)/build/sleef-native
RISCV64_SLEEF_BUILD_DIR := $(ROOT_DIR)/build/sleef-riscv64
RISCV64_SLEEF_INSTALL_DIR := $(ROOT_DIR)/build/sleef-riscv64-install
RISCV64_TOOLCHAIN := $(ROOT_DIR)/cmake/riscv64-linux-gnu.toolchain.cmake

RISCV64_ENV := TRITON_CPU_BACKEND=1 \
	TRITON_BACKENDS_IN_TREE=1 \
	TRITON_CPU_RISCV64_SLEEF_DIR=$(RISCV64_SLEEF_INSTALL_DIR)/lib \
	PYTHONPATH="$(ROOT_DIR)/python"

SLEEF_COMMON_OPTS := \
	-DSLEEF_BUILD_LIBM=ON \
	-DSLEEF_BUILD_DFT=OFF \
	-DSLEEF_BUILD_QUAD=OFF \
	-DSLEEF_BUILD_GNUABI_LIBS=OFF \
	-DSLEEF_BUILD_SCALAR_LIB=OFF \
	-DSLEEF_BUILD_TESTS=OFF \
	-DSLEEF_BUILD_INLINE_HEADERS=OFF \
	-DBUILD_SHARED_LIBS=OFF

.PHONY: build-sleef-native
build-sleef-native:
	cmake -S $(ROOT_DIR)/third_party/sleef -B $(RISCV64_SLEEF_NATIVE_DIR) \
		$(SLEEF_COMMON_OPTS)
	cmake --build $(RISCV64_SLEEF_NATIVE_DIR) -j$(NUM_PROCS) --target mkrename mkrename_gnuabi mkmasked_gnuabi mkdisp mkalias

.PHONY: build-sleef-riscv64
build-sleef-riscv64: build-sleef-native
	cmake -S $(ROOT_DIR)/third_party/sleef -B $(RISCV64_SLEEF_BUILD_DIR) \
		-DCMAKE_TOOLCHAIN_FILE=$(RISCV64_TOOLCHAIN) \
		-DCMAKE_INSTALL_PREFIX=$(RISCV64_SLEEF_INSTALL_DIR) \
		-DNATIVE_BUILD_DIR=$(RISCV64_SLEEF_NATIVE_DIR) \
		$(SLEEF_COMMON_OPTS)
	cmake --build $(RISCV64_SLEEF_BUILD_DIR) -j$(NUM_PROCS)
	cmake --install $(RISCV64_SLEEF_BUILD_DIR)

# RISC-V 64-bit tests

.PHONY: test-riscv64
test-riscv64:
	$(RISCV64_ENV) $(PYTHON) $(ROOT_DIR)/python/test/unit/cpu/riscv64/test_smoke.py

.PHONY: test-riscv64-ops
test-riscv64-ops:
	$(RISCV64_ENV) $(PYTEST) -q \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/test_ops.py

.PHONY: test-riscv64-backend
test-riscv64-backend:
	$(RISCV64_ENV) $(PYTEST) -v \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/test_backend.py \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/test_triton_pipeline.py

.PHONY: test-riscv64-parametric-smoke
test-riscv64-parametric-smoke:
	$(RISCV64_ENV) $(PYTEST) -q -m "not slow" \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/test_parametric.py

.PHONY: test-riscv64-parametric
test-riscv64-parametric:
	$(RISCV64_ENV) $(PYTEST) -q \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/test_parametric.py

RISCV64_DEBUG_DIR := $(ROOT_DIR)/build/riscv64-debug

.PHONY: debug-riscv64
debug-riscv64:
	@echo "=== RISC-V 64 Pipeline Debug: dumping all compilation stages ==="
	$(RISCV64_ENV) $(PYTHON) \
		$(ROOT_DIR)/python/test/unit/cpu/riscv64/debug_dump_pipeline.py \
		$(RISCV64_DEBUG_DIR)
	@echo ""
	@echo "=== Stage artifacts ==="
	@ls -lh $(RISCV64_DEBUG_DIR)/
	@echo ""
	@cat $(RISCV64_DEBUG_DIR)/README.txt

.PHONY: test-riscv64-all
test-riscv64-all: test-riscv64 test-riscv64-ops test-riscv64-backend test-riscv64-parametric

.PHONY: test-python
test-python: test-unit test-regression test-interpret test-proton

.PHONY: test-nogpu
test-nogpu: test-lit test-cpp
	$(PYTEST) python/test/gluon/test_frontend.py
	$(PYTEST) python/test/unit/language/test_frontend.py

.PHONY: test
test: test-lit test-cpp test-python

# pip install-ing

.PHONY: dev-install-requires
dev-install-requires:
	$(PYTHON) -m pip install -r python/requirements.txt
	$(PYTHON) -m pip install -r python/test-requirements.txt


.PHONY: dev-install-torch
dev-install-torch:
	# install torch but ensure pytorch-triton isn't installed
	$(PYTHON) -m pip install torch
	$(PYTHON) -m pip uninstall triton pytorch-triton -y

.PHONY: dev-install-triton
dev-install-triton:
	$(PYTHON) -m pip install -e . --no-build-isolation -v

.PHONY: dev-install
.NOPARALLEL: dev-install
dev-install: dev-install-requires dev-install-triton

.PHONY: dev-install-llvm
.NOPARALLEL: dev-install-llvm
dev-install-llvm:
	LLVM_BUILD_PATH=$(LLVM_BUILD_PATH) scripts/build-llvm-project.sh
	TRITON_BUILD_WITH_CLANG_LLD=1 TRITON_BUILD_WITH_CCACHE=0 \
		LLVM_INCLUDE_DIRS=$(LLVM_BUILD_PATH)/include \
		LLVM_LIBRARY_DIR=$(LLVM_BUILD_PATH)/lib \
		LLVM_SYSPATH=$(LLVM_BUILD_PATH) \
	$(MAKE) dev-install

# Package C++ artifacts

.PHONY: install
install:
	cmake --install $(BUILD_DIR) --prefix $(INSTALL_DIR)

# Updating lit tests

.PHONY: golden-samples
golden-samples: triton-opt
	$(TRITON_OPT) test/TritonGPU/samples/simulated-grouped-gemm.mlir.in -tritongpu-pipeline -canonicalize | \
		$(PYTHON) utils/generate-test-checks.py --source test/TritonGPU/samples/simulated-grouped-gemm.mlir.in --source_delim_regex="\bmodule" \
		-o test/TritonGPU/samples/simulated-grouped-gemm.mlir
	$(TRITON_OPT) test/TritonGPU/samples/descriptor-matmul-pipeline.mlir.in -tritongpu-assign-latencies -tritongpu-schedule-loops -tritongpu-pipeline -canonicalize | \
		$(PYTHON) utils/generate-test-checks.py --source test/TritonGPU/samples/descriptor-matmul-pipeline.mlir.in --source_delim_regex="\bmodule" \
		-o test/TritonGPU/samples/descriptor-matmul-pipeline.mlir

# Documentation
#
.PHONY: docs-requirements
docs-requirements:
	$(PYTHON) -m pip install -r docs/requirements.txt -q

.PHONY: docs-only
docs-only:
	cd docs; PATH="$(BUILD_DIR):$(PATH)" $(PYTHON) -m sphinx . _build/html/main

.PHONY: docs
.NOPARALLEL: docs
docs: docs-requirements docs-only

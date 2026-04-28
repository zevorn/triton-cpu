# Triton RISC-V 64-bit CPU Backend

This document describes the RISC-V 64-bit backend support added to triton-cpu, covering build configuration, cross-compilation workflow, and qemu verification methods.

## Overview

The riscv64 backend enables triton-cpu to compile Triton kernels into RISC-V 64-bit machine code. Supported features:

- **Baseline ISA**: `rv64gc` (`+m,+a,+f,+d,+c`), ABI is `lp64d`
- **Cross-compilation**: Generate riscv64 target artifacts from an x86\_64 host
- **Execution verification**: Run via `qemu-riscv64` user-mode emulation
- **Data type fallback**: Baseline `rv64gc` promotes BF16/FP16 to FP32, and decomposes FP8; with `+zfbfmin`, BF16 is not force-promoted

## Prerequisites

### LLVM with RISC-V Target

Triton's prebuilt LLVM packages only include the X86/NVPTX/AMDGPU targets and do not include RISC-V. You must build LLVM from source with RISC-V support:

```bash
# Checkout the LLVM commit required by triton-cpu (see cmake/llvm-hash.txt)
cd /path/to/llvm-project
git checkout $(head -c 8 /path/to/triton-cpu/cmake/llvm-hash.txt)

# Configure with RISCV target enabled
cmake -S llvm -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir;lld" \
  -DLLVM_TARGETS_TO_BUILD="X86;NVPTX;AMDGPU;RISCV" \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=ON

# Build (use -j4 on machines with <=32GB RAM to avoid OOM)
ninja -C build -j4

# Verify that RISC-V target is included
build/bin/llc --version | grep riscv64
# Expected output: riscv64   - 64-bit RISC-V
```

### Cross-Compilation Toolchain

Install the riscv64 cross-compiler and qemu user-mode emulator:

```bash
# Ubuntu/Debian
sudo apt install gcc-riscv64-linux-gnu qemu-user-static

# Or use a standalone toolchain and set the environment variable:
export TRITON_CPU_RISCV64_CC=/path/to/riscv64-unknown-linux-gnu-gcc
```

### Building Triton

```bash
cd triton-cpu
git submodule update --init third_party/sleef

# Configure (point to your RISCV LLVM build directory)
LLVM_BUILD=/path/to/llvm-project/build
cmake . -G Ninja -B build/riscv \
  -DTRITON_CODEGEN_BACKENDS="nvidia;amd;cpu" \
  -DLLVM_INCLUDE_DIRS=$LLVM_BUILD/include \
  -DLLVM_LIBRARY_DIR=$LLVM_BUILD/lib \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
  -DLLD_DIR=$LLVM_BUILD/lib/cmake/lld \
  -DCMAKE_CXX_FLAGS="-Wno-error=stringop-overflow" \
  # ... other parameters, see Makefile for details

ninja -C build/riscv -j4
```

> **Note**: GCC 15+ produces a spurious `stringop-overflow` warning in
> `TritonGPUToLLVM/ControlFlowOpToLLVM.cpp`.
> `-Wno-error=stringop-overflow` is used to work around this issue.

## Architecture Design

### Compilation Pipeline

```
GPUTarget("cpu", "riscv64", 0)
  → CPUBackend.__init__() derives target configuration from _TARGET_DEFAULTS["riscv64"]
    → CPUOptions(target_arch="riscv64",
                 target_triple="riscv64-unknown-linux-gnu",
                 target_cpu="generic-rv64",
                 target_features="+m,+a,+f,+d,+c",
                 target_abi="lp64d")

Triton IR
  → make_ttir()   [Common optimizations: inlining, CSE, DCE]
  → make_ttcir()  [TritonCPU dialect conversion]
  → make_tttcir() [Target-specific optimizations: riscv64 branch]
      - RVV dot optimization (ConvertDotToRVV when `+v` is present), generic dot fallback
      - BF16 selects hardware path or FP32 fallback based on target features (`+zfbfmin`)
      - FP8 decomposition
      - FP16 math ops select hardware path or FP32 promotion based on target features (`+zfh`)
  → make_llir()   [TritonCPU → LLVM IR]
      - llvm.set_target("riscv64-unknown-linux-gnu", "generic-rv64", ...)
      - llvm.optimize_module() passes target CPU and features
      - Vector lowering: OuterProduct pattern (no x86/ARM flags set)
  → make_asm()    [LLVM IR → RISC-V assembly]
      - llvm.translate_to_asm() uses riscv64 triple/cpu/features
  → make_so()     [Assembly → shared library]
      - _cross_build() invokes riscv64-linux-gnu-gcc
      - -march derived from target_features, e.g., rv64gc or rv64gc_zfbfmin
      - -mabi=lp64d
      - readelf verifies output is RISC-V ELF
```

### Key Modifications Relative to Upstream triton-cpu

| File | Modification |
|------|----------|
| `triton_cpu.cc` | `add_vector_to_llvmir` accepts a `target_arch` parameter, conditionally sets `opts.x86`/`opts.armNeon` based on architecture |
| `compiler.py` | Added `_TARGET_DEFAULTS`, `CPUOptions` target fields, `_effective_arch`/`_effective_features`, cross-compilation pipeline |
| `llvm.cc` | Added `set_target()` binding, extended `translate_to_asm()` to support `enable_fast_math` parameter |
| `driver.py` | Added foreign ELF architecture detection in `load_binary()` |
| `qemu_runner.py` | Standalone qemu-riscv64 execution utility |

## Environment Variables

| Variable | Description | Default |
|--------|------|--------|
| `TRITON_CPU_RISCV64_CC` | Cross-compiler path | Auto-detected: `riscv64-linux-gnu-gcc` or `riscv64-unknown-linux-gnu-gcc` |
| `TRITON_CPU_RISCV64_SYSROOT` | Cross-compilation sysroot path | (none) |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | Path to riscv64 `libTritonCPURuntime.so` | (none) |
| `TRITON_CPU_RISCV64_QEMU` | qemu executable path | Auto-detected: `qemu-riscv64` |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | Cross-compiled SLEEF library directory (containing `libsleef.a`). When set, `+v` targets use RVVM1 math functions; falls back to `libm` when unset or invalid | (none, falls back to libm) |
| `TRITON_DISABLE_OPENMP` | Disable OpenMP in cross-compilation | (none) |

## Verification Methods

### Quick Smoke Test

```bash
TRITON_BACKENDS_IN_TREE=1 PYTHONPATH=python python3 test_riscv64.py
```

The test consists of three phases:
1. **Host CPU test** (requires torch): Run vector\_add on x86
2. **Cross-compilation test**: LLVM IR → riscv64 .so, readelf confirms RISC-V architecture
3. **qemu execution test**: Cross-compiled kernel runs under qemu-riscv64 and verifies output correctness

### Manual Cross-Compilation Test

```python
from triton._C.libtriton import llvm

llvm.init_targets()

ir = '''
target triple = "riscv64-unknown-linux-gnu"
define void @my_kernel(ptr %p) { ret void }
'''

asm = llvm.translate_to_asm(
    ir, "riscv64-unknown-linux-gnu", "generic-rv64",
    "+m,+a,+f,+d,+c", [], False, False, False
)
print(asm)  # Outputs RISC-V assembly
```

## Data Type Support

| Type | riscv64 (rv64gc) Support | Behavior |
|------|---------------------------|------|
| f32 | Natively supported | Direct LLVM lowering |
| f64 | Natively supported | Direct LLVM lowering |
| BF16 | Baseline promotes to FP32; `+zfbfmin` does not force promotion | BF16 conversion strategy determined by `target_features` |
| FP16 | Baseline math ops promote to FP32; `+zfh` does not force promotion | FP16 math function strategy determined by `target_features` |
| FP8 | Decomposed | Type conversions decomposed into supported types |
| i32/i64 | Natively supported | Direct LLVM lowering |

## Known Limitations

- **RVV optimization (experimental)**: `+v` targets lower matrix multiply to
  vector FMA operations via the ConvertDotToRVV pass, and the LLVM backend
  automatically maps these to RVV instructions. Baseline rv64gc uses generic
  LLVM lowering.
- **libsleef RVV (implemented)**: `+v` targets use RVVM1 math functions
  (`Sleef_sinfx_u10rvvm1`, etc.) when `TRITON_CPU_RISCV64_SLEEF_DIR` points
  to a valid cross-compiled SLEEF library. Gracefully falls back to `libm`
  when unset.
- **Cross-compiled .so cannot be loaded on x86 host**: `driver.py` detects
  foreign ELF and raises a clear error; use qemu for execution.
- **qemu limitations**: Suitable for correctness verification, not for
  performance benchmarking. Thread scheduling behavior may differ from real
  hardware.

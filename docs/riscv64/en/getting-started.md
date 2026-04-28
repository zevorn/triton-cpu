# Getting Started with Triton CPU on RISC-V 64

This document describes how to set up the environment, build Triton CPU, and run
Triton kernels on a RISC-V 64-bit target (via cross-compilation + qemu user-mode
emulation).

## Requirements

### Host System

- Linux x86_64 (verified on Ubuntu 22.04+, Arch Linux)
- Python 3.12+
- CMake 3.18+

### Cross-Compilation Toolchain

```bash
# Ubuntu/Debian
sudo apt install gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    binutils-riscv64-linux-gnu qemu-user-static

# Arch Linux
sudo pacman -S riscv64-linux-gnu-gcc riscv64-linux-gnu-binutils qemu-user
```

Verify the toolchain:

```bash
riscv64-linux-gnu-gcc --version   # GCC 13+ recommended
qemu-riscv64 --version            # QEMU 7.0+ recommended
```

### RISC-V Sysroot

The cross-linker needs access to RISC-V system libraries:

```bash
# Ubuntu automatically provides sysroot at /usr/riscv64-linux-gnu
ls /usr/riscv64-linux-gnu/lib/libc.so.6

# If using a custom sysroot:
export TRITON_CPU_RISCV64_SYSROOT=/path/to/riscv64-sysroot
```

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

For compilation pipeline internals, see the [Architecture Document](architecture.md).

## Building Triton CPU

```bash
git clone https://github.com/triton-lang/triton-cpu.git
cd triton-cpu
git submodule update --init third_party/sleef

# Method 1: pip install (simple)
pip install -e . --no-build-isolation -v

# Method 2: use custom LLVM build directory (point to the RISCV LLVM built above)
LLVM_BUILD=/path/to/llvm-project/build
cmake . -G Ninja -B build/riscv \
  -DTRITON_CODEGEN_BACKENDS="nvidia;amd;cpu" \
  -DLLVM_INCLUDE_DIRS=$LLVM_BUILD/include \
  -DLLVM_LIBRARY_DIR=$LLVM_BUILD/lib \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
  -DLLD_DIR=$LLVM_BUILD/lib/cmake/lld \
  -DCMAKE_CXX_FLAGS="-Wno-error=stringop-overflow"
ninja -C build/riscv -j4

# Verify build success
TRITON_CPU_BACKEND=1 python -c "import triton; print('OK')"
```

> **Note**: GCC 15+ produces a spurious `stringop-overflow` warning in `TritonGPUToLLVM/ControlFlowOpToLLVM.cpp`. `-Wno-error=stringop-overflow` is used to work around this issue.

## Building RISC-V SLEEF Math Library (Optional)

SLEEF provides vectorized math functions (sin, cos, exp, log) for RVV.
Without SLEEF, math operations fall back to scalar libm.

```bash
# Two-stage build: compile native tools first, then cross-compile library
make build-sleef-riscv64

# Verify RVVM1 symbols exist
riscv64-linux-gnu-nm --defined-only build/sleef-riscv64-install/lib/libsleef.a \
    | grep Sleef_sinfx_u10rvvm1
```

Makefile test targets automatically set `TRITON_CPU_RISCV64_SLEEF_DIR`.
For SLEEF integration technical details, see the [Architecture Document](architecture.md).

## Running Tests

### Quick Smoke Test

```bash
make test-riscv64
```

Runs three tests: host CPU vector_add, riscv64 cross-compilation, qemu execution verification.

### Full Test Suite

```bash
# Backend + pipeline tests (including model fragments)
make test-riscv64-backend

# Parametric operator tests (1170+ tests)
make test-riscv64-parametric-smoke   # Exclude slow tests
make test-riscv64-parametric         # Full matrix

# All tests
make test-riscv64-all
```

For the full test coverage matrix, see the [Reference Guide](reference.md).

## Writing Triton Kernels

Triton kernels for the CPU backend are written identically to GPU kernels; only the launch mechanism differs.

### Example: Vector Addition

```python
import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

# Run on host CPU
# Requires TRITON_CPU_BACKEND=1 environment variable
n = 1024
x = torch.randn(n)
y = torch.randn(n)
out = torch.empty(n)
grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=256)
```

### Cross-Compiling to RISC-V

Use the `triton.compile()` API to specify the riscv64 target:

```python
from triton.backends.compiler import GPUTarget

src = triton.compiler.ASTSource(
    fn=vector_add_kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32",
               "n": "i32", "BLOCK_SIZE": "constexpr"},
    constexprs={"BLOCK_SIZE": 256},
)

# Compile to riscv64 baseline
compiled = triton.compile(
    src,
    target=GPUTarget("cpu", "riscv64", 0),
)

# Compile with RVV vector extension enabled
compiled_rvv = triton.compile(
    src,
    target=GPUTarget("cpu", "riscv64", 0),
    options={"target_features": "+m,+a,+f,+d,+c,+v"},
)

# Access compilation artifacts
asm = compiled.asm["asm"]       # RISC-V assembly
so_bytes = compiled.asm["so"]   # Cross-linked shared library (ELF)
```

### Running Under QEMU

Use `QemuRunner` to execute cross-compiled kernels:

```python
from triton.backends.cpu.qemu_runner import QemuRunner

runner = QemuRunner(target_features="+m,+a,+f,+d,+c,+v")
output, expected = runner.run_vector_add(
    compiled_rvv.asm["so"],
    compiled_rvv.metadata.name,
    n=1024, block_size=256,
)
```

For more QemuRunner methods and supported model fragments (Softmax, LayerNorm, MLP), see the [Reference Guide](reference.md).

## FAQ

### "Torch not compiled with CUDA enabled"

Set `TRITON_CPU_BACKEND=1` at runtime:

```bash
TRITON_CPU_BACKEND=1 python your_script.py
```

### Cross-Compiler Not Found

Install `riscv64-linux-gnu-gcc` or specify the path manually:

```bash
export TRITON_CPU_RISCV64_CC=/opt/riscv/bin/riscv64-unknown-linux-gnu-gcc
```

### QEMU Execution Fails

Verify the sysroot contains required libraries:

```bash
qemu-riscv64 -L /usr/riscv64-linux-gnu /usr/riscv64-linux-gnu/bin/ls
```

### SLEEF Tests Skipped

Build the RISC-V SLEEF library first:

```bash
make build-sleef-riscv64
```

### Vector Library Tests Fail

Ensure `test_math.py` vector size detection matches the backend:

```bash
# Run x86 vector library tests
TRITON_CPU_BACKEND=1 python -m pytest python/test/unit/cpu/test_math.py --device=cpu -q
```

For the full environment variable list and supported RISC-V extensions, see the [Reference Guide](reference.md).

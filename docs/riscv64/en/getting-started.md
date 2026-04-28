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
# Ubuntu automatically provides a sysroot at /usr/riscv64-linux-gnu
ls /usr/riscv64-linux-gnu/lib/libc.so.6

# If using a custom sysroot:
export TRITON_CPU_RISCV64_SYSROOT=/path/to/riscv64-sysroot
```

## Building Triton CPU

```bash
git clone https://github.com/triton-lang/triton-cpu.git
cd triton-cpu

# Install Python dependencies and build
pip install -e . --no-build-isolation -v

# Verify the build succeeded
TRITON_CPU_BACKEND=1 python -c "import triton; print('OK')"
```

## Building the RISC-V SLEEF Math Library (Optional)

SLEEF provides vectorized math functions (sin, cos, exp, log) for RVV.
Without SLEEF, math operations fall back to scalar libm.

```bash
# Two-stage build: first compile native tools, then cross-compile the library
make build-sleef-riscv64

# Verify that RVVM1 symbols exist
riscv64-linux-gnu-nm --defined-only build/sleef-riscv64-install/lib/libsleef.a \
    | grep Sleef_sinfx_u10rvvm1
```

The test targets in the Makefile automatically set `TRITON_CPU_RISCV64_SLEEF_DIR`.

## Running Tests

### Quick Smoke Test

```bash
make test-riscv64
```

This runs three tests: host CPU vector_add, riscv64 cross-compilation, and qemu execution verification.

### Full Test Suite

```bash
# Backend + pipeline tests (including model fragments)
make test-riscv64-backend

# Parameterized operator tests (1170+ tests)
make test-riscv64-parametric-smoke   # Excludes slow tests
make test-riscv64-parametric         # Full matrix

# All tests
make test-riscv64-all
```

### Test Tiers

| Target | Test Count | Coverage |
|--------|-----------|----------|
| `test-riscv64` | 3 | Smoke: host CPU, cross-compilation, qemu |
| `test-riscv64-ops` | 26 | LLVM IR operator qemu verification |
| `test-riscv64-backend` | 136 | Backend + pipeline + model fragments |
| `test-riscv64-parametric` | 1200 | 202 operators x 5 shapes + 30 RVV |

## Writing Triton Kernels

Triton kernels for the CPU backend are written exactly the same way as for GPU;
the only difference is the launch mechanism.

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

# Run on the host CPU
# Requires setting the environment variable TRITON_CPU_BACKEND=1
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

### Executing Under QEMU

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

### Model Fragment Tests

In addition to basic operators, more complex model-fragment-level kernels are
also supported:

```python
# Softmax (single-pass row reduction)
output, expected = runner.run_softmax(
    softmax_compiled.asm["so"], softmax_compiled.metadata.name,
    n_rows=64, n_cols=256, block_size=256,
)

# LayerNorm (multi-pass reduction)
out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = \
    runner.run_layernorm_fwd(
        layernorm_compiled.asm["so"], layernorm_compiled.metadata.name,
        M=32, N=128, block_size=128,
    )

# MLP (three-kernel chained composition: matmul -> GELU -> matmul)
output, expected = runner.run_mlp(
    matmul1_so_bytes=mm1.asm["so"], matmul1_name=mm1.metadata.name,
    gelu_so_bytes=gelu.asm["so"], gelu_name=gelu.metadata.name,
    matmul2_so_bytes=mm2.asm["so"], matmul2_name=mm2.metadata.name,
    M=16, K=64, H=128, N=64,
)
```

## Environment Variable Reference

| Variable | Purpose | Default |
|----------|---------|---------|
| `TRITON_CPU_BACKEND` | Enable the CPU backend | Not set |
| `TRITON_CPU_RISCV64_CC` | Cross-compiler path | Auto-detected |
| `TRITON_CPU_RISCV64_SYSROOT` | Cross-linking sysroot | `/usr/riscv64-linux-gnu` |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | libTritonCPURuntime.so path | Not set |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | Cross-compiled SLEEF library path | Not set (falls back to libm) |
| `TRITON_CPU_RISCV64_QEMU` | qemu-riscv64 path | Auto-detected |
| `TRITON_DISABLE_OPENMP` | Disable OpenMP parallelism | Not set (enabled) |
| `OMP_NUM_THREADS` | OpenMP thread count | System core count |

## Supported RISC-V Extensions

| Feature Flag | GCC -march | Effect |
|-------------|------------|--------|
| `+m,+a,+f,+d,+c` | `rv64gc` | Baseline (required) |
| `+v` | `rv64gcv` | RVV vector instructions + SLEEF RVVM1 math library |
| `+zfbfmin` | `rv64gc_zfbfmin` | BF16 hardware conversion (fcvt.bf16.s) |
| `+zfh` | `rv64gc_zfh` | FP16 hardware arithmetic (fadd.h) |
| Unknown feature | `rv64gc` (warning) | Safe fallback with a printed warning |

## Multi-Core Parallelism

Triton CPU maps grid points to multiple threads via OpenMP. Each
`tl.program_id(axis)` returns the grid coordinate of the current thread.

```python
# 16 grid points, 4 threads
kernel[(16,)](x, y, out, n, BLOCK_SIZE=1024)
# With OMP_NUM_THREADS=4: each thread processes 4 blocks
```

qemu-riscv64 user mode fully supports OpenMP multi-threading (pthreads are
mapped to host threads).

## FAQ

### "Torch not compiled with CUDA enabled"

Set `TRITON_CPU_BACKEND=1` at runtime:

```bash
TRITON_CPU_BACKEND=1 python your_script.py
```

### Cross-compiler not found

Install `riscv64-linux-gnu-gcc` or manually specify the path:

```bash
export TRITON_CPU_RISCV64_CC=/opt/riscv/bin/riscv64-unknown-linux-gnu-gcc
```

### QEMU execution fails

Verify that the sysroot contains the required libraries:

```bash
qemu-riscv64 -L /usr/riscv64-linux-gnu /usr/riscv64-linux-gnu/bin/ls
```

### SLEEF tests are skipped

You need to build the RISC-V SLEEF library first:

```bash
make build-sleef-riscv64
```

### Vector library tests fail

Make sure the vector size detection in `test_math.py` is consistent with the
backend:

```bash
# Run x86 vector library tests
TRITON_CPU_BACKEND=1 python -m pytest python/test/unit/cpu/test_math.py --device=cpu -q
```

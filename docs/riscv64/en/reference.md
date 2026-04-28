# Triton CPU RISC-V 64 Reference Guide

This document consolidates all tables, mapping relationships, and reference data as the single authoritative source.

---

## 1. Feature to `-march` Mapping

### 1.1 Single-Letter Extension Folding

The baseline `+m,+a,+f,+d,+c` maps to `rv64gc` ("G" shorthand plus "C" compressed instructions). When `+v` is present, it is directly appended. All baseline features (`m`, `a`, `f`, `d`, `c`) are required; missing any will cause a hard error.

| target\_features | GCC -march |
|-----------------|------------|
| `+m,+a,+f,+d,+c` | `rv64gc` |
| `+m,+a,+f,+d,+c,+v` | `rv64gcv` |

### 1.2 Multi-Letter Extension Ordering

Multi-letter extensions are appended after the base architecture separated by underscores, in the fixed canonical order defined by `_RISCV_GCC_EXTENSION_ORDER`:

```
("zfh", "zfbfmin", "zvfh", "zvfhmin")
```

| target\_features | GCC -march |
|-----------------|------------|
| `+m,+a,+f,+d,+c,+zfbfmin` | `rv64gc_zfbfmin` |
| `+m,+a,+f,+d,+c,+zfh` | `rv64gc_zfh` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin` | `rv64gcv_zfh_zfbfmin` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin,+zvfh,+zvfhmin` | `rv64gcv_zfh_zfbfmin_zvfh_zvfhmin` |
| `+m,+a,+f,+d,+c,+zzzz` (unknown) | `rv64gc` (warn + safe fallback) |

Ordering follows the RISC-V ISA specification convention.

### 1.3 Extension Dependencies

| Extension | Dependencies |
|-----------|-------------|
| `zvfh` | `v`, `zfh` |
| `zvfhmin` | `v` |

Requesting `+zvfh` without `+v` or `+zfh` triggers a hard error.

### 1.4 Supported Extensions

| Feature | Purpose | Scalar/Vector | Compiler behavior |
|---------|---------|---------------|-------------------|
| `v` | RISC-V Vector Extension (RVV 1.0) | Vector | Activates ConvertDotToRVV + SLEEF RVVM1 |
| `zfh` | Scalar FP16 operations | Scalar | FP16 not promoted to FP32 |
| `zfbfmin` | Scalar BF16 conversion | Scalar | BF16 not promoted to FP32 |
| `zvfh` | Vector FP16 operations | Vector (requires `v` + `zfh`) | Vector FP16 path |
| `zvfhmin` | Vector FP16 widening only | Vector (requires `v`) | Vector FP16 widening path |

### 1.5 Implementation Functions

- `_target_feature_set(features)`: Parses `+m,+a,...` string into lowercase set
- `_validate_riscv_features(features)`: Checks baseline, warns unknown extensions, validates dependencies
- `_sanitized_riscv_features(features)`: Returns baseline-only set when unknown features present
- `_riscv_features_to_march(features)`: Builds march string from validated features
- `_target_features_to_march(options)`: Dispatches by target\_arch

---

## 2. Data Type Support

| Type | riscv64 (rv64gc) | Behavior |
|------|------------------|----------|
| f32 | Native support | Direct LLVM lowering |
| f64 | Native support | Direct LLVM lowering |
| BF16 | Baseline promotes to FP32; `+zfbfmin` retains BF16 | Determined by `target_features` |
| FP16 | Baseline math promoted to FP32; `+zfh` retains FP16 | Determined by `target_features` |
| FP8 | Decomposed | Type conversions decomposed to supported types |
| i32/i64 | Native support | Direct LLVM lowering |

### SLEEF Math Library Behavior

| Target | SLEEF\_DIR status | Math library | Notes |
|--------|-------------------|-------------|-------|
| rv64gc (no +v) | Any | libm | Gate rejects: no +v |
| rv64gcv (+v) | Valid riscv64 SLEEF | SLEEF RVVM1 | Full dispatch |
| rv64gcv (+v) | Not set | libm (fallback) | Gate: no directory |
| rv64gcv (+v) | Malformed file | libm (fallback) | nm fails |
| rv64gcv (+v) | Wrong architecture | libm (fallback) | readelf rejects |
| rv64gcv (+v) | Mixed x86+riscv64 | libm (fallback) | Per-member check |
| rv64gcv (+v) | Undefined-only symbols | libm (fallback) | --defined-only |

---

## 3. Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `TRITON_CPU_RISCV64_CC` | Cross-compiler path | Auto-detect: `riscv64-linux-gnu-gcc` or `riscv64-unknown-linux-gnu-gcc` |
| `TRITON_CPU_RISCV64_SYSROOT` | Cross-compilation sysroot path | (none) |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | Path to riscv64 `libTritonCPURuntime.so` | (none) |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | Cross-compiled SLEEF library directory (containing `libsleef.a`). When set, `+v` targets use RVVM1 math functions | (none, falls back to libm) |
| `TRITON_CPU_RISCV64_QEMU` | qemu-riscv64 executable path | Auto-detect |
| `TRITON_DISABLE_OPENMP` | Disable OpenMP in cross-compilation | (none, enabled by default) |
| `OMP_NUM_THREADS` | OpenMP parallel thread count | System core count |

### Compilation Artifacts

One complete compilation produces the following intermediate artifacts, accessible via the `compiled.asm` dictionary:

| Key | Content | Purpose |
|-----|---------|---------|
| `"ttir"` | Triton IR text | Debug frontend conversion |
| `"ttcir"` | Triton CPU IR text | Debug CPU lowering |
| `"tttcir"` | Target Triton CPU IR text | Debug architecture specialization |
| `"llir"` | LLVM IR text | Inspect vectorization, type conversion |
| `"asm"` | Assembly text | Verify instruction selection (vsetvli, vfmacc, etc.) |
| `"so"` | ELF shared library binary | Actual executable kernel |

### Cache Keys

`CPUOptions.hash()` includes the following environment variables in cache key computation:

```python
for env_name in (
    f"TRITON_CPU_{arch_upper}_CC",
    f"TRITON_CPU_{arch_upper}_SYSROOT",
    f"TRITON_CPU_{arch_upper}_RUNTIME_DIR",
    f"TRITON_CPU_{arch_upper}_SLEEF_DIR",
    f"TRITON_CPU_{arch_upper}_QEMU",
    "TRITON_DISABLE_OPENMP",
):
    hash_dict[f"_env_{env_name}"] = os.environ.get(env_name, "")
```

Changing SLEEF directory, sysroot, or other environment variables automatically triggers recompilation.

---

## 4. QemuRunner API

### 4.1 Driver Templates

| Template | Purpose | Kernel signature |
|----------|---------|-----------------|
| `_VECTOR_ADD_DRIVER` | Single-threaded vector add | `(float*, float*, float*, int, pid, ...)` |
| `_VECTOR_ADD_OMP_DRIVER` | Multi-threaded vector add | Same + OpenMP |
| `_BF16_DRIVER` | BF16 vector add | `(uint16_t*, uint16_t*, uint16_t*, ...)` |
| `_FP16_DRIVER` | FP16 vector add | `(_Float16*, _Float16*, _Float16*, ...)` |
| `_SOFTMAX_DRIVER` | Softmax | `(float* out, float* in, int n_cols, ...)` |
| `_SOFTMAX_OMP_DRIVER` | Multi-threaded Softmax | Same + OpenMP |
| `_LAYERNORM_DRIVER` | LayerNorm forward | `(X, Y, W, B, Mean, Rstd, ...)` |
| `_LAYERNORM_OMP_DRIVER` | Multi-threaded LayerNorm | Same + OpenMP |
| `_MATMUL_DRIVER` | Matrix multiply | `(float* a, float* b, float* c, M, N, K, strides..., pid, ...)` |
| `_MLP_DRIVER` | MLP 3-stage pipeline | matmul1 → GeLU → matmul2 |

### 4.2 API Methods

| Method | Purpose | Parameters |
|--------|---------|------------|
| `run_vector_add()` | Vector add correctness | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_vector_add_omp()` | Multi-threaded vector add | Same + num\_threads |
| `run_bf16_vector_add()` | BF16 vector add | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_fp16_vector_add()` | FP16 vector add | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_softmax()` | Softmax correctness | kernel\_so\_bytes, kernel\_name, n\_rows, n\_cols, block\_size |
| `run_softmax_omp()` | Multi-threaded Softmax | Same + num\_threads |
| `run_layernorm_fwd()` | LayerNorm forward | kernel\_so\_bytes, kernel\_name, M, N, block\_size |
| `run_layernorm_fwd_omp()` | Multi-threaded LayerNorm | Same + num\_threads |
| `run_matmul()` | Matrix multiply | kernel\_so\_bytes, kernel\_name, M, N, K, block\_m/n/k |
| `run_mlp()` | MLP end-to-end | mm1/gelu/mm2 so\_bytes + names, M, K, H, N |

---

## 5. Test Coverage Matrix

| Test file | Test count | Coverage |
|-----------|-----------|---------|
| `test_qemu_extensions.py` | 27 | QEMU extension verification (max/rv64/rva23u64/SIGILL/zvfh) |
| `test_backend.py` | 61+14 | Backend unit tests (option parsing, policies, ELF validation, cache keys) |
| `test_parametric.py` | 1170+30 | Parametric operators (202 ops x 5 shapes + 30 RVV VP-intrinsic) |
| `test_triton_pipeline.py` | 75 | Triton end-to-end (RVV/BF16/FP16/OMP/model fragments/negative) |
| `test_ops.py` | 26 | LLVM IR operator smoke tests |

### Makefile Test Targets

| Target | Test count | Coverage |
|--------|-----------|---------|
| `test-riscv64` | 3 | Smoke: host CPU, cross-compile, qemu |
| `test-riscv64-ops` | 26 | LLVM IR operator qemu verification |
| `test-riscv64-backend` | 136 | Backend + pipeline + model fragments |
| `test-riscv64-parametric` | 1200 | 202 operators x 5 shapes + 30 RVV |
| `test-riscv64-all` | All | All of the above |

### Parametric Operator Categories

| Category | Included operators |
|----------|-------------------|
| Float arithmetic | f32/f64 add/sub/mul/div/neg/fma |
| Integer arithmetic | i8/i16/i32/i64 x 9 ops |
| Unsigned arithmetic | u8/u16/u32/u64 x 7 ops |
| libm math functions | 36 unary + 10 binary |
| LLVM intrinsics | ctpop/ctlz/cttz/smin/smax/bswap |
| Type conversions | 26 pairs (signed/unsigned/float) |
| Reductions | f32/f64/i8-i64 reduce\_sum |
| BF16 | add/sub/mul/neg + cvt (bfloat16 bit ops) |
| FP16 | add/sub/mul/neg/fabs |
| RVV VP-intrinsic | 6 ops x 5 shapes (scalable vectors) |

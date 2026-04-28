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
| `TRITON_CPU_BACKEND` | Enable/select the CPU backend | Unset (default 0) |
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

`QemuRunner` generates C driver programs for each test scenario. `_VECTOR_ADD_DRIVER` and `_VECTOR_ADD_OMP_DRIVER` are module-level global strings; the remaining templates are defined locally within their respective methods.

| Global template | Purpose |
|----------------|---------|
| `_VECTOR_ADD_DRIVER` | Single-threaded f32 vector add |
| `_VECTOR_ADD_OMP_DRIVER` | Multi-threaded f32 vector add (OpenMP) |

### 4.2 Public Method Signatures

All public methods of `QemuRunner`, with signatures and return values extracted from `third_party/cpu/backend/qemu_runner.py`.

| Method | Purpose | Signature | Return value |
|--------|---------|-----------|-------------|
| `run_vector_add` | f32 vector add correctness | `(kernel_so_bytes, kernel_name, n=1024, block_size=1024, base_offset_bytes=0)` | `(out, expected)` — two `np.ndarray[f32]` |
| `run_vector_add_omp` | Multi-threaded f32 vector add | `(kernel_so_bytes, kernel_name, n=4096, block_size=32, num_threads=4)` | `(out, expected)` — two `np.ndarray[f32]` |
| `run_typed_vector_add` | Multi-type vector add (bf16/fp16) | `(kernel_so_bytes, kernel_name, dtype, n=128, block_size=32)` | `(result, expected)` — for `"bf16"`: f32 decoded values; for `"fp16"`: fp16 values |
| `run_matmul` | Matrix multiply correctness | `(kernel_so_bytes, kernel_name, M, N, K, block_m=16, block_n=16)` | `(result, expected)` — two `np.ndarray[f32]`, shape `(M, N)` |
| `run_softmax` | Softmax correctness | `(kernel_so_bytes, kernel_name, n_rows=4, n_cols=128, block_size=128, input_data=None)` | `(out, expected)` — two `np.ndarray[f32]`, shape `(n_rows, n_cols)` |
| `run_softmax_omp` | Multi-threaded Softmax | `(kernel_so_bytes, kernel_name, n_rows=64, n_cols=128, block_size=128, num_threads=4, input_data=None)` | `(out, expected)` — two `np.ndarray[f32]`, shape `(n_rows, n_cols)` |
| `run_layernorm_fwd` | LayerNorm forward | `(kernel_so_bytes, kernel_name, M=4, N=128, eps=1e-5, block_size=128)` | `(out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd)` — 6 `np.ndarray[f32]` |
| `run_layernorm_fwd_omp` | Multi-threaded LayerNorm | `(kernel_so_bytes, kernel_name, M=32, N=128, eps=1e-5, block_size=128, num_threads=4)` | `(out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd)` — 6 `np.ndarray[f32]` |
| `run_mlp` | MLP end-to-end (matmul→GeLU→matmul) | `(matmul1_so_bytes, matmul1_name, gelu_so_bytes, gelu_name, matmul2_so_bytes, matmul2_name, M=16, K=64, H=128, N=64, block_m=16, block_n=16, block_k=16, gelu_block=128, x_shape=None, w1_shape=None, w2_shape=None)` | `(out, expected)` — two `np.ndarray[f32]`, shape `(M, N)` |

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

---

## 6. Implementation Status Snapshot

The following data is from the state at which the RISC-V 64 backend implementation was completed, preserved as a historical reference.

### Feature Completion Status

| Feature area | Status | Key evidence |
|-------------|--------|-------------|
| QEMU extension verification | Complete | 27 qemu extension tests (max/rv64/rva23u64/SIGILL/zvfh) |
| Dynamic -march mapping | Complete | Mapping + unknown feature fallback + dependency validation + GCC validation |
| BF16 conditional compilation | Complete | Baseline FP32 promotion + zfbfmin fcvt instructions + qemu correctness |
| FP16 conditional compilation | Complete | Baseline FP32 promotion + zfh fadd.h instructions + qemu correctness |
| RVV vector optimization | Complete | ConvertDotToRVV 170 LOC + 1303 RVV instructions + matmul qemu |
| SLEEF RVVM1 | Complete | Symbol generation + 9-step validation chain + sin/cos/exp/log qemu |
| Parametric test framework | Complete | 1200 parametric tests (202 operators x 5 shapes) + 30 RVV + BF16/FP16 |
| QemuRunner infrastructure | Complete | Dynamic march + cache keys (including SLEEF\_DIR) |
| Integration tests pass | Complete | test\_opt 2 pass + test\_math 1656 pass + riscv64 1319 pass |

### Key Metrics

| Metric | Value |
|--------|-------|
| Lines of code added | ~4 200 |
| Files modified | 22 |
| New C++ (ConvertDotToRVV) | 187 LOC |
| New Python tests | ~3 600 LOC |
| New documentation | ~600 LOC |
| riscv64 total tests | 1 352 (including conditional skips) |
| x86 test\_math pass | 1 656 |
| Parametric operators | 202 |
| RVV VP-intrinsic tests | 30 |
| Model fragment tests | 32 (softmax 10 + layernorm 7 + MLP 6 + negative 9) |
| QemuRunner methods | 9 (vector\_add×3 + softmax×2 + layernorm×2 + matmul + mlp) |
| Implementation review iterations | 25 (19 base + 6 model fragments) |

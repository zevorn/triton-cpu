# Triton CPU Backend for RISC-V: Technical Deep Dive

This document is written for engineers who have experience with LLVM backends
(IR, SelectionDAG, register allocation, instruction selection), cross-compilation
toolchains, and the RISC-V ISA with RVV vector extension basics, but who are
unfamiliar with the Triton compiler framework.

---

## 1. What is Triton?

### 1.1 Triton's Relationship to CUDA

Triton is an open-source programming language and compiler designed by OpenAI for
writing highly efficient GPU kernels. In the GPU world, the dominant tool for
writing compute kernels is NVIDIA CUDA. CUDA gives programmers explicit control
over threads, shared memory, warps, and thread blocks, but requires deep
expertise in GPU microarchitecture to achieve good performance. Triton raises the
abstraction level: the programmer writes Python-decorated kernel functions that
operate on **blocks** (tiles) of data, and the Triton compiler handles
scheduling, memory coalescing, and vectorization automatically.

Think of it this way: CUDA is like writing assembly-level GPU code, while Triton
is like writing in a high-level DSL that compiles down through MLIR-based passes
into machine code. For an LLVM backend developer, the analogy is:

> **Triton is to GPU/CPU kernels what Clang is to C/C++ -- a frontend that
> produces structured IR, which is then progressively lowered through
> target-specific passes into machine code.**

### 1.2 Why a CPU Backend Is Needed

Triton was originally GPU-only (targeting NVIDIA PTX/SASS, AMD AMDGPU, and Intel
XPU). The CPU backend (`triton-cpu`) extends this to general-purpose processors,
enabling:

- **Unified kernel source**: Write one Triton kernel that runs on both GPU and
  CPU without maintaining two codebases.
- **Development and testing on commodity hardware**: Develop and validate
  kernels on a laptop, then deploy to GPU servers.
- **Emerging architectures**: Run Triton workloads on RISC-V hardware where no
  GPU exists.
- **Cross-compilation and emulation**: Cross-compile for RISC-V on an x86 host
  and validate under QEMU before deploying to real hardware.

### 1.3 Triton Kernel Programming Model

A Triton kernel is a Python function decorated with `@triton.jit`. The core
concepts a kernel author uses are:

| Triton Concept        | Meaning                                                                                              |
| --------------------- | ---------------------------------------------------------------------------------------------------- |
| `tl.program_id(axis)` | Returns the index of the current **program instance** along the given axis (0, 1, or 2).             |
| Grid                  | A 3D launch grid `(gridX, gridY, gridZ)` -- each cell is one program instance.                      |
| Block / BLOCK_SIZE    | A tile of data processed by a single program instance. Declared as `tl.constexpr` (compile-time).    |
| `tl.arange(0, N)`    | Creates a vector of consecutive integers `[0, 1, ..., N-1]` -- the block-local element offsets.      |
| `tl.load` / `tl.store`| Masked vector load/store from/to global memory.                                                     |
| `tl.dot(a, b)`       | Tiled matrix multiply-accumulate.                                                                    |
| `constexpr`           | Parameters that are specialized at compile time and are **not** part of the runtime kernel ABI.      |

Here is a minimal vector-add kernel (from `test_triton_pipeline.py`):

```python
@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

The **grid** is computed on the host side:
`grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1)`. Each program
instance processes one tile of `BLOCK_SIZE` elements.

### 1.4 Analogy for LLVM Backend Developers

| LLVM Backend Concept             | Triton CPU Equivalent                                        |
| -------------------------------- | ------------------------------------------------------------ |
| C/C++ source code                | Python kernel decorated with `@triton.jit`                   |
| Clang frontend -> LLVM IR        | Triton frontend -> TTIR (Triton IR in MLIR)                  |
| LLVM IR                          | TTIR (Triton IR, an MLIR dialect)                            |
| Target-independent optimization  | TTIR passes (CSE, canonicalize, LICM)                        |
| Instruction selection / ISel     | TTCIR + TTTCIR passes (CPU-specific lowering)                |
| Machine IR / MachineInstr        | LLVM MLIR dialect                                            |
| MCInst / assembly emission       | LLVM IR -> assembly -> .so                                   |

---

## 2. Compilation Pipeline in Detail

### 2.1 The Full IR Transformation Chain

The CPU backend defines six compilation stages in `compiler.py:add_stages()`:

```
Python AST
    |
    v
  [ttir]    Triton IR (MLIR)          -- target-independent frontend IR
    |
    v
  [ttcir]   Triton CPU IR             -- CPU-specific ops (vector, memref)
    |
    v
  [tttcir]  Target Triton CPU IR      -- arch-specific lowering (RVV, AMX, FMA)
    |
    v
  [llir]    LLVM IR (via MLIR LLVM)   -- standard LLVM IR string
    |
    v
  [asm]     Assembly (.s)             -- target assembly text
    |
    v
  [so]      Shared object (.so)       -- dynamically loadable binary
```

### 2.2 Stage-by-Stage Pass Lists

Each stage applies a specific sequence of MLIR passes. The following lists are
extracted directly from the source code in
`third_party/cpu/backend/compiler.py`.

#### Stage 1: `make_ttir` -- Triton IR Optimization

This stage is shared with GPU backends. It performs target-independent cleanup:

```
passes.common.add_inliner                -- Inline function calls
passes.ttir.add_combine                  -- Algebraic simplifications
passes.common.add_canonicalizer          -- Canonicalize ops
passes.ttir.add_reorder_broadcast        -- Reorder broadcast operations
passes.common.add_cse                    -- Common subexpression elimination
passes.common.add_licm                   -- Loop-invariant code motion
passes.common.add_symbol_dce             -- Dead code elimination
```

Analogy: this is like LLVM's `-O2` target-independent pipeline
(`InstCombine`, `GVN`, `LICM`, `DCE`).

#### Stage 2: `make_ttcir` -- Triton IR to CPU IR

Converts Triton-dialect ops into CPU-specific ops. Each conversion pass handles
a category of Triton operations:

```
cpu.passes.ttcpuir.add_scalarize            -- Scalarize non-vectorizable ops
cpu.passes.ttcpuir.add_convert_memory_ops   -- tl.load/tl.store -> vector xfer
cpu.passes.ttcpuir.add_convert_ptr_ops      -- Pointer arithmetic
cpu.passes.ttcpuir.add_convert_elementwise_ops -- Element-wise ops
cpu.passes.ttcpuir.add_convert_elem_manip_ops  -- Reshape, broadcast, etc.
cpu.passes.ttcpuir.add_convert_dot_op       -- tl.dot -> cpu::DotOp
cpu.passes.ttcpuir.add_convert_histogram_op -- Histogram
cpu.passes.ttcpuir.add_convert_reduction_op -- tl.sum, tl.max -> reduction
cpu.passes.ttcpuir.add_convert_scan_op      -- Scan (prefix sum)
cpu.passes.ttcpuir.add_convert_cf_ops       -- Control flow
cpu.passes.ttcpuir.add_convert_atomic_ops   -- Atomic operations
cpu.passes.ttcpuir.add_convert_debug_ops    -- Debug/assertion ops
passes.common.add_cse
passes.common.add_symbol_dce
passes.common.add_canonicalizer
```

Analogy: this is like LLVM's `SelectionDAGISel` -- it matches high-level IR
patterns to target-specific operation nodes.

#### Stage 3: `make_tttcir` -- Target-Specific CPU IR

This is where architecture-specific specialization happens. The pass selection
is conditioned on the target architecture and feature flags:

```
cpu.passes.ttcpuir.add_triton_cpu_canonicalizer
cpu.passes.ttcpuir.add_optimize_masks

# Microkernel dispatch (optional, for OneDNN/XSMM):
cpu.passes.ttcpuir.add_convert_dot_to_ukernels  (if ukernels requested)

# Architecture-specific dot lowering (mutually exclusive):
cpu.passes.ttcpuir.add_convert_dot_to_amx       (if x86 with amx-tile)
cpu.passes.ttcpuir.add_convert_dot_to_fma        (if x86 with avx512f)
cpu.passes.ttcpuir.add_convert_dot_to_rvv        (if riscv64 with +v)   <-- RISC-V path
cpu.passes.ttcpuir.add_convert_dot_generic       (fallback for any arch)

# Type conversion policies:
cpu.passes.ttcpuir.add_convert_unsupported_ops   (BF16/FP16 promotion)
cpu.passes.ttcpuir.add_decompose_fp_conversions  (BF16/FP8 decomposition)

passes.common.add_cse
passes.common.add_symbol_dce
passes.common.add_canonicalizer
```

For RISC-V specifically, the gate is:

```python
if arch == "riscv64" and "v" in features:
    cpu.passes.ttcpuir.add_convert_dot_to_rvv(pm)
```

The `add_convert_dot_generic` pass always runs as a fallback to catch any
`cpu::DotOp` that the architecture-specific pass did not handle (e.g., integer
dot products).

#### Stage 4: `make_llir` -- MLIR to LLVM IR

This is the core lowering from MLIR dialects to LLVM IR. It has two sub-phases:

**Sub-phase A: MLIR LLVM Dialect Lowering**

```
cpu.passes.ttcpuir.add_lower_vector_multi_dim   -- Flatten multi-dim vectors
cpu.passes.ttcpuir.add_expand_strided_metadata   -- Expand memref metadata
cpu.passes.ttcpuir.add_vector_to_scf             -- Vectorized ops -> SCF loops
cpu.passes.ttcpuir.add_lower_affine              -- Affine -> standard ops
passes.convert.add_scf_to_cf                     -- SCF -> control flow
passes.convert.add_index_to_llvmir               -- index type -> i64

# Triton-specific -> LLVM conversions:
cpu.passes.ttcpuir.add_func_op_to_llvmir         -- tt.func -> llvm.func (+6 args)
cpu.passes.ttcpuir.add_program_id_to_llvmir      -- tt.get_program_id -> arg read
cpu.passes.ttcpuir.add_memory_op_to_llvmir        -- tt.load/tt.store -> llvm.load/store
cpu.passes.ttcpuir.add_atomic_ops_to_llvmir
cpu.passes.ttcpuir.add_debug_ops_to_llvmir

# Math library dispatch:
cpu.passes.ttcpuir.add_math_to_vec_lib           -- math.exp -> Sleef_expf4_u10 (or rvvm1)
passes.convert.add_math_to_llvmir                -- remaining math -> llvm intrinsics
cpu.passes.ttcpuir.add_math_to_libm              -- fallback -> libm calls

# Final LLVM dialect conversion:
cpu.passes.ttcpuir.add_vector_to_llvmir           -- vector dialect -> LLVM vectors
cpu.passes.ttcpuir.add_memref_to_llvmir           -- memref -> LLVM struct
passes.convert.add_reconcile_unrealized           -- Remove unrealized casts
passes.convert.add_arith_to_llvmir                -- arith -> LLVM arith
cpu.passes.ttcpuir.add_func_to_llvmir             -- func -> llvm.func
cpu.passes.ttcpuir.add_ub_to_llvmir               -- UB dialect -> LLVM
passes.common.add_canonicalizer
passes.common.add_cse
passes.common.add_symbol_dce
passes.llvmir.add_di_scope                        -- Debug info (if enabled)
```

**Sub-phase B: MLIR-to-LLVM Module and Optimization**

After all MLIR passes, the module is translated to a native LLVM `Module`:

```python
llvm.init_targets()
context = llvm.context()
llvm_mod = llvm.to_module(mod, context)

# For cross-compilation:
llvm.set_target(llvm_mod, target_triple, target_cpu, target_features)
llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3,
                     target_cpu, target_features, ...)

# For native compilation:
llvm.set_host_target(llvm_mod)
llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3)
```

This is LLVM's standard `PassManager` at `-O3`, running instruction selection,
register allocation, instruction scheduling, etc. For RISC-V, this is where
`vector.fma` operations become `vfmacc.vf` instructions, where `vsetvli` is
inserted, and where register allocation over `v0`-`v31` happens.

#### Stage 5: `make_asm` -- LLVM IR to Assembly

Translates the optimized LLVM IR string into target assembly:

```python
# Cross-compilation path:
llvm.translate_to_asm(src, target_triple, target_cpu, target_features,
                      [], enable_fp_fusion, False, enable_fast_math)

# Native path:
llvm.translate_to_host_asm(src, enable_fp_fusion, enable_fast_math)
```

This is essentially `llc` -- LLVM's static compiler.

#### Stage 6: `make_so` -- Assembly to Shared Object

Writes the assembly to a temporary `.s` file, then invokes a C compiler to
produce a shared library:

- **Native path**: uses the host `cc` (via `triton.runtime.build._build`),
  linking against `-lm`, `-lTritonCPURuntime`, `-lsleef`.
- **Cross-compilation path**: invokes `_cross_build()`, which finds a
  cross-compiler (e.g., `riscv64-linux-gnu-gcc`), computes the `-march` string,
  and assembles+links the `.s` file into a RISC-V ELF `.so`.

### 2.3 Pipeline Comparison with LLVM Backend Flow

```
LLVM Backend:              Triton CPU Backend:
-----------                ------------------
C/C++ source               Python @triton.jit kernel
    |                          |
Clang Frontend             Triton Frontend
    |                          |
LLVM IR                    TTIR  (MLIR, target-independent)
    |                          |
Opt Passes                 TTCIR (MLIR, CPU-generic ops)
    |                          |
SelectionDAG / ISel        TTTCIR (MLIR, RVV/AMX/FMA-specific)
    |                          |
MachineInstr               LLVM MLIR Dialect
    |                          |
MCInst                     LLVM IR (string)
    |                          |
AsmPrinter                 llvm.translate_to_asm
    |                          |
.o / .so                   riscv64-linux-gnu-gcc -shared -> .so
```

---

## 3. Triton IR to LLVM IR Mapping

This section maps common Triton language constructs to their final LLVM IR
forms, showing how each concept is lowered through the pipeline.

### 3.1 `tl.load` / `tl.store` -- Masked Vector Memory Access

A Triton load with a mask:

```python
x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
```

is lowered through:

1. **TTIR**: `tt.load %ptr, %mask, %other`
2. **TTCIR**: `cpu.convert_memory_ops` -> `vector.maskedload` or
   `vector.transfer_read` with a mask
3. **LLVM MLIR**: `llvm.masked.load` intrinsic
4. **LLVM IR**: `@llvm.masked.load.v32f32(ptr %base, i32 align, <32 x i1> %mask, <32 x float> %passthru)`

In the `MemoryOpToLLVM.cpp` pass, `triton::LoadOp` is directly converted to
`LLVM::LoadOp` for scalar cases. For the vector case, the conversion from
`vector.transfer_read` to `llvm.masked.load` happens through MLIR's standard
`VectorToLLVM` conversion.

Similarly, `tl.store` with a mask becomes `@llvm.masked.store`.

### 3.2 `tl.dot` -- Matrix Multiply-Accumulate

A Triton dot product:

```python
acc += tl.dot(a, b)  # a: [M,K], b: [K,N], acc: [M,N]
```

is lowered through:

1. **TTIR**: `tt.dot %a, %b, %acc`
2. **TTCIR**: `cpu.dot %a, %b, %acc` (via `add_convert_dot_op`)
3. **TTTCIR (RVV path)**: `ConvertDotToRVV` decomposes the 2D dot into:
   - For each row `m` in `[0, M)`:
     - For each reduction index `k` in `[0, K)`:
       - Extract scalar `lhs[m, k]`
       - Broadcast it to a vector: `vector.broadcast`
       - Extract row `rhs[k, :]` as a 1D vector
       - `vector.fma(broadcast(lhs_scalar), rhs_row, acc_row[m])`
     - Insert the accumulated row back
4. **LLVM MLIR**: `vector.fma` -> `llvm.fma`
5. **LLVM IR (after LLVM opt)**: `vfmacc.vf` (fused multiply-accumulate,
   vector-scalar)

The key insight from `ConvertDotToRVV.cpp` is that it only handles **f32 and
f64** element types:

```cpp
bool isSupportedRvvFloat(Type ty) {
    return ty.isF32() || ty.isF64();
}
```

Integer dot products (e.g., i8 matmul) are not handled by the RVV pass and fall
through to `add_convert_dot_generic`, which generates scalar nested loops.

### 3.3 `tl.program_id` -- Grid Position

```python
pid = tl.program_id(0)
```

is lowered through:

1. **TTIR**: `tt.get_program_id {axis = 0}`
2. **FuncOpToLLVM**: The `amendProgramIdArgs` method appends **six extra i32
   arguments** to the kernel function signature:

   ```
   original_args..., pid0, pid1, pid2, gridX, gridY, gridZ
   ```

   The types are `i32, i32, i32, ui32, ui32, ui32` -- the first three are
   signed (program IDs), the last three are unsigned (grid dimensions).

3. **GetProgramIdOpToLLVM**: Replaces `tt.get_program_id(axis)` with a direct
   reference to the function argument:

   ```cpp
   // From Utility.cpp:
   Value getProgramId(FunctionOpInterface funcOp, int axis) {
       auto args = funcOp.getArguments();
       auto argIdx = args.size() - 6 + axis;  // last 6 args
       return args[argIdx];
   }
   ```

So for a kernel `void kernel(float* x, float* y, float* out, int n)`, the final
compiled function signature becomes:

```c
void kernel(float* x, float* y, float* out, int n,
            int32_t pid0, int32_t pid1, int32_t pid2,
            uint32_t gridX, uint32_t gridY, uint32_t gridZ);
```

### 3.4 `tl.arange` -- Vector Constants

```python
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
```

`tl.arange(0, N)` generates a constant vector `<0, 1, 2, ..., N-1>`. In LLVM
IR, this becomes either a constant vector literal or a `stepvector` intrinsic,
depending on whether the vector length is known at compile time.

### 3.5 `tl.exp` / `tl.sin` -- Math Functions

Triton math functions follow a three-tier dispatch strategy:

1. **`add_math_to_vec_lib`**: If a vectorized math library is available
   (SLEEF or libmvec), replace `math.exp`, `math.sin`, etc. with calls to
   the library's vectorized entry points.
2. **`add_math_to_llvmir`**: Lower remaining `math` dialect ops to LLVM
   intrinsics (e.g., `@llvm.exp.f32`).
3. **`add_math_to_libm`**: Final fallback -- replace remaining math ops
   with scalar `libm` calls (`expf`, `sinf`, etc.).

For RISC-V with `+v`, the dispatch goes through SLEEF RVVM1 names (detailed in
Section 4.2).

### 3.6 Reduction Ops -- `tl.sum`, `tl.max`

```python
row_max = tl.max(row, axis=0)
total = tl.sum(row, axis=0)
```

These are lowered by `add_convert_reduction_op` in the TTCIR stage to MLIR
`vector.reduction` operations, which eventually become LLVM vector reduction
intrinsics:

- `tl.sum` -> `vector.reduction<add>` -> `@llvm.vector.reduce.fadd`
- `tl.max` -> `vector.reduction<maxf>` -> `@llvm.vector.reduce.fmax`

On RISC-V with RVV, these lower to sequences of `vfredusum.vs` (ordered
reduction) or `vfredmax.vs` instructions.

---

## 4. RISC-V Target Specialization

### 4.1 ConvertDotToRVV Pass

**Source**: `third_party/cpu/lib/TritonCPUTransforms/ConvertDotOp/ConvertDotToRVV.cpp`

This pass converts `cpu::DotOp` (a 2D matrix multiply) into a sequence of 1D
vector FMA operations that LLVM's RISC-V backend can map to RVV instructions.

#### Candidate Selection

The pass walks the module looking for `cpu::DotOp` operations that satisfy:

1. All operands are rank-2 (2D matrices).
2. All element types are `f32` or `f64` (no integer, no half-precision).

```cpp
bool isSupportedRvvFloat(Type ty) {
    return ty.isF32() || ty.isF64();
}
```

Operations that fail these checks are skipped and will be handled by
`ConvertDotGeneric` instead.

#### Conversion Algorithm

For a dot product `C[M,N] += A[M,K] * B[K,N]`:

```
for m in 0..M:
    acc_row[m] = extract(C, [m])          // 1D vector of length N
for m in 0..M:
    for k in 0..K:
        lhs_scalar = extract(A, [m, k])   // scalar
        lhs_splat  = broadcast(lhs_scalar) // splat to vector<N x f32>
        rhs_row    = extract(B, [k])      // 1D vector of length N
        acc_row[m] = fma(lhs_splat, rhs_row, acc_row[m])
for m in 0..M:
    C = insert(acc_row[m], C, [m])
```

The `vector.fma` is the critical operation. LLVM's RISC-V backend recognizes
this pattern and emits `vfmacc.vf` (fused multiply-accumulate, vector-float,
where the scalar `lhs_scalar` becomes the `f` operand) or `vfmacc.vv` if the
broadcast is folded.

#### Loop-Carried Accumulator Optimization

The pass checks `isLoopCarriedAcc(op.getC())` to determine if the accumulator
is fed back through a loop. When this is the case, the accumulator rows can
be kept in vector registers across iterations, avoiding redundant loads and
stores to the stack.

#### What the Output Looks Like in Assembly

After LLVM's optimization and code generation, the FMA loop typically produces:

```asm
.LBB0_4:                            # inner loop body
    vsetvli  zero, a4, e32, m1, ta, ma
    vle32.v  v8, (a5)               # load rhs_row
    flw      ft0, 0(a3)             # load lhs_scalar
    vfmacc.vf v9, ft0, v8           # acc += lhs_scalar * rhs_row
    addi     a3, a3, 4
    addi     a5, a5, ...
    bne      a6, a3, .LBB0_4
```

### 4.2 SLEEF RVVM1 Math Library Integration

**Source**: `third_party/cpu/lib/TritonCPUToLLVM/MathToVecLib.cpp`

For vectorized math functions on RISC-V, the backend uses SLEEF (SIMD Library
for Evaluating Elementary Functions) compiled for the RVVM1 vector length
agnostic mode.

#### Name Generation

The `SleefNameGenerator` class produces function names. For RVV, when
`useRvvm1 = true`, it generates names like:

```
Sleef_sinf x _u10 rvvm1
  |    |  |  |     |
  |    |  |  |     +--- RVVM1 suffix (vector-length-agnostic, LMUL=1)
  |    |  |  +--------- ULP accuracy bound (_u10 = 1.0 ULP)
  |    |  +------------ "x" separator
  |    +--------------- "f" for f32 (or "d" for f64)
  +-------------------- function base name
```

The complete list of SLEEF functions dispatched for RVV (from
`populateSleefRvvPatterns()`):

| MLIR Op           | SLEEF Symbol (f32)            |
| ----------------- | ----------------------------- |
| `math.sin`        | `Sleef_sinfx_u10rvvm1`        |
| `math.cos`        | `Sleef_cosfx_u10rvvm1`        |
| `math.exp`        | `Sleef_expfx_u10rvvm1`        |
| `math.exp2`       | `Sleef_exp2fx_u10rvvm1`       |
| `math.log`        | `Sleef_logfx_u10rvvm1`        |
| `math.log2`       | `Sleef_log2fx_u10rvvm1`       |
| `math.log10`      | `Sleef_log10fx_u10rvvm1`      |
| `math.tanh`       | `Sleef_tanhfx_u10rvvm1`       |
| `math.pow`        | `Sleef_powfx_u10rvvm1`        |
| `math.erf`        | `Sleef_erffx_u10rvvm1`        |
| `math.sqrt`       | `Sleef_sqrtfx_u05rvvm1`       |
| `math.ceil`       | `Sleef_ceilfx_u00rvvm1`       |
| `math.floor`      | `Sleef_floorfx_u00rvvm1`      |
| `math.fma`        | `Sleef_fmafx_u00rvvm1`        |
| ... (26 total)    | ...                           |

#### Vector Decomposition

Before dispatching to SLEEF, the `DecomposeToNativeVecs` pattern splits
multi-dimensional or oversized vectors into 1D vectors that fit the native
vector size. For RVV, `vec_size_in_bits` is set to 128 (the minimum guaranteed
vector length). The RVVM1 functions use `vsetvli` internally, so they handle
actual hardware vector lengths at runtime.

The `PadSmallVecsForSleef` pattern pads vectors with fewer than 4 elements up
to 4 elements, because SLEEF does not provide implementations for 2-element
vectors.

#### Availability Gate

SLEEF dispatch is gated by `_riscv_sleef_available()` in `compiler.py`, which
checks:

1. The target has `+v` in its features.
2. `TRITON_CPU_RISCV64_SLEEF_DIR` environment variable points to a directory
   containing `libsleef.a`.
3. The archive contains the four required RVVM1 symbols:
   `Sleef_sinfx_u10rvvm1`, `Sleef_cosfx_u10rvvm1`, `Sleef_expfx_u10rvvm1`,
   `Sleef_logfx_u10rvvm1`.
4. The archive is a RISC-V ELF (checked via `readelf -h`), rejecting
   mixed-architecture archives.

If any check fails, SLEEF is silently skipped and math functions fall back to
LLVM intrinsics and then scalar `libm`.

### 4.3 BF16/FP16 Conditional Compilation Policies

The backend implements architecture-aware type promotion policies in
`_bf16_conversion_policy()` and `_fp16_math_promotion_policy()`:

#### BF16

```python
def _bf16_conversion_policy(arch, features):
    if arch == "riscv64":
        has_hw_bf16 = bool(_RISCV_BF16_FEATURES & feature_set)
        return not has_hw_bf16, not has_hw_bf16
```

- `_RISCV_BF16_FEATURES = frozenset({"zfbfmin"})`
- Without `+zfbfmin`: BF16 values are promoted to FP32 for computation, and
  BF16 conversions are decomposed into shift operations. The generated assembly
  uses integer shift instructions to convert between BF16 and FP32.
- With `+zfbfmin`: Hardware `fcvt.s.bf16` / `fcvt.bf16.s` instructions are
  used.

#### FP16

```python
def _fp16_math_promotion_policy(arch, features):
    if arch == "riscv64":
        return "zfh" not in feature_set
```

- `_RISCV_FP16_FEATURES = frozenset({"zfh"})`
- Without `+zfh`: FP16 math is promoted to FP32.
- With `+zfh`: Native `fadd.h`, `fmul.h` instructions are generated.

### 4.4 Feature-to-March Mapping

The `_riscv_features_to_march()` function converts Triton's feature string
(e.g., `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin`) into a GCC `-march` string:

```python
def _riscv_features_to_march(features):
    march = "rv64gc"         # base: rv64imafdc
    if "v" in feature_set:
        march += "v"         # rv64gcv
    ordered_extensions = [ext for ext in _RISCV_GCC_EXTENSION_ORDER
                          if ext in feature_set]
    # _RISCV_GCC_EXTENSION_ORDER = ("zfh", "zfbfmin", "zvfh", "zvfhmin")
    if ordered_extensions:
        march += "_" + "_".join(ordered_extensions)
    return march
```

Examples:

| Feature String                          | `-march` Output              |
| --------------------------------------- | ---------------------------- |
| `+m,+a,+f,+d,+c`                       | `rv64gc`                     |
| `+m,+a,+f,+d,+c,+v`                    | `rv64gcv`                    |
| `+m,+a,+f,+d,+c,+v,+zfh`              | `rv64gcv_zfh`                |
| `+m,+a,+f,+d,+c,+zfbfmin`             | `rv64gc_zfbfmin`             |
| `+m,+a,+f,+d,+c,+v,+zfh,+zvfh`       | `rv64gcv_zfh_zvfh`           |

Extension dependency validation is enforced:

```python
_RISCV_EXTENSION_DEPS = {
    "zvfh": {"v", "zfh"},    # zvfh requires both v and zfh
    "zvfhmin": {"v"},         # zvfhmin requires v
}
```

### 4.5 Cross-Compilation Flow

The `_cross_build()` function in `compiler.py` handles cross-compilation for
RISC-V:

```
1. Find cross compiler:
   - Check TRITON_CPU_RISCV64_CC environment variable
   - Try riscv64-linux-gnu-gcc, riscv64-unknown-linux-gnu-gcc

2. Compute -march from target_features:
   e.g., "+m,+a,+f,+d,+c,+v" -> "-march=rv64gcv"

3. Build cc command:
   riscv64-linux-gnu-gcc kernel.s -O3 -shared -fPIC -Wno-psabi \
       -o kernel.so \
       -march=rv64gcv -mabi=lp64d \
       [--sysroot=...] \
       -lm \
       [-L<sleef_dir> -lsleef]         # if SLEEF available
       [-L<runtime_dir> -lTritonCPURuntime -Wl,-rpath,<runtime_dir>]
       [-fopenmp]                       # unless TRITON_DISABLE_OPENMP

4. Validate output ELF:
   - Check ELF magic (0x7f 'E' 'L' 'F')
   - Check EI_CLASS = 2 (64-bit)
   - Check EI_DATA = 1 (little-endian)
   - Check e_machine = 243 (RISC-V)
   - Cross-validate with readelf -h
```

Environment variables controlling cross-compilation:

| Variable                              | Purpose                                |
| ------------------------------------- | -------------------------------------- |
| `TRITON_CPU_RISCV64_CC`              | Cross compiler path                    |
| `TRITON_CPU_RISCV64_SYSROOT`         | Sysroot for cross compilation          |
| `TRITON_CPU_RISCV64_RUNTIME_DIR`     | Directory containing libTritonCPURuntime.so |
| `TRITON_CPU_RISCV64_SLEEF_DIR`       | Directory containing libsleef.a        |
| `TRITON_CPU_RISCV64_QEMU`            | Path to qemu-riscv64 binary            |
| `TRITON_DISABLE_OPENMP`              | If set, omit -fopenmp                  |

---

## 5. Kernel Runtime Execution Model

### 5.1 Grid to OpenMP Thread Mapping

The runtime maps Triton's 3D grid to OpenMP parallel threads. The implementation
is in the generated C++ launcher code (`driver.py:make_launcher`).

The `run_omp_kernels` function:

```cpp
static void run_omp_kernels(uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                            int num_threads, kernel_ptr_t kernel_ptr,
                            <user args...>) {
    size_t N = gridX * gridY * gridZ;

    // Fast path: single grid cell
    if (N == 1) {
        (*kernel_ptr)(<args>, 0, 0, 0, 1, 1, 1);
        return;
    }

    auto all_grids = get_all_grids(gridX, gridY, gridZ);

    // Linearize the 3D grid into a 1D iteration space
    #pragma omp parallel for schedule(static) num_threads(max_threads)
    for (size_t i = 0; i < N; ++i) {
        const auto [x, y, z] = all_grids[i];
        (*kernel_ptr)(<args>, x, y, z, gridX, gridY, gridZ);
    }
}
```

The 3D grid `(gridX, gridY, gridZ)` is linearized in Z-Y-X order (Z outer,
X inner) by `get_all_grids()`. Each iteration invokes the kernel with:
- The user's runtime arguments (pointers, scalars)
- The 6 fixed positional arguments: `pid0, pid1, pid2, gridX, gridY, gridZ`

The `schedule(static)` clause distributes iterations evenly across threads.
This means each OpenMP thread processes an equal-sized chunk of grid cells.

### 5.2 Kernel Function ABI

The compiled kernel has the following ABI:

```c
void kernel_name(
    // User-visible runtime arguments (pointers, scalars):
    <arg0_type> arg0,   // e.g., float* x_ptr
    <arg1_type> arg1,   // e.g., float* y_ptr
    ...
    <argN_type> argN,   // e.g., int32_t n_elements

    // Fixed positional arguments (appended by FuncOpToLLVM):
    int32_t  pid0,      // program_id(0)
    int32_t  pid1,      // program_id(1)
    int32_t  pid2,      // program_id(2)
    uint32_t gridX,     // num_programs(0)
    uint32_t gridY,     // num_programs(1)
    uint32_t gridZ      // num_programs(2)
);
```

Important: **`constexpr` parameters are eliminated at compile time.** They are
specialized during Triton compilation and do not appear in the runtime function
signature. For example, `BLOCK_SIZE: tl.constexpr` with value `32` is baked into
the generated code as a constant. The host-side launcher filters out constexpr
indices:

```python
kernel_fn_args = [i for i, ty in signature.items()
                  if i not in constants and ty != "constexpr"]
```

The kernel function pointer type is declared as:

```cpp
using kernel_ptr_t = void(*)(<runtime_arg_types>, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t);
```

### 5.3 Dynamic Loading via dlopen/dlsym

The `CPUUtils.load_binary()` method in `driver.py` loads compiled kernels:

```python
def load_binary(self, name, kernel, shared_mem, device):
    # Validate ELF machine type matches host
    machine = _elf_machine(kernel)
    host_machine = _host_elf_machine()
    if machine != host_machine:
        raise RuntimeError("Cannot load <arch> ELF on <host>")

    # Write .so bytes to a temp file and dlopen it
    with tempfile.NamedTemporaryFile(suffix=".so") as f:
        f.write(kernel)
        f.flush()
        lib = ctypes.cdll.LoadLibrary(f.name)
        fn_ptr = getattr(lib, name)
        return (lib, fn_ptr, 0, 0, 0)
```

For cross-compiled RISC-V kernels, `load_binary` raises an error if the host
is not RISC-V, directing the user to use QEMU for emulated execution.

### 5.4 Launcher Architecture

The launcher is a CPython C extension module generated at runtime by
`make_launcher()`. It:

1. Parses Python arguments from `PyArg_ParseTuple` (grid dims, kernel pointer,
   metadata, hooks, user args).
2. Resolves pointer arguments via `getPointer()` (supports raw integers and
   objects with `.data_ptr()` method, e.g., PyTorch tensors).
3. Calls `run_omp_kernels()` with the appropriate arguments.

This C extension is compiled once per unique kernel signature and cached.

---

## 6. QEMU Verification System

**Source**: `third_party/cpu/backend/qemu_runner.py`

### 6.1 qemu-user vs qemu-system

The Triton CPU backend uses **qemu-user** mode (specifically `qemu-riscv64`),
not qemu-system. The differences:

| Feature          | qemu-user                              | qemu-system                         |
| ---------------- | -------------------------------------- | ----------------------------------- |
| Boot             | Runs a single Linux binary             | Boots entire OS                     |
| Sysroot          | Uses `-L` to provide library paths     | Requires full rootfs image          |
| Performance      | Fast (no kernel emulation)             | Slow (full machine emulation)       |
| Use case         | Run cross-compiled binaries on host    | Test full system boot               |
| RVV support      | `-cpu max` enables all extensions      | Requires machine model              |

The `QemuRunner._run_qemu()` method constructs the qemu command:

```python
qemu_cmd = [self.qemu]          # "qemu-riscv64"
if self._needs_cpu_max():
    qemu_cmd += ["-cpu", "max"]  # Enable RVV if target has +v
qemu_cmd += ["-L", sysroot]     # Sysroot for dynamic linker
qemu_cmd += ["-E", f"LD_LIBRARY_PATH={lib_paths}"]  # Library search paths
qemu_cmd += [binary] + args     # The driver binary + arguments
```

### 6.2 QemuRunner C Driver Template Architecture

The `QemuRunner` class contains **embedded C driver templates** as raw strings.
Each driver is a minimal standalone C program that:

1. `dlopen()`s the cross-compiled Triton kernel `.so`
2. `dlsym()`s the kernel function by name
3. Reads input data from a binary file
4. Invokes the kernel with the correct ABI (including the 6 trailing arguments)
5. Writes output data to a binary file

The general pattern is:

```c
int main(int argc, char **argv) {
    // 1. Parse arguments: .so path, kernel name, input/output files, dims
    // 2. dlopen the kernel .so
    void *lib = dlopen(so_path, RTLD_NOW);

    // 3. dlsym the kernel function
    typedef void (*kernel_fn_t)(<params>, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t);
    kernel_fn_t kernel = (kernel_fn_t)dlsym(lib, kernel_name);

    // 4. Read inputs from binary file
    // 5. Compute grid dimensions
    unsigned gridX = (n + block_size - 1) / block_size;

    // 6. Invoke kernel for each grid cell
    for (unsigned pid = 0; pid < gridX; pid++) {
        kernel(x, y, out, n, pid, 0, 0, gridX, 1, 1);
    }

    // 7. Write outputs to binary file
    // 8. Cleanup: free, dlclose
}
```

Available driver templates:

| Driver Template           | Purpose                          | OpenMP |
| ------------------------- | -------------------------------- | ------ |
| `_VECTOR_ADD_DRIVER`      | Element-wise add (f32)           | No     |
| `_VECTOR_ADD_OMP_DRIVER`  | Element-wise add with OMP        | Yes    |
| `_BF16_DRIVER`            | BF16 element-wise add            | No     |
| `_FP16_DRIVER`            | FP16 element-wise add            | No     |
| `_MATMUL_DRIVER`          | 2D matmul (f32, 2D grid)         | No     |
| `_SOFTMAX_DRIVER`         | Row-wise softmax                 | No     |
| `_SOFTMAX_OMP_DRIVER`     | Row-wise softmax with OMP        | Yes    |
| `_LAYERNORM_DRIVER`       | Layer normalization forward       | No     |
| `_LAYERNORM_OMP_DRIVER`   | Layer normalization with OMP     | Yes    |
| `_MLP_DRIVER`             | Multi-kernel MLP (matmul+GELU+matmul) | No |

### 6.3 Model Fragment Test Layered Design

The test suite in `python/test/unit/cpu/riscv64/test_triton_pipeline.py` is
organized in layers of increasing complexity, each building on the previous:

#### Layer 1: Elementwise Operators

- `vector_add_kernel`: Tests `tl.load`, `tl.store`, `tl.arange`, masking
- Tests: cross-compile ELF validation, QEMU execution, alignment, RVV
  instruction verification, BF16/FP16 type dispatch

#### Layer 2: Reductions and Math

- `softmax_kernel`: Tests `tl.max`, `tl.sum`, `tl.exp`, `tl.where`, masking
- `math_kernel`: Tests individual math functions (sin, cos, exp, log)
- Tests: SLEEF dispatch verification, libm fallback, numerical correctness,
  edge cases (all -inf input)

#### Layer 3: Matrix Operations

- `matmul_kernel`: Tests `tl.dot`, 2D grid, multi-dimensional program_id
- Tests: RVV FMA instruction verification, integer dot rejection, correctness

#### Layer 4: Compositions

- `layernorm_fwd_kernel`: Tests loops, multiple reductions, mixed ops
- MLP pipeline: Tests chaining matmul + GELU + matmul (3 separate kernels)
- Tests: multi-kernel dlopen, cross-kernel data flow, dimension validation

#### Cross-Cutting Concerns (tested at each layer)

- **Baseline vs RVV**: Verify baseline (rv64gc) has no RVV instructions; RVV
  (rv64gcv) has expected instructions
- **OMP parallelism**: Verify bitwise equality between single-thread and
  multi-thread execution
- **SLEEF presence/absence**: Verify correct dispatch with and without SLEEF
- **Negative tests**: Invalid .so, wrong symbol names, dimension mismatches,
  missing tools

---

## 7. Code Navigation Guide

### 7.1 Key File Paths and Responsibilities

```
third_party/cpu/backend/
    compiler.py              -- Full compilation pipeline, all 6 stages
                                Target feature validation, march mapping,
                                cross-compilation logic, SLEEF availability
    driver.py                -- Kernel launcher (CPython C extension),
                                run_omp_kernels template, dlopen loading,
                                type mapping, CPUDriver/CPULauncher
    qemu_runner.py           -- QEMU test infrastructure, C driver templates,
                                QemuRunner class

third_party/cpu/lib/TritonCPUTransforms/
    ConvertDotOp/
        ConvertDotToRVV.cpp  -- RVV dot product lowering (f32/f64 -> FMA)
        ConvertDotToFMA.cpp  -- x86 AVX512 dot product lowering
        ConvertDotToAMX.cpp  -- x86 AMX tile dot product lowering
        ConvertDotGeneric.cpp -- Fallback scalar nested loop
        ConvertDotCommon.cpp -- Shared utilities (MemBuffer, loop analysis)
        ConvertDotCommon.h   -- Common types and declarations
        ConvertDotOpToUkernelOps.cpp -- OneDNN/XSMM microkernel dispatch

third_party/cpu/lib/TritonCPUToLLVM/
    FuncOpToLLVM.cpp         -- tt.func -> llvm.func, appends 6 pid/grid args
    GetProgramIdOpToLLVM.cpp -- tt.get_program_id -> function arg reference
    MemoryOpToLLVM.cpp       -- tt.load/tt.store -> llvm.load/llvm.store
    MathToVecLib.cpp         -- Math ops -> SLEEF/libmvec vectorized calls
    AtomicOpsToLLVM.cpp      -- Atomic operations
    DebugOpsToLLVM.cpp       -- Debug/assertion ops
    Utility.cpp / Utility.h  -- getProgramId(), getNumPrograms() helpers
    TypeConverter.cpp        -- Triton type <-> LLVM type conversion
    LowerMultiReduction.cpp  -- Multi-dimensional reduction lowering

third_party/cpu/include/TritonCPUTransforms/
    Passes.h / Passes.td     -- Pass declarations and tablegen definitions

third_party/cpu/include/TritonCPUToLLVM/
    Passes.h / Passes.td     -- Pass declarations and tablegen definitions

python/test/unit/cpu/riscv64/
    test_triton_pipeline.py  -- Comprehensive RISC-V test suite
```

### 7.2 Adding Support for a New RISC-V Extension

To add support for a new extension (e.g., `Zvfbfwma` for BF16 widening FMA):

1. **Register the extension in `compiler.py`**:

   Add to `_RISCV_SUPPORTED_EXTENSION_FEATURES`:
   ```python
   _RISCV_SUPPORTED_EXTENSION_FEATURES = frozenset({
       "v", "zfh", "zfbfmin", "zvfh", "zvfhmin",
       "zvfbfwma"  # <-- new
   })
   ```

   Add dependency rules to `_RISCV_EXTENSION_DEPS` if needed:
   ```python
   _RISCV_EXTENSION_DEPS = {
       ...
       "zvfbfwma": {"v", "zfbfmin"},  # <-- new
   }
   ```

   Add to `_RISCV_GCC_EXTENSION_ORDER` in the correct alphabetical position:
   ```python
   _RISCV_GCC_EXTENSION_ORDER = ("zfh", "zfbfmin", "zvfbfwma", "zvfh", "zvfhmin")
   ```

2. **Add a conditional pass in `make_tttcir()`** (if the extension affects
   code generation patterns):

   ```python
   if arch == "riscv64" and "zvfbfwma" in features:
       cpu.passes.ttcpuir.add_convert_dot_to_bf16_rvv(pm)
   ```

3. **Implement the MLIR pass** in a new file under
   `third_party/cpu/lib/TritonCPUTransforms/`:

   Follow the pattern of `ConvertDotToRVV.cpp` -- define a candidate struct,
   a validation function, a conversion function, and register the pass.

4. **Update the type conversion policies** (if applicable):

   Modify `_bf16_conversion_policy()` or `_fp16_math_promotion_policy()`.

5. **Add tests in `test_triton_pipeline.py`**:
   - Instruction presence/absence tests
   - QEMU correctness tests
   - Feature gating tests

### 7.3 Adding a New Test

Follow the existing pattern in `test_triton_pipeline.py`:

1. **Define the kernel**:

   ```python
   @triton.jit
   def my_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
       pid = tl.program_id(0)
       offs = pid * BLOCK + tl.arange(0, BLOCK)
       mask = offs < n
       x = tl.load(x_ptr + offs, mask=mask)
       tl.store(out_ptr + offs, my_op(x), mask=mask)
   ```

2. **Write a compile helper**:

   ```python
   def _compile_my_kernel(monkeypatch, tmp_path, features=None, block_size=32):
       monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
       monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
       monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
       src = triton.compiler.ASTSource(
           fn=my_kernel,
           signature={...},
           constexprs={"BLOCK": block_size},
       )
       opts = {"target_features": features} if features else {}
       return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0),
                             options=opts)
   ```

3. **Add a C driver template** (if the kernel has a new signature) to
   `qemu_runner.py`, or use an existing one if the signature matches.

4. **Add a `run_*` method to `QemuRunner`** that:
   - Writes the kernel `.so` to a temp directory
   - Compiles the C driver with `_compile_driver()`
   - Prepares input data as numpy arrays, writes to binary files
   - Calls `_run_qemu()` with the driver binary and arguments
   - Reads output from the binary file and returns numpy arrays

5. **Write test functions** covering:
   - **Assembly verification**: Check for expected instructions in `compiled.asm["asm"]`
   - **QEMU correctness**: Compare output against numpy reference
   - **Baseline vs RVV**: Ensure baseline has no RVV, RVV has expected ops
   - **OMP parallelism**: Test with multiple thread counts
   - **Edge cases**: Empty input, boundary conditions

---

## Appendix: Quick Reference

### Compilation Command for RISC-V

```bash
# Set environment
export TRITON_CPU_RISCV64_CC=riscv64-linux-gnu-gcc
export TRITON_CPU_RISCV64_SYSROOT=/usr/riscv64-linux-gnu
export TRITON_CPU_RISCV64_SLEEF_DIR=/path/to/sleef/lib
export TRITON_CPU_RISCV64_RUNTIME_DIR=/path/to/triton/runtime

# Compile from Python
import triton
from triton.backends.compiler import GPUTarget

src = triton.compiler.ASTSource(fn=my_kernel, signature={...}, constexprs={...})
compiled = triton.compile(src, target=GPUTarget("cpu", "riscv64", 0),
                          options={"target_features": "+m,+a,+f,+d,+c,+v"})

# Access intermediate representations
compiled.asm["ttir"]    # Triton IR (MLIR text)
compiled.asm["ttcir"]   # Triton CPU IR
compiled.asm["tttcir"]  # Target-specific CPU IR
compiled.asm["llir"]    # LLVM IR (text)
compiled.asm["asm"]     # Assembly (text)
compiled.asm["so"]      # Shared object (bytes)
```

### Running Under QEMU

```python
from triton.backends.cpu.qemu_runner import QemuRunner

runner = QemuRunner(target_features="+m,+a,+f,+d,+c,+v")
out, expected = runner.run_vector_add(
    compiled.asm["so"],
    compiled.metadata.name,
    n=1024, block_size=32
)
```

### Cache Key Composition

The compiled kernel cache key includes all environment variables that affect
cross-compilation output, ensuring that changes to the cross-compiler, sysroot,
SLEEF library, or OpenMP settings invalidate the cache:

```python
for env_name in ("TRITON_CPU_RISCV64_CC",
                 "TRITON_CPU_RISCV64_SYSROOT",
                 "TRITON_CPU_RISCV64_RUNTIME_DIR",
                 "TRITON_CPU_RISCV64_SLEEF_DIR",
                 "TRITON_CPU_RISCV64_QEMU",
                 "TRITON_DISABLE_OPENMP"):
    hash_dict[f"_env_{env_name}"] = os.environ.get(env_name, "")
```

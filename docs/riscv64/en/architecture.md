# Triton CPU Backend RISC-V 64 Architecture

> Target audience: engineers with LLVM backend development experience (familiar with LLVM IR, SelectionDAG, instruction selection, register allocation), knowledge of GCC/Clang cross-compilation toolchains and RISC-V ISA/RVV vector extension basics, with a high-level understanding of MLIR concepts, but unfamiliar with Triton.

---

## 1. What is Triton?

### 1.1 Triton's Relationship to CUDA

Triton is an open-source programming language and compiler developed by OpenAI, designed for writing high-performance parallel compute kernels. Its relationship with CUDA is analogous to "a higher-level DSL frontend":

| Dimension | CUDA | Triton |
|-----------|------|--------|
| Programming granularity | Thread-level (each thread operates on scalars) | Block-level (each program operates on a tile/block of data) |
| Memory management | Explicit shared memory, register management | Compiler decides memory hierarchy automatically |
| Vectorization | Manual or compiler-dependent | Compiler auto-vectorizes |
| Target hardware | NVIDIA GPU | GPU (NVIDIA/AMD) + CPU |

Triton's core idea: programmers only express "what computation to perform on a block of data," while scheduling to hardware threads, utilizing vector instructions, and managing caches — are all handled by the compiler.

### 1.2 Why a CPU Backend?

The GPU backend is Triton's native target, but the CPU backend serves these purposes:

1. **Development and debugging**: Develop and debug Triton kernels on machines without GPUs
2. **General deployment**: Run the same kernel code on edge devices, embedded systems, RISC-V servers
3. **Performance baseline**: Provide CPU reference implementations for correctness verification
4. **New architecture validation**: The RISC-V ecosystem is rapidly growing; the CPU backend makes Triton a compilation frontend for RISC-V vector computation

### 1.3 Triton Kernel Programming Model

Using a simple vector add kernel as an example:

```python
import triton
import triton.language as tl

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

Key concepts:

- **`tl.program_id(axis)`**: Similar to CUDA's `blockIdx.x`. Each program instance has a unique `(pid0, pid1, pid2)` 3D index.
- **Grid**: Total number of program instances, similar to CUDA grid dimensions `(gridX, gridY, gridZ)`.
- **Block (tile)**: Data block size processed by each program instance, determined at compile time by `tl.constexpr` parameters.
- **`tl.arange(0, N)`**: Generates a vector constant `[0, 1, ..., N-1]`, similar to `<i32 0, i32 1, ...>` in LLVM IR.
- **`tl.load / tl.store`**: Masked vector memory access, ultimately mapped to LLVM's `llvm.masked.load / llvm.masked.store` or select + load in the CPU backend.

### 1.4 Analogy with LLVM Backends

For LLVM backend developers, Triton's positioning can be understood as:

```
Traditional compiler: C/C++ → Clang AST → LLVM IR → SelectionDAG → MachineInstr → MCInst → ASM
Triton CPU:           Python DSL → TTIR → TTCIR → TTTCIR → LLVM MLIR → LLVM IR → ASM → .so
```

Triton is essentially a **domain-specific compilation frontend** that:
- Compiles Python-level DSL into its own IR (TTIR)
- Transforms through a series of specialized passes to target-dependent IR
- Eventually lands on LLVM IR through the standard MLIR-to-LLVM path
- Relies on LLVM for instruction selection, register allocation, and machine code generation

The key difference is that Triton IR is natively **vectorized and block-parallel**, while LLVM IR typically starts from scalar semantics.

### 1.5 riscv64 Backend Overview

The riscv64 backend enables triton-cpu to compile Triton kernels into RISC-V 64-bit machine code. Supported features:

- **Baseline ISA**: `rv64gc` (`+m,+a,+f,+d,+c`), ABI `lp64d`
- **RVV vector optimization**: `+v` target lowers matrix multiply to vector FMA operations via ConvertDotToRVV pass
- **SLEEF RVVM1 math library**: `+v` target uses RVVM1 vectorized math functions
- **BF16/FP16 conditional compilation**: Selects hardware path or FP32 fallback based on `+zfbfmin`/`+zfh` extensions
- **Cross-compilation**: Generates riscv64 target artifacts from x86\_64 host
- **Execution verification**: Runs via `qemu-riscv64` user-mode emulation

```
┌─────────────────────────────────────────────────────────────────────┐
│                Triton Compilation Pipeline (riscv64)                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  @triton.jit  Python kernel                                         │
│       │                                                             │
│       v                                                             │
│  ┌──────────┐   ┌──────────┐   ┌───────────────┐                    │
│  │ make_ttir│──>│make_ttcir│──>│ make_tttcir   │                    │
│  │ Triton IR│   │TritonCPU │   │ Target Passes │                    │
│  └──────────┘   └──────────┘   │               │                    │
│                                │ ┌───────────┐ │                    │
│                                │ │ConvertDot │ │  <── +v only       │
│                                │ │  ToRVV    │ │                    │
│                                │ └───────────┘ │                    │
│                                │ ┌───────────┐ │                    │
│                                │ │BF16 Policy│ │  <── +zfbfmin      │
│                                │ │FP16 Policy│ │  <── +zfh          │
│       ┌────────────────────────│ └───────────┘ │                    │
│       │                        └───────────────┘                    │
│       v                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐          │
│  │make_llir │──>│ make_asm │──>│ make_so  │──>│  qemu    │          │
│  │LLVM IR   │   │RISC-V asm│   │cross-link│   │execution │          │
│  │┌────────┐│   │          │   │-march=   │   │-cpu max  │          │
│  ││MathTo  ││   │ vsetvli  │   │ rv64gcv  │   │          │          │
│  ││VecLib  ││   │ vle32.v  │   │-lsleef   │   │          │          │
│  ││(RVVM1) ││   │ vfmadd   │   │(optional)│   │          │          │
│  │└────────┘│   │          │   │          │   │          │          │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Compilation Pipeline Details

### 2.1 Complete IR Transformation Chain

```
Python AST
    │  triton.jit decorator + ASTSource
    ▼
  TTIR          (Triton IR - hardware-independent high-level IR)
    │  make_ttir()
    ▼
  TTCIR         (Triton CPU IR - CPU concepts introduced)
    │  make_ttcir()
    ▼
  TTTCIR        (Target Triton CPU IR - target architecture specialization)
    │  make_tttcir()
    ▼
  LLVM MLIR     (LLVM Dialect in MLIR)
    │  make_llir()  first half
    ▼
  LLVM IR       (Standard LLVM IR text)
    │  make_llir()  second half (MLIR→LLVM IR conversion + LLVM optimization)
    ▼
  ASM           (Assembly text, e.g., RISC-V assembly)
    │  make_asm()
    ▼
  .so           (Shared library binary)
    │  make_so()  native or cross-compilation
    ▼
  [Runtime loading]
```

### 2.2 Detailed Pass List per Stage

Extracted directly from `third_party/cpu/backend/compiler.py`.

#### Stage 1: `make_ttir()` — Hardware-Independent Optimization

```python
passes.common.add_inliner(pm)           # Function inlining
passes.ttir.add_combine(pm)             # Triton IR combine optimization
passes.common.add_canonicalizer(pm)     # MLIR standard canonicalization
passes.ttir.add_reorder_broadcast(pm)   # Broadcast reordering
passes.common.add_cse(pm)              # Common subexpression elimination
passes.common.add_licm(pm)            # Loop-invariant code motion
passes.common.add_symbol_dce(pm)       # Dead symbol elimination
```

This stage is shared with the GPU backend, similar to `-O2` general mid-end optimization in LLVM.

#### Stage 2: `make_ttcir()` — TTIR to CPU IR Conversion

```python
cpu.passes.ttcpuir.add_scalarize(pm, True)              # Scalarize partial operations
cpu.passes.ttcpuir.add_convert_memory_ops(pm, True)      # tl.load/tl.store → memref ops
cpu.passes.ttcpuir.add_convert_ptr_ops(pm)               # Pointer arithmetic conversion
cpu.passes.ttcpuir.add_convert_elementwise_ops(pm)       # Element-wise ops (add/sub/mul/div)
cpu.passes.ttcpuir.add_convert_elem_manip_ops(pm)        # Element manipulation (reshape, broadcast)
cpu.passes.ttcpuir.add_convert_dot_op(pm)                # tl.dot → cpu::DotOp
cpu.passes.ttcpuir.add_convert_histogram_op(pm)          # Histogram operation
cpu.passes.ttcpuir.add_convert_reduction_op(pm, True, False)  # tl.sum/tl.max → reduction
cpu.passes.ttcpuir.add_convert_scan_op(pm)               # Prefix scan operation
cpu.passes.ttcpuir.add_convert_cf_ops(pm)                # Control flow conversion
cpu.passes.ttcpuir.add_convert_atomic_ops(pm)            # Atomic operations
cpu.passes.ttcpuir.add_convert_debug_ops(pm)             # Debug operations
passes.common.add_cse(pm)                                # CSE cleanup
passes.common.add_symbol_dce(pm)
passes.common.add_canonicalizer(pm)
```

This maps Triton-specific operations to CPU semantics. For example, `tl.load`'s mask semantics are expanded into conditional vector loads here.

#### Stage 3: `make_tttcir()` — Target Architecture Specialization

This is the core stage for RISC-V specialization, selecting different passes based on architecture and extension features:

```python
cpu.passes.ttcpuir.add_triton_cpu_canonicalizer(pm)    # CPU IR canonicalization
cpu.passes.ttcpuir.add_optimize_masks(pm)              # Mask optimization
passes.common.add_canonicalizer(pm)

# --- Architecture-specific DotOp conversion (by priority) ---

# Intel AMX (x86, with amx-tile feature)
# x86 AVX512 FMA

# *** RISC-V RVV (riscv64, with +v feature) ***
if arch == "riscv64" and "v" in features:
    cpu.passes.ttcpuir.add_convert_dot_to_rvv(pm)

# Generic fallback (registered for all architectures)
cpu.passes.ttcpuir.add_convert_dot_generic(pm)

# --- Data type conversion strategy ---
cpu.passes.ttcpuir.add_convert_unsupported_ops(pm, ...)
cpu.passes.ttcpuir.add_decompose_fp_conversions(pm, ...)
```

#### Stage 4: `make_llir()` — Lowering to LLVM IR

```python
# TritonCPU IR → LLVM Dialect (MLIR)
cpu.passes.ttcpuir.add_lower_vector_multi_dim(pm)   # Multi-dim vector flattening
cpu.passes.ttcpuir.add_expand_strided_metadata(pm)   # Stride metadata expansion
cpu.passes.ttcpuir.add_vector_to_scf(pm, True, 1, False)  # vector → scf loops
cpu.passes.ttcpuir.add_lower_affine(pm)              # affine → standard
passes.convert.add_scf_to_cf(pm)                     # scf → cf (control flow)
passes.convert.add_index_to_llvmir(pm)               # index → LLVM

# *** Triton-specific LLVM conversions ***
cpu.passes.ttcpuir.add_func_op_to_llvmir(pm)         # tt::FuncOp → LLVM::FuncOp
                                                       # (appends 6 program id params here)
cpu.passes.ttcpuir.add_program_id_to_llvmir(pm)      # GetProgramIdOp → function arg read
cpu.passes.ttcpuir.add_memory_op_to_llvmir(pm)       # Memory ops to LLVM
cpu.passes.ttcpuir.add_atomic_ops_to_llvmir(pm)      # Atomic ops to LLVM
cpu.passes.ttcpuir.add_debug_ops_to_llvmir(pm)       # Debug ops to LLVM

# *** Math library dispatch ***
cpu.passes.ttcpuir.add_math_to_vec_lib(pm, vec_lib, features)

passes.convert.add_math_to_llvmir(pm)                # math dialect → LLVM intrinsics
cpu.passes.ttcpuir.add_math_to_libm(pm)              # remaining math → libm calls
cpu.passes.ttcpuir.add_vector_to_llvmir(pm, fast_math, arch)  # vector → LLVM
cpu.passes.ttcpuir.add_memref_to_llvmir(pm)           # memref → LLVM
passes.convert.add_reconcile_unrealized(pm)            # Eliminate type conversion placeholders
passes.convert.add_arith_to_llvmir(pm)                 # arith → LLVM
cpu.passes.ttcpuir.add_func_to_llvmir(pm)             # func → LLVM
cpu.passes.ttcpuir.add_ub_to_llvmir(pm)               # UB → LLVM

# LLVM MLIR → LLVM IR (pure LLVM world)
llvm.to_module(mod, context)
llvm.set_target(llvm_mod, target_triple, target_cpu, target_features)
llvm.optimize_module(llvm_mod, OPTIMIZE_O3, target_cpu, target_features, ...)
```

#### Stage 5: `make_asm()` — LLVM IR to Assembly

```python
# Cross-compilation
llvm.translate_to_asm(src, target_triple, target_cpu, target_features, ...)

# Native compilation
llvm.translate_to_host_asm(src, ...)
```

This stage invokes LLVM's `TargetMachine::addPassesToEmitFile()`, running the full LLVM backend pipeline: SelectionDAG/GlobalISel, instruction selection, register allocation, instruction scheduling, MC layer code emission.

#### Stage 6: `make_so()` — Assembly to Shared Library

```python
# Cross-compilation path: invokes riscv64-linux-gnu-gcc
_cross_build("kernel", asm_path, tmpdir, options)

# Native compilation path: invokes host gcc/clang
_build("kernel", asm_path, tmpdir, lib_dirs, include_dirs, libs, ccflags)
```

### 2.3 Mental Model Mapping for LLVM Backend Developers

```
LLVM backend developer's familiar chain:
    IR → SelectionDAG → MachineInstr → MCInst → ASM

Triton CPU corresponding chain:
    TTIR → TTCIR → TTTCIR  ←  "Frontend + mid-end optimization" (analogous to Clang → LLVM IR opt passes)
    TTTCIR → LLVM MLIR     ←  "IR lowering" (analogous to LLVM IR → SelectionDAG)
    LLVM IR → ASM → .so    ←  "Backend codegen" (directly reuses LLVM backend)

Key differences:
    - Triton's mid-end operates on "vector tiles" rather than "scalar values"
    - LLVM backend vectorization is done by SLP/LoopVectorizer; in Triton, data is natively vectorized
    - Triton's ConvertDotToRVV is similar to LLVM's CustomLowering for ISD::FMA
```

---

## 3. Triton IR to LLVM IR Mapping

### 3.1 `tl.load` / `tl.store` → LLVM Load/Store

Triton's memory operations natively support masks (bounds protection):

```python
x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
```

In the `make_ttcir()` stage, the `add_convert_memory_ops` pass converts this to:

```
// With mask → LLVM masked load intrinsic
%result = call <N x float> @llvm.masked.load.vNf32.p0(
    ptr %addr,
    i32 alignment,
    <N x i1> %mask,
    <N x float> %passthru    // other=0.0 corresponds to zeroinitializer
)
```

Without mask, it becomes a plain LLVM `load` instruction. In the RISC-V backend, `llvm.masked.load` is ultimately lowered by LLVM's RVV backend into `vle32.v` + `vmerge` or mask-based conditional load instructions.

### 3.2 `tl.dot` → Loop + FMA

`tl.dot(a, b)` is the core matrix multiply operator. During the `make_tttcir()` stage, it is converted in the following priority order:

1. **ConvertDotToAMX** (x86 AMX extension)
2. **ConvertDotToFMA** (x86 AVX512)
3. **ConvertDotToRVV** (RISC-V RVV, see [Section 4.1](#41-convertdottorrvv-pass))
4. **ConvertDotGeneric** (generic fallback, expands to scalar loops)

ConvertDotToRVV expands a `cpu::DotOp` (shape `[M, K] x [K, N] → [M, N]`) into row-level vector FMA operations, which the LLVM backend maps to RVV `vfmacc.vf` instructions. Detailed design in [Section 4.1](#41-convertdottorrvv-pass).

### 3.3 `tl.program_id` → Function Arguments

This is one of the most fundamental differences between the CPU and GPU backends. On GPU, `program_id` corresponds to hardware block index registers; on CPU, it becomes **function arguments**.

In the `make_llir()` stage, `FuncOpConversion::amendProgramIdArgs()` in `add_func_op_to_llvmir` appends 6 arguments to each kernel function:

```cpp
// Original signature: void kernel(float* x, float* y, float* out, int n)
// After amendment: void kernel(float* x, float* y, float* out, int n,
//                              int32_t pid0, int32_t pid1, int32_t pid2,
//                              uint32_t gridX, uint32_t gridY, uint32_t gridZ)
```

`GetProgramIdOpConversion` replaces `tl.program_id(axis)` with direct function argument reads.

### 3.4 `tl.arange` → Vector Constants

```python
offsets = tl.arange(0, 32)
```

Compiles to an LLVM IR vector constant:

```llvm
<32 x i32> <i32 0, i32 1, i32 2, ..., i32 31>
```

### 3.5 `tl.exp` / `tl.sin` → math dialect → SLEEF / libm

Math function compilation goes through three lowering layers:

```
tl.exp(x)
  → math::ExpOp (MLIR math dialect)
    → [MathToVecLib pass]
      → If riscv64+v and SLEEF available:
          func.call @Sleef_expfx_u10rvvm1(%vec)   # SLEEF RVVM1 vectorized
      → If riscv64+v but SLEEF unavailable:
          [math_to_llvmir pass]
            → llvm.exp intrinsic (LLVM backend expands to scalar loop + libm)
      → If riscv64 without +v:
          [math_to_libm pass]
            → func.call @expf(%scalar)             # scalar libm
```

SLEEF RVVM1 integration details in [Section 4.2](#42-sleef-rvvm1-math-library-integration).

### 3.6 Reduction Ops (`tl.sum`, `tl.max`) → Vector Reductions

```python
row_max = tl.max(row, axis=0)
total = tl.sum(values, axis=0)
```

Converted in `make_ttcir()` to MLIR `vector.reduction` operations, ultimately mapped to LLVM vector reduction intrinsics:

```llvm
; tl.sum → llvm.vector.reduce.fadd
%sum = call float @llvm.vector.reduce.fadd.v32f32(float 0.0, <32 x float> %vec)

; tl.max → llvm.vector.reduce.fmax
%max = call float @llvm.vector.reduce.fmax.v32f32(<32 x float> %vec)
```

In the RISC-V backend, these are lowered to RVV's `vfredosum.vs` / `vfredmax.vs` instructions.

---

## 4. RISC-V Target Specialization

### 4.1 ConvertDotToRVV Pass

Located at `third_party/cpu/lib/TritonCPUTransforms/ConvertDotOp/ConvertDotToRVV.cpp`, this is the core optimization for `tl.dot` on RISC-V.

#### 4.1.1 Comparison with Existing ConvertDot Passes

ConvertDotToRVV shares the same high-level strategy with ConvertDotToFMA (x86, 445 lines):

1. Walk `DotOp` operations, find candidates via check functions
2. Analyze memory buffers: `findInputBuffer()` for LHS/RHS
3. Check loop-carried accumulator: `isLoopCarriedAcc()`
4. Lower row-by-row to FMA: extract LHS scalar, broadcast to N-wide vector, multiply-accumulate with RHS row

Key difference: FMA targets fixed-width x86 SIMD (SSE/AVX). LLVM uses different backend strategies for x86 (direct instruction selection) vs RISC-V (vsetvli + RVV instruction selection).

ConvertDotToAMX (x86, 875 lines) is much more complex, using hardware tile registers, explicit tile size constraints, and VNNI encoding. RVV has no tile registers; the vector FMA approach is simpler.

#### 4.1.2 How It Works

**Match conditions** (`isRvvCandidate`):
1. Inputs must be 2D vectors (`rank == 2`)
2. All element types must be `f32` or `f64` (`isSupportedRvvFloat`)
3. No specific shape size requirements

**Supported types and shapes**:

| Element type | Supported | Notes |
|-------------|-----------|-------|
| f32 | Yes | Primary target; tested with 16x16 tiles via qemu |
| f64 | Yes | Accepted by `checkRvvElemTypes()` |
| i8/i16/i32/i64 | No | Rejected, falls back to ConvertDotGeneric |
| f16/bf16 | No | Rejected, falls back to ConvertDotGeneric |

Tile shapes: any rank-2 2D DotOp. The pass imposes no tile size constraints; LLVM handles arbitrary vector widths through `vsetvli`-driven strip-mining.

**Conversion strategy** (`convertRvvCandidate`):

Given `C[M,N] += A[M,K] * B[K,N]`, generates the following MLIR operation sequence:

```
// 1. Extract each row of the accumulator
for m in 0..M:
    accRow[m] = vector.extract C, [m]        // <N x f32>

// 2. Outer product accumulation
for m in 0..M:
    for k in 0..K:
        scalar = vector.extract A, [m, k]     // f32
        splat  = vector.broadcast scalar → <N x f32>
        row_b  = vector.extract B, [k]        // <N x f32>
        accRow[m] = vector.fma(splat, row_b, accRow[m])

// 3. Write back results
for m in 0..M:
    result = vector.insert accRow[m], result, [m]
```

The key advantage: **each FMA operation is a row-level vector operation**, which LLVM's backend can directly map to RVV's `vfmacc.vf` instruction (scalar-vector FMA), without extra vector shuffles.

**Loop-carried accumulator optimization**: `isLoopCarriedAcc()` detects whether the accumulator is repeatedly updated in a loop (e.g., K-dimension loop in matmul), keeping values in registers to avoid redundant load/store.

#### 4.1.3 VLEN Independence and RVV Instruction Generation

The pass emits MLIR `vector` dialect operations using **fixed-width** vector types matching DotOp tile dimensions. LLVM's RISC-V backend then:

1. Queries VLEN at runtime via `csrr vlenb`
2. Inserts `vsetvli`/`vsetivli` to configure element width and group multiplier
3. Generates strip-mining loops when MLIR vector width exceeds hardware VLEN
4. Maps vector operations to RVV instructions:
   - `vector::BroadcastOp` + `vector::FMAOp` → `vfmadd.vf` or `vfmacc.vf`
   - Vector loads → `vle32.v` / `vle64.v`
   - Vector stores → `vse32.v` / `vse64.v`

This delegation to LLVM is intentional: it avoids hardcoding VLEN assumptions in the pass while ensuring generated code adapts to any RVV-capable hardware.

**Observed assembly evidence** (16x16 f32 tile, QEMU VLEN=1024):
- `csrr vlenb`: runtime VLEN query
- `vsetivli zero, 16, e32, m4`: configure 16 f32 elements, LMUL=4
- `vle32.v v*, (addr)`: vector load
- `vfmadd.vf v*, fa*, v*`: scalar-broadcast FMA
- `vse32.v v*, (addr)`: vector store

Total: a Triton matmul kernel contains 1303 RVV instructions; baseline rv64gc has 0.

#### 4.1.4 MemBuffer Usage

`findInputBuffer()` is called for both LHS and RHS during candidate analysis. The resulting `MemBuffer` struct (containing memref, indices, strides, and transpose info) is stored in the candidate but not currently used by `convertRvvCandidate()`. This is consistent with the FMA pattern, where buffer analysis is used for candidate selection while actual lowering uses MLIR vector extract/insert operations rather than direct memref access.

Future optimization: buffer-aware lowering could eliminate redundant load/store pairs when DotOp inputs come from simple contiguous reads.

#### 4.1.5 Fallback Behavior

| Condition | Result |
|-----------|--------|
| No `+v` in target features | ConvertDotToRVV not activated in pipeline |
| Integer element types | Candidate rejected; falls back to ConvertDotGeneric |
| f16/bf16 element types | Candidate rejected; falls back to ConvertDotGeneric |
| Non-2D inputs | Candidate rejected; falls back to ConvertDotGeneric |
| Unknown target features | Feature sanitization removes `v`; pass not activated |

### 4.2 SLEEF RVVM1 Math Library Integration

SLEEF (SIMD Library for Evaluating Elementary Functions) provides vectorized math function implementations for RVV. Integration involves three layers.

#### 4.2.1 SLEEF RVVM1 Architecture

SLEEF's RVVM1 uses different naming conventions and vector types from fixed-width SIMD:

| Fixed-width (SSE/AVX/NEON) | RVVM1 (scalable) |
|----------------------------|-------------------|
| `Sleef_sinf4_u10` | `Sleef_sinfx_u10rvvm1` |
| `Sleef_cosd2_u10` | `Sleef_cosdx_u10rvvm1` |
| `Sleef_expf8_u10` | `Sleef_expfx_u10rvvm1` |

Key differences:
- Fixed-width: element count in name (`f4`, `d2`, `f8`)
- RVVM1: no element count, uses `x` placeholder + `rvvm1` suffix
- RVVM2: uses `rvvm2` suffix (LMUL=2, higher throughput)

RVVM1 uses RISC-V scalable vector types:
- `vfloat32m1_t` for f32 (LMUL=1)
- `vfloat64m1_t` for f64 (LMUL=1)
- `vint32m1_t` for i32 (LMUL=1)

RVVM1 means SLEEF uses LMUL=1 RVV vector register groups, a vector-length-agnostic (VLA) ABI. LLVM determines actual vector length at code generation time based on target hardware VLEN.

#### 4.2.2 Compile-Time Pass Layer (MathToVecLib.cpp)

When `isRvv == true`, `populateSleefRvvPatterns()` registers RVVM1 variants for 27 math functions. `SleefNameGenerator`'s RVVM1 mode:

```cpp
if (useRvvm1) {
    return "Sleef_" + baseName + (bitwidth == 32 ? "f" : "d") +
           "x" + ulpSuffix + "rvvm1";
}
```

#### 4.2.3 Compile-Time Gating Layer (compiler.py)

The 9-step validation process:

1. `target_arch == "riscv64"`
2. Sanitized target features contain `"v"`
3. `TRITON_CPU_RISCV64_SLEEF_DIR` environment variable is set
4. `libsleef.a` exists at the path
5. `riscv64-linux-gnu-nm` is available
6. `nm --defined-only libsleef.a` succeeds
7. All 4 required RVVM1 symbols are defined (`T`/`t`)
8. `readelf -h libsleef.a` is available and succeeds
9. All `Machine:` lines contain `RISC-V`

Both `make_llir()` (MathToVecLib dispatch) and `_cross_build()` (linker `-lsleef` flag) use the same gate. Any check failure causes math functions to fall back to libm.

#### 4.2.4 Link-Time Layer (_cross_build)

```python
if _riscv_sleef_available(options):
    sleef_dir = os.environ.get(f"TRITON_CPU_{arch_upper}_SLEEF_DIR", "")
    cc_cmd += [f"-L{sleef_dir}", "-lsleef"]
```

Only when SLEEF validation passes does the link command include `-lsleef`. Otherwise, LLVM IR won't generate SLEEF symbol calls, so linking is unnecessary.

### 4.3 BF16/FP16 Conditional Compilation Strategy

RISC-V BF16 and FP16 support depends on optional extensions:

| Extension | Function | Compilation strategy |
|-----------|----------|---------------------|
| No `zfbfmin` | No BF16 hardware support | `promote_bf16_to_fp32=True`: BF16 promoted to FP32 |
| `+zfbfmin` | BF16 ↔ FP32 conversion instructions | `promote_bf16_to_fp32=False`: retain BF16 |
| No `zfh` | No FP16 hardware support | `promote_lib_math_to_fp32=True`: math inputs promoted to FP32 |
| `+zfh` | Full FP16 arithmetic | `promote_lib_math_to_fp32=False`: retain FP16 |

### 4.4 Feature to `-march` Mapping

`_riscv_features_to_march()` converts Triton's `target_features` string to GCC's `-march` flag. The base is always `rv64gc` (= rv64imafdc), with extensions appended in canonical order.

For detailed mapping tables, extension dependencies, and supported extensions list, see the [Reference Guide](reference.md).

Unknown feature fallback strategy:
1. `_validate_riscv_features()` issues a Python warning
2. `_riscv_features_to_march()` returns `rv64gc` (baseline)
3. `_sanitized_riscv_features()` strips all extension features, returning baseline-only set
4. Downstream gates (ConvertDotToRVV, BF16/FP16 policies) consistently see the baseline feature set

### 4.5 Cross-Compilation Flow

#### 4.5.1 Target Resolution Flow

```
GPUTarget("cpu", arch, warp_size=0)
        │
        v
CPUBackend.__init__(target)
  ├─ arch == host arch → native path (consistent with upstream)
  └─ arch != host arch → look up _TARGET_DEFAULTS[arch]
       ├─ found   → set cpu_arch/cpu_name/cpu_features from defaults
       └─ not found → raise ValueError
        │
        v
parse_options(opts)
  ├─ fill target_{arch,triple,cpu,features,abi} from _TARGET_DEFAULTS
  ├─ validation: if any target field is set, all must be present
  └─ validation: target_arch must appear in target_triple
```

#### 4.5.2 Compilation Stage Branch Logic

Each stage checks `options.target_triple` to determine native vs cross path.

**make_tttcir**: Uses `_effective_arch(opt)` and `_effective_features(opt)`. The riscv64 branch does not enable AMX or FMA dot; uses generic or RVV path.

**make_llir**: Cross targets use `llvm.set_target()` + target-aware optimization. Vector lowering: riscv64 uses OuterProduct lowering without architecture-specific flags.

**make_asm**: Cross targets use `llvm.translate_to_asm()` with the target triple/cpu/features.

**make_so**: Cross targets invoke `_cross_build()`.

#### 4.5.3 `_cross_build` Complete Flow

```
1. Find cross-compiler
   Priority: $TRITON_CPU_RISCV64_CC > riscv64-linux-gnu-gcc > riscv64-unknown-linux-gnu-gcc

2. Compute -march flag
   _target_features_to_march(options) → "rv64gcv_zfh" etc.

3. Build compilation command
   riscv64-linux-gnu-gcc kernel.s -O3 -shared -fPIC -Wno-psabi \
       -o kernel.so \
       -march=rv64gcv -mabi=lp64d \
       [--sysroot=...] \
       -lm \
       [-L/path/to/sleef -lsleef]
       [-L/path/to/runtime -lTritonCPURuntime -Wl,-rpath,...]
       [-fopenmp]

4. Validate artifact
   _validate_elf_machine(so, "riscv64")
   - Check ELF magic, EI_CLASS=2 (ELF64), EI_DATA=1 (little-endian)
   - Check e_machine=243 (RISC-V)
```

#### 4.5.4 C++ Binding Modifications

**triton_cpu.cc: add_vector_to_llvmir** — accepts `target_arch` parameter, conditionally sets `opts.x86`/`opts.armNeon`. For riscv64: no architecture-specific flags, uses OuterProduct lowering.

**llvm.cc: set_target** — sets target triple, creates TargetMachine, applies data layout.

#### 4.5.5 Foreign ELF Detection

`driver.py` reads the ELF header's `e_machine` field (offset 18 bytes) before calling `ctypes.LoadLibrary`. Known machine codes: x86\_64=62, aarch64=183, riscv64=243. Mismatch raises `RuntimeError` suggesting qemu execution.

#### 4.5.6 Adding New Target Architectures

1. Add entry to `_TARGET_DEFAULTS` in `compiler.py`
2. Add cross-compiler candidate names in `_find_cross_compiler()`
3. Update `_cross_build()` to derive `-march`/`-mabi` flags for the new target
4. Update `_validate_elf_machine()` with new ELF machine constant
5. Update `_ELF_MACHINES` in `driver.py`
6. Ensure LLVM build includes the new target in `LLVM_TARGETS_TO_BUILD`

---

## 5. Runtime Execution Model

### 5.1 Grid → OpenMP Thread Mapping

Triton kernel's parallel model: **each program instance independently processes a tile, all instances form a 3D grid**. In the CPU backend, this grid is mapped to threads via OpenMP `parallel for`.

Core scheduling code in `third_party/cpu/backend/driver.py`'s `run_omp_kernels` template:

```cpp
// 1. Flatten 3D grid to 1D
size_t N = gridX * gridY * gridZ;
auto all_grids = get_all_grids(gridX, gridY, gridZ);

// 2. Special case: single instance direct call
if (N == 1) {
    (*kernel_ptr)(args..., 0, 0, 0, 1, 1, 1);
    return;
}

// 3. Special case: single thread sequential (avoid OMP overhead)
if (max_threads == 1) {
    for (size_t i = 0; i < N; ++i) {
        const auto [x, y, z] = all_grids[i];
        (*kernel_ptr)(args..., x, y, z, gridX, gridY, gridZ);
    }
    return;
}

// 4. Multi-threaded parallel execution
#pragma omp parallel for schedule(static) num_threads(max_threads)
for (size_t i = 0; i < N; ++i) {
    const auto [x, y, z] = all_grids[i];
    (*kernel_ptr)(args..., x, y, z, gridX, gridY, gridZ);
}
```

Grid traversal order is `(z, y, x)` (z outermost), consistent with CUDA. Cross-compilation defaults to `-fopenmp`; disable via `TRITON_DISABLE_OPENMP=1`.

### 5.2 Kernel Function ABI

```c
typedef void (*kernel_ptr_t)(
    // User-defined parameters (non-constexpr)
    float* x_ptr, float* y_ptr, float* out_ptr, int32_t n_elements,
    // Fixed 6 scheduling parameters (auto-appended by compiler)
    uint32_t pid0, uint32_t pid1, uint32_t pid2,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ
);
```

Note: `pid0/pid1/pid2` use `int32_t` (signed) while `gridX/gridY/gridZ` use `uint32_t` (unsigned).

### 5.3 constexpr Parameters Eliminated at Compile Time

`tl.constexpr` parameters are **constant-folded** during Triton compilation and do not appear in the runtime function signature. Different values produce different compilation artifacts, each highly optimized for a specific block size.

### 5.4 dlopen/dlsym Dynamic Loading

`CPUUtils.load_binary()` uses Python's `ctypes.cdll.LoadLibrary()` to dynamically load compiled .so files. Cross-compiled artifacts cannot be loaded on the host (ELF machine mismatch); they must be executed via QEMU or on real target hardware.

---

## 6. QEMU Verification System

### 6.1 qemu-user vs qemu-system

Triton CPU uses **qemu-user (user-mode emulation)**, not qemu-system (full system emulation):

| Feature | qemu-user | qemu-system |
|---------|-----------|-------------|
| Emulation scope | User-mode instructions only | Full system (kernel + user) |
| System calls | Forwarded to host kernel | Handled by virtual hardware |
| Performance | Fast (suitable for testing) | Slow (requires booting full OS) |
| Requirements | Target architecture sysroot | Full root filesystem image |
| OpenMP | Full support (pthread maps to host threads) | Full support (vCPU scheduled threads) |
| Startup time | <1s | ~10s+ |

What can/cannot be verified under qemu-user:

- **Multi-threaded correctness**: OpenMP multi-threaded results correct ✓
- **Thread scheduling/sync**: pthread mutex/barrier semantics correct ✓
- **RVWMO memory ordering**: qemu-user inherits host memory model (x86 TSO is stronger than RVWMO); relaxed ordering bugs may be masked ⚠
- **Real multi-core performance**: translation overhead + host scheduling, not representative ✗

### 6.2 QemuRunner C Driver Template Architecture

Since cross-compiled Triton kernels are .so shared libraries (no `main` function), QemuRunner generates independent C driver programs for each test scenario. Drivers handle dlopen, dlsym, data I/O, and grid-dimension kernel invocation.

QemuRunner driver templates and corresponding API methods are listed in the [Reference Guide](reference.md).

### 6.3 Layered Model Fragment Testing

Tests are arranged by increasing Triton feature complexity, each stage introducing exactly one new computational paradigm:

**Layer 1: Single-operator correctness** — vector_add, RVV vector_add, BF16/FP16 types

**Layer 2: Single-pass reduction — Softmax** — `tl.max` + `tl.exp` + `tl.sum`, 1D grid, baseline/RVV/OMP/edge cases

**Layer 3: Multi-pass reduction — LayerNorm** — loop + `tl.sum` (mean/var) + `tl.sqrt`, baseline/multipass/RVV/OMP

**Layer 4: Multi-kernel composition — MLP** — 3 independent .so files (matmul1 → GeLU → matmul2)

**Cross-cutting verification dimensions**:
- **RVV dual-path comparison**: baseline rv64gc vs +v, ensuring identical results
- **OMP thread safety**: threads=1 vs threads=4 bitwise-exact equality
- **SLEEF dispatch verification**: confirming SLEEF symbols in assembly
- **Instruction set verification**: confirming vsetvli presence (positive) and absence (negative)
- **Negative tests**: missing compiler/qemu/symbol/timeout/dimensions

---

## 7. Code Navigation Guide

### 7.1 Key File Paths and Responsibilities

```
third_party/cpu/backend/
    compiler.py              # Compilation pipeline entry (CPUBackend, make_ttir..make_so)
    driver.py                # Runtime loader (CPULauncher, run_omp_kernels template)
    qemu_runner.py           # QEMU user-mode executor (QemuRunner, C driver templates)

third_party/cpu/lib/TritonCPUTransforms/
    ConvertDotOp/
        ConvertDotCommon.h     # Shared DotOp data structures (MemBuffer, isLoopCarriedAcc)
        ConvertDotCommon.cpp   # Shared utility functions
        ConvertDotToRVV.cpp    # RVV-specialized DotOp conversion pass
        ConvertDotToFMA.cpp    # x86 FMA specialization (reference peer implementation)
        ConvertDotToAMX.cpp    # Intel AMX specialization (reference peer implementation)

third_party/cpu/lib/TritonCPUToLLVM/
    FuncOpToLLVM.cpp           # tt::FuncOp → LLVM::FuncOp (appends 6 pid/grid params)
    GetProgramIdOpToLLVM.cpp   # GetProgramIdOp → function argument read
    Utility.cpp                # getProgramId()/getNumPrograms() implementation
    MathToVecLib.cpp           # math ops → SLEEF/libmvec vectorized math library calls

python/test/unit/cpu/riscv64/
    test_triton_pipeline.py    # Full RISC-V cross-compile + QEMU verification tests
    test_backend.py            # Backend unit tests (option parsing, policies, ELF validation)
    test_parametric.py         # Parametric operator tests (1170+ tests + 30 RVV)
    test_qemu_extensions.py    # QEMU extension verification (CPU model matrix, GCC march)
    test_ops.py                # LLVM IR operator smoke tests
```

### 7.2 Key Modifications Relative to Upstream triton-cpu

| File | Modification |
|------|-------------|
| `triton_cpu.cc` | `add_vector_to_llvmir` accepts `target_arch` parameter, conditionally sets `opts.x86`/`opts.armNeon` |
| `compiler.py` | Added `_TARGET_DEFAULTS`, `CPUOptions` target fields, `_effective_arch`/`_effective_features`, cross-compilation pipeline |
| `llvm.cc` | Added `set_target()` binding, extended `translate_to_asm()` with `enable_fast_math` parameter |
| `driver.py` | Added foreign ELF architecture detection in `load_binary()` |
| `qemu_runner.py` | Standalone qemu-riscv64 execution tool |

### 7.3 Adding New RISC-V Extension Support

To support a new RISC-V extension (e.g., `zvbb` — bit manipulation vector extension):

1. **Register extension features** in `compiler.py`: add to `_RISCV_SUPPORTED_EXTENSION_FEATURES`, `_RISCV_EXTENSION_DEPS`, `_RISCV_GCC_EXTENSION_ORDER`
2. **(Optional) Add architecture-specialized pass**: create pass file, declare in `Passes.td`, conditionally register in `make_tttcir()`
3. **Update cross-compilation**: automatic via `_riscv_features_to_march()`
4. **Add tests**: assembly verification, QEMU end-to-end, negative tests

### 7.4 Adding New Tests

Follow the established pattern:

1. Write Triton kernel with `@triton.jit`
2. Write compilation helper function using `triton.compile()` + `GPUTarget("cpu", "riscv64", 0)`
3. (Optional) Write QEMU C driver using `dlopen/dlsym` pattern
4. Write pytest functions following naming conventions:
   - `test_{kernel}_{variant}_qemu_correctness` — QEMU end-to-end
   - `test_{kernel}_{variant}_produces_{feature}_instructions` — assembly check
   - `test_{kernel}_baseline_has_no_{feature}` — negative verification
   - `test_{kernel}_baseline_vs_{variant}_match` — consistency comparison
   - `test_{kernel}_omp_exact_cross_thread_equality` — OMP bitwise-exact

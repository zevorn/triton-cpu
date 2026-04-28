# ConvertDotToRVV: RISC-V Vector Dot Product Lowering

## Strategy

ConvertDotToRVV lowers Triton's `DotOp` (2D matrix multiply tiles) to MLIR
`vector` dialect operations (`vector::ExtractOp`, `vector::BroadcastOp`,
`vector::FMAOp`, `vector::InsertOp`). When the target features include `+v`,
the LLVM RISC-V backend maps these fixed-width vector operations to RVV
instructions.

## Comparison with Existing ConvertDot Passes

### ConvertDotToFMA (x86, 445 lines)

FMA and RVV share the same high-level strategy:

1. Iterate over `DotOp` operations, finding candidates via `isFmaCandidate()`
2. Analyze memory buffers: `findInputBuffer()` handles LHS/RHS
3. Check accumulator loop-carry: `isLoopCarriedAcc()`
4. Lower row-by-row to FMA: extract LHS scalar, broadcast to N-wide vector,
   fused multiply-accumulate with RHS row

Key difference: FMA targets fixed-width x86 SIMD (SSE/AVX). LLVM uses different
backend strategies for x86 (direct instruction selection) and RISC-V
(vsetvli + RVV instruction selection).

### ConvertDotToAMX (x86, 875 lines)

AMX is significantly more complex:

- Uses hardware tile registers (`_tile_loadd`, `_tile_dpbssd`)
- Has explicit tile size constraints (int8 max 16x16, etc.)
- Requires VNNI (interleaved 32-bit groups) encoding for packed types
- Has separate int8/fp16/bf16 options controlled by pass parameters

RVV has no tile registers. The vector FMA approach is simpler and closer to
FMA than AMX.

### ConvertDotToRVV (170 lines)

- Uses the same `isLoopCarriedAcc()` and `findInputBuffer()` from
  `ConvertDotCommon.h` as FMA
- `lhsBuf`/`rhsBuf` are analyzed but not directly used for memory-level
  optimizations (LLVM handles vector load/store insertion during lowering)
- `keepAccOnRegs` tracks loop-carried accumulators for potential optimization
- Element type gating: only accepts f32/f64; integer/f16/bf16 types
  fall back to ConvertDotGeneric

## Supported Types and Shapes

| Element Type | Supported | Notes |
|----------|------|------|
| f32 | Yes | Primary target; 16x16 tiles tested via qemu |
| f64 | Yes | Accepted by `checkRvvElemTypes()`; untested beyond type checking |
| i8/i16/i32/i64 | No | Rejected: "integer types not supported" |
| f16/bf16 | No | Rejected: "only f32/f64 supported" |

Tile shapes: any 2D DotOp with rank-2 LHS, RHS, ACC vectors. The pass does not
impose tile size constraints; LLVM handles arbitrary vector widths through
`vsetvli`-driven strip-mining.

## Lowering Algorithm

For a DotOp with LHS[M, K] @ RHS[K, N] + ACC[M, N]:

1. Extract each row of ACC as a 1D vector of size N
2. For each (m, k) pair:
   - Extract scalar LHS[m, k]
   - Broadcast to a vector of size N via `vector::BroadcastOp`
   - Extract RHS row[k] (vector of size N) via `vector::ExtractOp`
   - FMA: `acc_row[m] = vector::FMAOp(broadcast, rhs_row, acc_row[m])`
3. Insert updated rows back into the result via `vector::InsertOp`
4. Replace the original DotOp with the accumulated result

## VLEN Agnosticism and RVV Instruction Generation

The pass emits MLIR `vector` dialect operations using **fixed-width** vector
types matching the DotOp tile dimensions. The LLVM RISC-V backend then:

1. Queries VLEN at runtime via `csrr vlenb`
2. Inserts `vsetvli`/`vsetivli` to configure element width and group multiplier
3. Generates strip-mining loops when the MLIR vector width exceeds hardware VLEN
4. Maps vector operations to RVV instructions:
   - `vector::BroadcastOp` + `vector::FMAOp` → `vfmadd.vf` or `vfmacc.vf`
   - Vector loads → `vle32.v` / `vle64.v`
   - Vector stores → `vse32.v` / `vse64.v`

This delegation to LLVM is intentional: it avoids hardcoding VLEN assumptions
in the pass while ensuring generated code adapts to any RVV-capable hardware.

**Observed assembly evidence** (16x16 f32 tile, QEMU VLEN=1024):
- `csrr vlenb`: runtime VLEN query
- `vsetivli zero, 16, e32, m4`: configure 16 f32 elements, LMUL=4
- `vle32.v v*, (addr)`: vector load
- `vfmadd.vf v*, fa*, v*`: scalar-broadcast FMA
- `vse32.v v*, (addr)`: vector store

Total: one Triton matmul kernel contains 1303 RVV instructions; baseline rv64gc has 0.

## MemBuffer Usage

`findInputBuffer()` is called for both LHS and RHS during candidate analysis.
The resulting `MemBuffer` struct (containing memref, indices, strides, and
transpose information) is stored in the candidate but is not currently used by
`convertRvvCandidate()`. This is consistent with the FMA pattern, where buffer
analysis is used for candidate selection while actual lowering uses MLIR vector
extract/insert operations rather than direct memref access.

Future optimization: buffer-aware lowering could eliminate redundant load/store
pairs when DotOp inputs come from simple contiguous reads.

## Fallback Behavior

| Condition | Result |
|------|------|
| No `+v` in target features | ConvertDotToRVV is not activated in the pipeline |
| Integer element types | Candidate rejected; falls back to ConvertDotGeneric |
| f16/bf16 element types | Candidate rejected; falls back to ConvertDotGeneric |
| Non-2D inputs | Candidate rejected; falls back to ConvertDotGeneric |
| Unknown target features | Feature sanitization removes `v`; pass is not activated |

## Test Evidence

| Test | What It Verifies |
|------|----------|
| `test_rvv_matmul_produces_rvv_fma_instructions` | +v tl.dot generates vfmacc/vfmadd + vsetvli + vle/vse |
| `test_baseline_matmul_has_no_rvv` | Baseline rv64gc generates 0 RVV instructions |
| `test_rvv_matmul_correctness_under_qemu` | 256x256x128 matmul max_diff < 0.1 vs NumPy |
| `test_rvv_vector_add_produces_rvv_instructions` | +v vector_add generates RVV instructions |
| `test_baseline_vector_add_has_no_rvv` | Baseline vector_add generates 0 RVV |

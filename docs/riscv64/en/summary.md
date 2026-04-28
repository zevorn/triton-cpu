# triton-cpu RISC-V 64 Backend: RVV / BF16 / FP16 / 1000+ Tests - Implementation Summary

## Project Overview

Building on the existing riscv64 baseline backend in triton-cpu (rv64gc, 26 operators
verified via qemu), three systematic extensions were completed:

1. **RVV Vector Optimization**: ConvertDotToRVV pass + libsleef RVVM1 math library
2. **BF16 / FP16 Hardware Paths**: Zfbfmin / Zfh conditional compilation
3. **Parametric Test Framework**: 1300+ executable test cases

**3,281 lines** of new code added, across **20 files**, through **19 rounds** of RLCR iterative review.

---

## Architecture Overview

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
│                                │ │ConvertDot │ │  <── +v only       │  Activated only with +v
│                                │ │  ToRVV    │ │                    │
│                                │ │ (170 LOC) │ │                    │
│                                │ └───────────┘ │                    │
│                                │ ┌───────────┐ │                    │
│                                │ │BF16 Policy│ │  <── +zfbfmin      │  Skip FP32 promotion
│                                │ │FP16 Policy│ │  <── +zfh          │  Skip math promotion
│       ┌────────────────────────│ └───────────┘ │                    │
│       │                        └───────────────┘                    │
│       │                                                             │
│       v                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐          │
│  │make_llir │──>│ make_asm │──>│ make_so  │──>│  qemu    │          │
│  │LLVM IR   │   │RISC-V asm│   │cross-link│   │execution │          │
│  │          │   │          │   │          │   │          │          │
│  │┌────────┐│   │ vsetvli  │   │-march=   │   │-cpu max  │          │
│  ││MathTo  ││   │ vle32.v  │   │ rv64gcv  │   │          │          │
│  ││VecLib  ││   │ vfmadd   │   │          │   │          │          │
│  ││(RVVM1) ││   │ vse32.v  │   │-lsleef   │   │          │          │
│  │└────────┘│   │          │   │(optional)│   │          │          │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Multi-Core Parallel Mapping

triton-cpu achieves multi-core parallelism at the grid level via OpenMP. Each Triton kernel launch
produces `gridX * gridY * gridZ` independent grid points, which OpenMP distributes across multiple
CPU cores for parallel execution.

```
  Triton kernel launch                                    Multi-core mapping principle
  ════════════════════════════════════════════════════════════════

  Python: kernel[(gridX, gridY, gridZ)](args...)
       │
       v
  ┌──────────────────────────────────────────────────────┐
  │ CPULauncher (driver.py)                              │
  │                                                      │
  │ run_omp_kernels(gridX, gridY, gridZ, num_threads,    │
  │                 kernel_ptr, args...)                 │
  └──────────────────────┬───────────────────────────────┘
                         │
                         v
  ┌──────────────────────────────────────────────────────┐
  │ N = gridX * gridY * gridZ                            │  Total grid point count
  │                                                      │
  │ if N == 1:                                           │  Single point: direct call
  │   kernel(args, 0, 0, 0, 1, 1, 1)                     │
  │   return                                             │
  │                                                      │
  │ max_threads = OMP_NUM_THREADS or omp_get_max_threads │  Thread count decision
  │                                                      │
  │ if max_threads == 1:                                 │  Single thread: skip OMP overhead
  │   for i in 0..N: kernel(args, x, y, z, ...)          │
  │   return                                             │
  │                                                      │
  │ #pragma omp parallel for                             │  Multi-thread: OpenMP parallel
  │   schedule(static) num_threads(max_threads)          │
  │ for i in 0..N:                                       │
  │   kernel(args, x, y, z, gridX, gridY, gridZ)         │  Each grid point is independent
  └──────────────────────────────────────────────────────┘

  Grid Point Mapping:                                     Coordinate mapping
  ┌──────────────────────────────────────────────────────┐
  │ for z in 0..gridZ:                                   │
  │   for y in 0..gridY:                                 │
  │     for x in 0..gridX:                               │
  │       grid[z*gridY*gridX + y*gridX + x] = (x, y, z)  │
  │                                                      │
  │ kernel with tl.program_id(axis) get point            │
  │   axis=0 → x,  axis=1 → y,  axis=2 → z               │
  └──────────────────────────────────────────────────────┘

  16-Core Example:                                          16-core example
  ┌──────────────────────────────────────────────────────┐
  │ vector_add(n=16384, BLOCK_SIZE=1024)                 │
  │ grid = (16,)  →  16 grid points                      │
  │                                                      │
  │ OMP_NUM_THREADS=16:                                  │
  │   core  0: kernel(pid=0)  → arr[0:1024]              │  Each core processes 1 block
  │   core  1: kernel(pid=1)  → arr[1024:2048]           │
  │   ...                                                │
  │   core 15: kernel(pid=15) → arr[15360:16384]         │
  │                                                      │
  │ OMP_NUM_THREADS=4:                                   │
  │   core 0: pid=0,1,2,3     (schedule=static)          │  Each core processes 4 blocks
  │   core 1: pid=4,5,6,7                                │
  │   core 2: pid=8,9,10,11                              │
  │   core 3: pid=12,13,14,15                            │
  └──────────────────────────────────────────────────────┘
```

### OpenMP Support for riscv64 Cross-Compilation

During cross-compilation, `-fopenmp` is added by default (`compiler.py:_cross_build()`), so the
generated `.so` already contains OpenMP parallel code. It can be disabled via `TRITON_DISABLE_OPENMP=1`.

### qemu User-Mode Multi-Threading Support

`qemu-riscv64` user mode **fully supports pthread multi-threading**. Threads created by OpenMP
`pthread_create` are mapped to host machine threads, with each thread independently translating
and executing RISC-V instructions. OpenMP parallelism across multiple grid points functions
correctly under qemu-user.

```
  qemu Mode Comparison
  ┌──────────────────────────┬──────────────────────────┐
  │ qemu-riscv64             │ qemu-system-riscv64      │
  │ (User-mode)              │ (System-mode)            │
  ├──────────────────────────┼──────────────────────────┤
  │ Translate single process │ Emulate full hw system   │  Emulation granularity
  │ Share host Linux kernel  │ Run guest kernel         │  Kernel source
  │ pthread = host threads   │ vCPU = scheduled threads │  Threading model
  │ OpenMP parallel OK       │ OpenMP parallel OK       │  OpenMP support
  │ No NUMA / cache topology │ Configurable NUMA nodes  │  Memory topology
  │ Host memory model (TSO)  │ Emulated RVWMO           │  Memory ordering model
  │ -cpu max (ISA only)      │ -machine virt -cpu max   │  Startup parameters
  │ Startup <1s              │ Boot kernel ~10s+        │  Startup time
  └──────────────────────────┴──────────────────────────┘
```

What can and cannot be verified under qemu-user:

- **Multi-thread functional correctness**: OpenMP multi-threaded computation results are correct
- **Thread scheduling and synchronization**: pthread mutex / barrier semantics are correct
- **RVWMO memory ordering**: qemu-user inherits the host memory model (x86 TSO is stronger than RVWMO), bugs related to relaxed ordering may be masked
- **Real multi-core performance**: Translation overhead + host scheduling does not represent real RISC-V performance

```
  Multi-core Test Coverage
  ┌──────────────────────────────────┬──────┬───────────────────┐
  │ Dimension                        │ Done │ Note              │
  ├──────────────────────────────────┼──────┼───────────────────┤
  │ Kernel compile (with -fopenmp)   │  √   │ Cross-compile OK  │
  │ Single grid point correctness    │  √   │ qemu verified     │
  │ Multi grid point serial          │  √   │ OMP_THREADS=1     │
  │ Multi grid point parallel        │  √   │ qemu OMP_THREADS=N│  qemu-user multi-threading
  │ RVWMO memory order concurrency   │  x   │ Need real hw      │  Requires real hardware
  │ Real multi-core performance      │  x   │ Need real hw      │  Requires real hardware
  └──────────────────────────────────┴──────┴───────────────────┘

  Recommended Verification Hardware:                        Recommended verification hardware
  ┌──────────────────────────────────────────────────────┐
  │ SG2380      (64 core, RVV 1.0)                       │  Sophgo
  │ SpacemiT K1 ( 8 core, RVV 1.0)                       │  SpacemiT
  │ JH7110      ( 4 core, no RVV)                        │  StarFive (baseline)
  │ Milk-V Pioneer (64 core, no RVV)                     │  SG2042 (baseline)
  └──────────────────────────────────────────────────────┘
```

---

## Feature Mapping and Cross-Compilation

```
target_features                     GCC -march            Extension Behavior
--------------------------------- ---------------------- ---------------------
+m,+a,+f,+d,+c                    rv64gc                 baseline
+m,+a,+f,+d,+c,+v                 rv64gcv                RVV + SLEEF
+m,+a,+f,+d,+c,+zfbfmin           rv64gc_zfbfmin         BF16 hw path
+m,+a,+f,+d,+c,+zfh               rv64gc_zfh             FP16 hw path
+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin   rv64gcv_zfh_zfbfmin    all enabled
+m,+a,+f,+d,+c,+zzzz              rv64gc (warn+fallback) unknown safe fallback
```

```
Cross-Compilation Dataflow                               Description
─────────────────────────────────────────────────────────────

  compiler.py                    qemu_runner.py
  ┌──────────────────────┐       ┌──────────────────────┐
  │ _riscv_features_to_  │       │ _derive_march()      │  Derived from target_features
  │   march(features)    │       │ _needs_cpu_max()     │  Auto-add -cpu max with +v
  │                      │       │                      │
  │ _sanitized_riscv_    │       │ target_features ──┐  │
  │   features(features) │       │                   │  │
  │                      │       │ -march=rv64gcv <──┘  │
  │ _riscv_sleef_        │       │ -cpu max (if +v)     │
  │   available(options) │       └──────────────────────┘
  └──────────────────────┘

  _cross_build()
  ┌──────────────────────────────────────────────────┐
  │ riscv64-linux-gnu-gcc                            │   Cross-compiler
  │   -march={derived}                               │   Dynamically derived
  │   -mabi=lp64d                                    │
  │   -lm                                            │
  │   [-L$SLEEF_DIR -lsleef]  <── if SLEEF valid     │   Only when SLEEF is available
  │   [-lTritonCPURuntime]                           │
  └──────────────────────────────────────────────────┘

  CPUOptions.hash() env vars:
  ┌──────────────────────────────────────────────────┐
  │ TRITON_CPU_RISCV64_CC                            │   Compiler path
  │ TRITON_CPU_RISCV64_SYSROOT                       │   Sysroot path
  │ TRITON_CPU_RISCV64_RUNTIME_DIR                   │   Runtime library path
  │ TRITON_CPU_RISCV64_SLEEF_DIR   <── new           │   SLEEF library path (new)
  │ TRITON_CPU_RISCV64_QEMU                          │   qemu path
  │ TRITON_DISABLE_OPENMP                            │   Disable OpenMP
  └──────────────────────────────────────────────────┘
```

---

## ConvertDotToRVV Pass

```
                    DotOp: LHS[M,K] @ RHS[K,N] + ACC[M,N]
                                     │
                                     v
                     ┌──────────────────────────────────┐
                     │      isRvvCandidate()        │
                     │                              │
                     │  lhs/rhs/acc/res all f32     │    All element types must be
                     │  or f64?  rank == 2?         │    f32 or f64
                     └────────┬───────────┬─────────┘
                              │           │
                          yes │           │ no
                              v           v
                 ┌────────────────┐  ┌─────────────┐
                 │ convertRvv     │  │ ConvertDot  │     Unsupported types
                 │ Candidate()    │  │ Generic     │     fall back to generic path
                 │                │  │ (fallback)  │
                 │ for m in M:    │  └─────────────┘
                 │  for k in K:   │
                 │   Extract LHS  │
                 │   Broadcast    │
                 │   FMA w/ RHS   │
                 │  Insert row    │
                 └───────┬────────┘
                         │
                  LLVM RISC-V Backend                     LLVM auto-maps to RVV
                         │
                         v
                 ┌────────────────┐
                 │ vsetvli        │                       Vector length configuration
                 │ vle32.v/vle64  │                       Vector load
                 │ vfmadd.vf      │                       Scalar broadcast FMA
                 │ vse32.v/vse64  │                       Vector store
                 └────────────────┘

  Evidence:
  ┌───────────────────────────────────────────────┐
  │ Triton matmul +v:  1303 RVV instructions      │  +v produces 1303 RVV instructions
  │ Triton matmul base:   0 RVV instructions      │  Baseline produces 0
  │ qemu 256x256x128:  max_diff < 0.1             │  qemu correctness verification
  │ i8 tl.dot +v:      0 RVV FMA (correct skip)   │  Unsupported type correctly falls back
  └───────────────────────────────────────────────┘
```

---

## BF16 / FP16 Conditional Compilation

```
  _bf16_conversion_policy(arch, features)
  ┌───────────────────────────────────────────────────┐
  │                                                   │
  │  riscv64 + zfbfmin ──> promote=False              │  Hardware path: fcvt.bf16.s
  │                        decompose=False            │
  │                                                   │
  │  riscv64 w/o zfbfmin ──> promote=True             │  Fallback path: FP32 promotion
  │                          decompose=True           │
  └───────────────────────────────────────────────────┘

  _fp16_math_promotion_policy(arch, features)
  ┌───────────────────────────────────────────────────┐
  │                                                   │
  │  riscv64 + zfh ──> promote=False                  │  Hardware path: fadd.h
  │                                                   │
  │  riscv64 w/o zfh ──> promote=True                 │  Fallback path: FP32 promotion
  │                                                   │
  └───────────────────────────────────────────────────┘

  Assembly Verification (Triton end-to-end):
  ┌───────────────────────────────────────────────────┐
  │ BF16 baseline:  no zfbfmin attr             PASS  │  Baseline has no extension marker
  │ BF16 baseline:  no fcvt.s.bf16/fcvt.bf16.s  PASS  │  Baseline has no hw instructions
  │ BF16 +zfbfmin:  has zfbfmin attr            PASS  │  Extension marker present
  │ BF16 +zfbfmin:  has fcvt.s.bf16 AND bf16.s  PASS  │  Bidirectional conversion instructions
  │ FP16 baseline:  no fadd.h                   PASS  │  Baseline has no half-precision add
  │ FP16 +zfh:      has fadd.h                  PASS  │  Half-precision add present
  │ qemu BF16 baseline + zfbfmin correctness    PASS  │  qemu correctness
  │ qemu FP16 baseline + zfh correctness        PASS  │  qemu correctness
  └───────────────────────────────────────────────────┘
```

---

## libsleef RVVM1 Integration

```
  SLEEF Availability Validation (9 steps):                   9-step availability check
  ┌───────────────────────────────────────────────────────┐
  │ 1. target_arch == "riscv64"                           │
  │ 2. sanitized features contain "v"                     │  Requires RVV
  │ 3. TRITON_CPU_RISCV64_SLEEF_DIR is set                │
  │ 4. libsleef.a exists at path                          │
  │ 5. riscv64-linux-gnu-nm available                     │  Requires cross nm
  │ 6. nm --defined-only succeeds                         │
  │ 7. 4 required RVVM1 symbols defined (T/t):            │  Must be defined symbols
  │    Sleef_sinfx_u10rvvm1                               │
  │    Sleef_cosfx_u10rvvm1                               │
  │    Sleef_expfx_u10rvvm1                               │
  │    Sleef_logfx_u10rvvm1                               │
  │ 8. readelf -h available and succeeds                  │  Must be available
  │ 9. ALL Machine: lines are RISC-V                      │  Reject mixed architectures
  └───────────┬──────────────────────────┬────────────────┘
              │                          │
          all pass                   any fail
              v                          v
  ┌────────────────────┐   ┌────────────────────┐
  │ MathToVecLib       │   │ MathToLibm         │        Fall back to libm
  │ RVVM1 name gen     │   │ libm fallback      │
  │                    │   │                    │
  │ Sleef_sinfx_       │   │ sinf / sin         │
  │   u10rvvm1         │   │ cosf / cos         │
  │                    │   │ expf / exp         │
  │ _cross_build:      │   │ logf / log         │
  │   -lsleef          │   │                    │
  └────────────────────┘   └────────────────────┘

  Fallback Scenarios:                                        Fallback scenario coverage
  ┌───────────────────────────────────────────────────────┐
  │ Scenario               │ Math Lib │ Status            │
  │────────────────────────│──────────│───────────────────│
  │ rv64gc (no +v)         │ libm     │ gate: no +v       │  No +v
  │ rv64gcv, valid SLEEF   │ SLEEF    │ full dispatch     │  Normal dispatch
  │ rv64gcv, no SLEEF_DIR  │ libm     │ gate: no dir      │  Directory not set
  │ rv64gcv, malformed     │ libm     │ gate: nm fails    │  Malformed file
  │ rv64gcv, wrong arch    │ libm     │ gate: readelf     │  Architecture mismatch
  │ rv64gcv, mixed archive │ libm     │ gate: per-member  │  Mixed archive
  │ rv64gcv, undef-only    │ libm     │ gate: --defined   │  Undefined symbols only
  └───────────────────────────────────────────────────────┘
```

---

## Test Framework

```
  Test Hierarchy                                          Test hierarchy
  ════════════════════════════════════════════════════════════════

  test_qemu_extensions.py  (27 tests)                     qemu extension verification
  ├── RVV/Zfh/Zfbfmin/Zvfh micro-programs on -cpu max     Micro-program forward tests
  ├── SIGILL on v=false                                   Reverse tests (SIGILL)
  ├── max / rv64 / rva23u64 / rv64,v=true,zfh=true        CPU model matrix
  └── GCC -march string validation                        GCC validity checks

  test_backend.py  (61 tests + 14 subtests)               Backend unit tests
  ├── target option parsing (features/fallback/deps)      Option parsing
  ├── BF16/FP16 policy unit tests                         Policy tests
  ├── feature sanitization (_sanitized_riscv_features)    Feature sanitization
  ├── GCC assembly extension markers                      Assembly markers
  ├── cross-compile ELF validation                        ELF validation
  └── cache-key env var coverage                          Cache key tests

  test_parametric.py  (1170 tests + 30 RVV)               Parametric matrix
  ├── 202 operators x 5 shapes (1/32/128/1024/4096)       Operators x shapes
  │   ├── float arith:  f32/f64 add/sub/mul/div/neg/fma
  │   ├── int arith:    i8/i16/i32/i64 x 9 ops
  │   ├── unsigned:     u8/u16/u32/u64 x 7 ops
  │   ├── libm:         36 unary + 10 binary funcs
  │   ├── intrinsics:   ctpop/ctlz/cttz/smin/smax/bswap
  │   ├── conversions:  26 pairs (signed/unsigned/float)
  │   ├── reductions:   f32/f64/i8-i64 reduce_sum
  │   ├── BF16:         add/sub/mul/neg + cvt (bfloat16)  bfloat16 bit operations
  │   └── FP16:         add/sub/mul/neg/fabs
  ├── 30 RVV VP-intrinsic tests (@pytest.mark.rvv)        Scalable vector tests
  │   ├── scalable vector IR + stripmine loop             VP intrinsic
  │   ├── asm RVV assertion (vsetvli/vle/vse/vfadd)       Assembly assertions
  │   └── qemu -cpu max correctness                       qemu correctness
  └── @pytest.mark.slow for n=4096                        Slow test marker

  test_triton_pipeline.py  (75 tests)                      Triton end-to-end
  ├── Triton end-to-end compilation:
  │   ├── RVV: vector_add / matmul asm + qemu             RVV assembly + execution
  │   ├── BF16: baseline / +zfbfmin asm + qemu            BF16 dual-path
  │   ├── FP16: baseline / +zfh asm + qemu                FP16 dual-path
  │   └── i8 tl.dot unsupported type fallback             Type fallback
  ├── OpenMP multi-thread (vector_add/softmax/layernorm)  Multi-thread correctness
  │   ├── num_threads=1,2,4,8 parametrized                Thread count parametrized
  │   └── exact cross-thread bitwise equality             Bitwise equality
  ├── Model fragments (softmax/layernorm/MLP):            Model fragments
  │   ├── Softmax: baseline/RVV/OMP/all-inf/no-SLEEF      Single-pass row reduction
  │   │   ├── non-power-of-2 cols (n=100)                 Boundary handling
  │   │   ├── baseline vs RVV direct comparison           Dual-path comparison
  │   │   └── RVV asm + SLEEF dispatch verification       Assembly verification
  │   ├── LayerNorm: baseline/multipass/RVV/OMP           Multi-pass reduction
  │   │   ├── single-pass (N=BLOCK) + multi-pass (N>BLOCK) Single/multi-pass
  │   │   ├── baseline vs RVV (Y + Mean + Rstd)           Three-output comparison
  │   │   └── non-power-of-2 BLOCK_SIZE rejected          Compile-time rejection
  │   └── MLP: matmul→GELU→matmul (3 .so dlopen)         Multi-kernel composition
  │       ├── baseline + RVV end-to-end correctness       End-to-end correctness
  │       ├── dimension mismatch → RuntimeError            Dimension mismatch
  │       └── invalid .so / wrong symbol → RuntimeError   Invalid library/symbol
  ├── Negative tests (missing compiler/qemu/timeout)      Negative infrastructure tests
  ├── SLEEF RVVM1 (sin/cos/exp/log x dispatch/qemu)       Math functions
  ├── invalid library fallback (malformed/wrong-arch)     Invalid library fallback
  └── no-+v link-command capture (_cross_build proof)     Link command capture

  test_ops.py  (26 tests)                                 Original operator verification
  └── LLVM IR operator smoke (f32/i32/f64 cross+qemu)
```

---

## Model Fragment Test Architecture

Arranged in increasing order of Triton feature complexity, with each stage introducing exactly one new computational paradigm:

```
  Model Fragment Progression                              Increasing complexity
  ════════════════════════════════════════════════════════════════

  Stage 1: Softmax (single-pass row reduction)            Single-pass row reduction
  ┌──────────────────────────────────────────────────────┐
  │ Triton ops: tl.max + tl.exp + tl.sum                 │
  │ Grid: 1D (one program per row)                       │
  │ Kernel: 18 lines from 02-fused-softmax-cpu.py        │
  │                                                      │
  │ QemuRunner: run_softmax() + run_softmax_omp()        │
  │ C driver: 1D grid loop, row-stride I/O               │
  │                                                      │
  │ Tests: 10 (3 baseline + 2 RVV + 3 asm/SLEEF + 2 OMP) │
  │ Edge cases: all-inf→uniform, non-pow2 cols (n=100)   │
  │ Precision: atol=1e-4, rtol=1e-4                      │
  └──────────────────────────────────────────────────────┘
          │
          v
  Stage 2: LayerNorm (multi-pass reduction)               Multi-pass reduction
  ┌──────────────────────────────────────────────────────┐
  │ Triton ops: loop + tl.sum (mean) + tl.sum (var)      │
  │             + tl.sqrt + weight/bias transform        │
  │ Grid: 1D (one program per row)                       │
  │ Kernel: 30 lines from 05-layer-norm.py               │
  │                                                      │
  │ QemuRunner: run_layernorm_fwd()                      │
  │             + run_layernorm_fwd_omp()                │
  │ C driver: 6 data pointers (X,Y,W,B,Mean,Rstd)        │
  │                                                      │
  │ Tests: 7 (baseline + multipass + RVV + OMP×2         │
  │          + baseline-vs-RVV + non-pow2 rejected)      │
  │ Multi-pass: N=256, BLOCK_SIZE=64 (4 iterations)      │
  │ Precision: atol=1e-3, rtol=1e-3                      │
  └──────────────────────────────────────────────────────┘
          │
          v
  Stage 3: MatMul (2D grid + tl.dot)                      Already tested
  ┌──────────────────────────────────────────────────────┐
  │ (Already tested via test_rvv_matmul_*)               │
  └──────────────────────────────────────────────────────┘
          │
          v
  Stage 4: MLP (multi-kernel composition)                 Multi-kernel composition
  ┌──────────────────────────────────────────────────────┐
  │ Kernels: matmul1.so + gelu.so + matmul2.so           │  3 independent .so files
  │ Flow: X[M,K] @ W1[K,H] → GELU → @W2[H,N]             │
  │                                                      │
  │ QemuRunner: run_mlp()                                │
  │ C driver: 3x dlopen, 3x dlsym, goto cleanup          │
  │ Input: 6-int shape header + tensor data              │
  │ Validation: dimension chain (x_k==w1_k, w1_h==w2_h)  │
  │                                                      │
  │ Tests: 6 (baseline + RVV + invalid .so               │
  │          + wrong gelu/mm2 symbol + dim mismatch)     │
  │ Precision: atol=0.1, rtol=1e-2                       │
  └──────────────────────────────────────────────────────┘

  Cross-cutting Dimensions:                               Cross-cutting verification dimensions
  ┌──────────────────────────────────────────────────────┐
  │ RVV dual-path: baseline rv64gc vs +v for each stage  │  Dual-path
  │ OpenMP: softmax + layernorm exact thread equality    │  Multi-thread consistency
  │ Negative: missing compiler/qemu/symbol/timeout/dims  │  Negative coverage
  │ SLEEF: dispatch when available, libm fallback        │  Math library conditional dispatch
  └──────────────────────────────────────────────────────┘
```

---

## Acceptance Criteria Status

| AC   | Status | Key Evidence |
|------|--------|--------------|
| AC-1 | Pass    | 27 qemu extension tests (max/rv64/rva23u64/SIGILL/zvfh) |
| AC-2 | Pass    | Dynamic -march mapping + unknown feature fallback + dependency validation + GCC verification |
| AC-3 | Pass    | BF16 baseline FP32 promotion + zfbfmin fcvt instructions + qemu correctness |
| AC-4 | Pass    | FP16 baseline FP32 promotion + zfh fadd.h instructions + qemu correctness |
| AC-5 | Pass    | ConvertDotToRVV 170 LOC + 1303 RVV instructions + matmul qemu |
| AC-6 | Pass    | SLEEF RVVM1 symbol generation + 9-step validation chain + sin/cos/exp/log qemu |
| AC-7 | Pass    | 1200 parametric tests (202 operators x 5 shapes) + 30 RVV + BF16/FP16 |
| AC-8 | Pass    | QemuRunner dynamic march + cache key (including SLEEF_DIR) |
| AC-9 | Pass    | test_opt 2 passed + test_math 1656 passed + riscv64 1319 passed |

---

## Key Metrics

| Metric | Value |
|--------|-------|
| New lines of code | ~4,200 |
| Modified files | 22 |
| New C++ (ConvertDotToRVV) | 187 LOC |
| New Python tests | ~3,600 LOC |
| New documentation | ~600 LOC |
| Total riscv64 tests | 1,352 (including conditional skips) |
| x86 test_math passed | 1,656 |
| Parametric operators | 202 |
| RVV VP-intrinsic tests | 30 |
| Model fragment tests | 32 (softmax 10 + layernorm 7 + MLP 6 + negative 9) |
| QemuRunner methods | 9 (vector_add x3 + softmax x2 + layernorm x2 + matmul + mlp) |
| RLCR iteration rounds | 25 (19 base + 6 model fragments) |

---

## Environment Variable Reference

| Variable | Purpose | Default |
|----------|---------|---------|
| `TRITON_CPU_RISCV64_CC` | Cross-compiler | Auto-detected |
| `TRITON_CPU_RISCV64_SYSROOT` | Sysroot path | None |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | libTritonCPURuntime.so | None |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | Cross-compiled SLEEF library (containing libsleef.a) | None (falls back to libm) |
| `TRITON_CPU_RISCV64_QEMU` | qemu path | Auto-detected |
| `TRITON_DISABLE_OPENMP` | Disable OpenMP multi-core parallelism | Unset (enabled) |
| `OMP_NUM_THREADS` | OpenMP parallel thread count | System core count |

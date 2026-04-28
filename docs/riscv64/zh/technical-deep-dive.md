# Triton CPU 后端 RISC-V 64 技术深度剖析

> 目标读者：具备 LLVM 后端开发经验（熟悉 LLVM IR、SelectionDAG、指令选择、寄存器分配）、了解 GCC/Clang 交叉编译工具链和 RISC-V ISA/RVV 向量扩展基础、对 MLIR 概念有高层次认知，但不了解 Triton 的工程师。

---

## 1. Triton 是什么

### 1.1 Triton 与 CUDA 的关系

Triton 是由 OpenAI 开发的一种开源编程语言及编译器，专门用于编写高性能的并行计算 kernel。它与 CUDA 的关系类似于"更高层次的 DSL 前端"：

| 维度 | CUDA | Triton |
|------|------|--------|
| 编程粒度 | 线程级（每个线程操作标量） | 块级（每个 program 操作一个 tile/block 的数据） |
| 内存管理 | 显式管理 shared memory、寄存器 | 编译器自动决定内存层次 |
| 向量化 | 程序员手动或依赖编译器 | 编译器自动向量化 |
| 目标硬件 | NVIDIA GPU | GPU（NVIDIA/AMD）+ CPU |

Triton 的核心思想是：程序员只需表达"对一个 block 的数据做什么运算"，具体如何调度到硬件线程、如何利用向量指令、如何管理缓存——全部由编译器决定。

### 1.2 为什么需要 CPU 后端

GPU 后端是 Triton 的原生目标，但 CPU 后端的存在有以下价值：

1. **开发调试**：在没有 GPU 的机器上开发和调试 Triton kernel
2. **通用部署**：在边缘设备、嵌入式系统、RISC-V 服务器上运行相同的 kernel 代码
3. **性能基线**：为 GPU kernel 提供 CPU 参考实现，用于正确性验证
4. **新架构验证**：RISC-V 生态正在快速发展，CPU 后端使 Triton 成为 RISC-V 向量计算的编译前端

### 1.3 Triton kernel 的编程模型

以一个简单的 vector add kernel 为例：

```python
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    # program_id(0) 返回当前 program 实例在第 0 维的索引
    pid = tl.program_id(0)

    # 计算本 block 处理的元素偏移
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 越界保护 mask
    mask = offsets < n_elements

    # 带 mask 的向量加载
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 向量存储
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

关键概念：

- **`tl.program_id(axis)`**：类似 CUDA 的 `blockIdx.x`。每个 program 实例拥有一个唯一的 `(pid0, pid1, pid2)` 三维索引。
- **Grid**：所有 program 实例的总数，类似 CUDA 的 grid 维度 `(gridX, gridY, gridZ)`。
- **Block（tile）**：每个 program 实例处理的数据块大小，由 `tl.constexpr` 参数在编译时确定。
- **`tl.arange(0, N)`**：生成一个 `[0, 1, ..., N-1]` 的向量常量，类似 LLVM IR 中的 `<i32 0, i32 1, ...>`。
- **`tl.load / tl.store`**：带 mask 的向量内存访问，在 CPU 后端最终映射到 LLVM 的 `llvm.masked.load / llvm.masked.store` 或 select + load。

### 1.4 与 LLVM 后端的类比

对于 LLVM 后端开发者，可以这样理解 Triton 的定位：

```
传统编译器：   C/C++ → Clang AST → LLVM IR → SelectionDAG → MachineInstr → MCInst → ASM
Triton CPU：   Python DSL → TTIR → TTCIR → TTTCIR → LLVM MLIR → LLVM IR → ASM → .so
```

Triton 本质上是一个**领域特定的编译前端**，它：
- 将 Python 级别的 DSL 编译为自己的 IR（TTIR）
- 经过一系列特化 pass 转换到目标相关的 IR
- 最终通过 MLIR-to-LLVM 的标准路径落地到 LLVM IR
- 由 LLVM 完成指令选择、寄存器分配、机器代码生成

区别在于，Triton IR 原生就是**向量化、块级并行**的，而 LLVM IR 通常从标量语义开始。

---

## 2. 编译流水线详解

### 2.1 完整 IR 变换链路

```
Python AST
    │  triton.jit 装饰器 + ASTSource
    ▼
  TTIR          (Triton IR - 硬件无关的高层 IR)
    │  make_ttir()
    ▼
  TTCIR         (Triton CPU IR - CPU 概念引入)
    │  make_ttcir()
    ▼
  TTTCIR        (Target Triton CPU IR - 目标架构特化)
    │  make_tttcir()
    ▼
  LLVM MLIR     (LLVM Dialect in MLIR)
    │  make_llir()  前半段
    ▼
  LLVM IR       (标准 LLVM IR 文本)
    │  make_llir()  后半段（MLIR→LLVM IR 转换 + LLVM 优化）
    ▼
  ASM           (汇编文本，如 RISC-V 汇编)
    │  make_asm()
    ▼
  .so           (共享库二进制)
    │  make_so()  本地编译或交叉编译
    ▼
  [运行时加载]
```

### 2.2 各阶段详细 pass 列表

以下直接从 `third_party/cpu/backend/compiler.py` 中提取。

#### 阶段 1：`make_ttir()` — 硬件无关优化

```python
passes.common.add_inliner(pm)           # 函数内联
passes.ttir.add_combine(pm)             # Triton IR 组合优化
passes.common.add_canonicalizer(pm)     # MLIR 标准规范化
passes.ttir.add_reorder_broadcast(pm)   # 广播操作重排
passes.common.add_cse(pm)              # 公共子表达式消除
passes.common.add_licm(pm)            # 循环不变代码外提
passes.common.add_symbol_dce(pm)       # 死符号消除
```

这个阶段与 GPU 后端共享，类似于 LLVM 中 `-O2` 通用的中端优化。

#### 阶段 2：`make_ttcir()` — TTIR 到 CPU IR 转换

```python
cpu.passes.ttcpuir.add_scalarize(pm, True)              # 标量化部分操作
cpu.passes.ttcpuir.add_convert_memory_ops(pm, True)      # tl.load/tl.store → memref 操作
cpu.passes.ttcpuir.add_convert_ptr_ops(pm)               # 指针运算转换
cpu.passes.ttcpuir.add_convert_elementwise_ops(pm)       # 逐元素操作（加减乘除）
cpu.passes.ttcpuir.add_convert_elem_manip_ops(pm)        # 元素操纵（reshape, broadcast）
cpu.passes.ttcpuir.add_convert_dot_op(pm)                # tl.dot → cpu::DotOp
cpu.passes.ttcpuir.add_convert_histogram_op(pm)          # 直方图操作
cpu.passes.ttcpuir.add_convert_reduction_op(pm, True, False)  # tl.sum/tl.max → 规约
cpu.passes.ttcpuir.add_convert_scan_op(pm)               # 前缀扫描操作
cpu.passes.ttcpuir.add_convert_cf_ops(pm)                # 控制流转换
cpu.passes.ttcpuir.add_convert_atomic_ops(pm)            # 原子操作
cpu.passes.ttcpuir.add_convert_debug_ops(pm)             # 调试操作
passes.common.add_cse(pm)                                # CSE 清理
passes.common.add_symbol_dce(pm)
passes.common.add_canonicalizer(pm)
```

这是 Triton 特有操作到 CPU 语义的映射。例如 `tl.load` 的 mask 语义在这里被展开为条件向量加载。

#### 阶段 3：`make_tttcir()` — 目标架构特化

这是 RISC-V 特化的核心阶段，依据架构和扩展特征选择不同的 pass：

```python
cpu.passes.ttcpuir.add_triton_cpu_canonicalizer(pm)    # CPU IR 规范化
cpu.passes.ttcpuir.add_optimize_masks(pm)              # mask 优化
passes.common.add_canonicalizer(pm)

# --- 架构特化的 DotOp 转换（按优先级排列）---

# Intel AMX（x86, 有 amx-tile 特征时）
# cpu.passes.ttcpuir.add_convert_dot_to_amx(pm, ...)

# x86 AVX512 FMA
# cpu.passes.ttcpuir.add_convert_dot_to_fma(pm)

# *** RISC-V RVV（riscv64, 有 +v 特征时）***
if arch == "riscv64" and "v" in features:
    cpu.passes.ttcpuir.add_convert_dot_to_rvv(pm)

# 通用回退（所有架构都会注册）
cpu.passes.ttcpuir.add_convert_dot_generic(pm)

# --- 数据类型转换策略 ---
# BF16/FP16 条件编译（见 4.3 节）
cpu.passes.ttcpuir.add_convert_unsupported_ops(pm, ...)
cpu.passes.ttcpuir.add_decompose_fp_conversions(pm, ...)
```

#### 阶段 4：`make_llir()` — 到 LLVM IR 的降级

```python
# TritonCPU IR → LLVM Dialect (MLIR)
cpu.passes.ttcpuir.add_lower_vector_multi_dim(pm)   # 多维向量展平
cpu.passes.ttcpuir.add_expand_strided_metadata(pm)   # stride 元数据展开
cpu.passes.ttcpuir.add_vector_to_scf(pm, True, 1, False)  # vector → scf 循环
cpu.passes.ttcpuir.add_lower_affine(pm)              # affine → 标准
passes.convert.add_scf_to_cf(pm)                     # scf → cf（控制流）
passes.convert.add_index_to_llvmir(pm)               # index → LLVM

# *** Triton 特有操作的 LLVM 转换 ***
cpu.passes.ttcpuir.add_func_op_to_llvmir(pm)         # tt::FuncOp → LLVM::FuncOp
                                                       #（这里追加 6 个 program id 参数）
cpu.passes.ttcpuir.add_program_id_to_llvmir(pm)      # GetProgramIdOp → 函数参数读取
cpu.passes.ttcpuir.add_memory_op_to_llvmir(pm)       # 内存操作到 LLVM
cpu.passes.ttcpuir.add_atomic_ops_to_llvmir(pm)      # 原子操作到 LLVM
cpu.passes.ttcpuir.add_debug_ops_to_llvmir(pm)       # 调试操作到 LLVM

# *** 数学库派发 ***
# 对于 riscv64+v：SLEEF RVVM1 向量化数学函数
# 对于 x86 AVX512：libmvec 或 SLEEF
cpu.passes.ttcpuir.add_math_to_vec_lib(pm, vec_lib, features)

passes.convert.add_math_to_llvmir(pm)                # math dialect → LLVM intrinsics
cpu.passes.ttcpuir.add_math_to_libm(pm)              # 剩余 math → libm 函数调用
cpu.passes.ttcpuir.add_vector_to_llvmir(pm, fast_math, arch)  # vector → LLVM
cpu.passes.ttcpuir.add_memref_to_llvmir(pm)           # memref → LLVM
passes.convert.add_reconcile_unrealized(pm)            # 消除类型转换占位
passes.convert.add_arith_to_llvmir(pm)                 # arith → LLVM
cpu.passes.ttcpuir.add_func_to_llvmir(pm)             # func → LLVM
cpu.passes.ttcpuir.add_ub_to_llvmir(pm)               # UB → LLVM

# LLVM MLIR → LLVM IR（纯 LLVM 世界）
llvm.to_module(mod, context)
# 对于交叉编译：
llvm.set_target(llvm_mod, target_triple, target_cpu, target_features)
llvm.optimize_module(llvm_mod, OPTIMIZE_O3, target_cpu, target_features, ...)
```

#### 阶段 5：`make_asm()` — LLVM IR 到汇编

```python
# 交叉编译场景
llvm.translate_to_asm(src, target_triple, target_cpu, target_features, ...)

# 本地编译场景
llvm.translate_to_host_asm(src, ...)
```

此阶段调用 LLVM 的 `TargetMachine::addPassesToEmitFile()`，走完整的 LLVM 后端流水线：
- SelectionDAG / GlobalISel
- 指令选择
- 寄存器分配
- 指令调度
- MC 层代码发射

#### 阶段 6：`make_so()` — 汇编到共享库

```python
# 交叉编译路径：调用 riscv64-linux-gnu-gcc
_cross_build("kernel", asm_path, tmpdir, options)

# 本地编译路径：调用宿主 gcc/clang
_build("kernel", asm_path, tmpdir, lib_dirs, include_dirs, libs, ccflags)
```

### 2.3 与 LLVM 后端开发者的思维映射

```
LLVM 后端开发者熟悉的链路：
    IR → SelectionDAG → MachineInstr → MCInst → ASM

Triton CPU 对应的链路：
    TTIR → TTCIR → TTTCIR  ←  "前端 + 中端优化"（类比 Clang → LLVM IR 优化 pass）
    TTTCIR → LLVM MLIR     ←  "IR 降级"（类比 LLVM IR → SelectionDAG）
    LLVM IR → ASM → .so    ←  "后端代码生成"（直接复用 LLVM 后端）

关键差异：
    - Triton 的中端操作对象是"向量 tile"而非"标量值"
    - LLVM 后端的向量化由 SLP/LoopVectorizer 完成；Triton 中，数据天然就是向量化的
    - Triton 的 ConvertDotToRVV 类似于 LLVM 中的 CustomLowering for ISD::FMA
```

---

## 3. Triton IR 到 LLVM IR 的映射

### 3.1 `tl.load` / `tl.store` → LLVM 加载/存储

Triton 的内存操作天然支持 mask（越界保护）：

```python
x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
```

在 CPU 后端的 `make_ttcir()` 阶段，`add_convert_memory_ops` pass 将其转换为：

```
// 带 mask 时 → LLVM masked load intrinsic
%result = call <N x float> @llvm.masked.load.vNf32.p0(
    ptr %addr,
    i32 alignment,
    <N x i1> %mask,
    <N x float> %passthru    // other=0.0 对应 zeroinitializer
)
```

不带 mask 时直接变成普通的 LLVM `load` 指令。在 RISC-V 后端，`llvm.masked.load` 最终由 LLVM 的 RVV 后端降级为 `vle32.v` + `vmerge` 或基于 mask 的条件加载指令。

### 3.2 `tl.dot` → 循环 + FMA（ConvertDotToRVV）

`tl.dot(a, b)` 是矩阵乘法的核心算子。在 `make_tttcir()` 阶段，它按以下优先级被转换：

1. **ConvertDotToAMX**（x86 AMX 扩展）
2. **ConvertDotToFMA**（x86 AVX512）
3. **ConvertDotToRVV**（RISC-V RVV，本节重点）
4. **ConvertDotGeneric**（通用回退，展开为标量循环）

ConvertDotToRVV 将一个 `cpu::DotOp`（形状 `[M, K] x [K, N] → [M, N]`）展开为：

```cpp
// 对于 M=4, K=4, N=16 的情况
for (m = 0; m < M; m++) {
    accRow[m] = vector.extract acc[m]       // 提取累加器的一行 <N x f32>
}
for (m = 0; m < M; m++) {
    for (k = 0; k < K; k++) {
        lhsElem = vector.extract lhs[m, k]   // 提取标量 f32
        lhsSplat = vector.broadcast lhsElem   // 广播为 <N x f32>
        rhsRow = vector.extract rhs[k]        // 提取 <N x f32>
        accRow[m] = vector.fma(lhsSplat, rhsRow, accRow[m])  // FMA
    }
}
```

这段 MLIR 最终经过 LLVM 后端变为 RVV 指令：

```asm
    vsetvli  a0, zero, e32, m1, ta, ma    # 设置向量长度
    vle32.v  v8, (a1)                       # 加载 rhs 行
    vfmacc.vf v16, fa0, v8                 # 标量 * 向量 + 累加
```

**重要限制**：ConvertDotToRVV 目前只支持 `f32` 和 `f64` 类型。对于 `i8` 等整数类型，该 pass 会跳过（`isSupportedRvvFloat()` 返回 false），回退到 ConvertDotGeneric。

### 3.3 `tl.program_id` → 函数参数

这是 CPU 后端与 GPU 后端最核心的差异之一。在 GPU 上，`program_id` 对应硬件的 block index 寄存器；在 CPU 上，它变成了**函数参数**。

在 `make_llir()` 的 `add_func_op_to_llvmir` pass 中，`FuncOpConversion::amendProgramIdArgs()` 向每个 kernel 函数追加 6 个参数：

```cpp
// 原始函数签名：void kernel(float* x, float* y, float* out, int n)
// 追加后：void kernel(float* x, float* y, float* out, int n,
//                     int32_t pid0, int32_t pid1, int32_t pid2,
//                     uint32_t gridX, uint32_t gridY, uint32_t gridZ)
amendedInputTy.push_back(i32_ty);     // pid0
amendedInputTy.push_back(i32_ty);     // pid1
amendedInputTy.push_back(i32_ty);     // pid2
amendedInputTy.push_back(ui32_ty);    // gridX
amendedInputTy.push_back(ui32_ty);    // gridY
amendedInputTy.push_back(ui32_ty);    // gridZ
```

`GetProgramIdOpConversion` 将 `tl.program_id(axis)` 替换为对函数参数的直接读取：

```cpp
// Utility.cpp
Value getProgramId(FunctionOpInterface funcOp, int axis) {
    auto args = funcOp.getArguments();
    // 倒数第 6 个到倒数第 4 个参数是 pid0, pid1, pid2
    auto argIdx = args.size() - 6 + axis;
    return args[argIdx];
}

Value getNumPrograms(FunctionOpInterface funcOp, int axis) {
    auto args = funcOp.getArguments();
    // 倒数第 3 个到最后一个参数是 gridX, gridY, gridZ
    auto argIdx = args.size() - 3 + axis;
    return args[argIdx];
}
```

### 3.4 `tl.arange` → 向量常量

```python
offsets = tl.arange(0, 32)
```

被编译为一个 LLVM IR 向量常量：

```llvm
<32 x i32> <i32 0, i32 1, i32 2, ..., i32 31>
```

当与 `pid * BLOCK_SIZE` 相加时，优化后变为：

```llvm
%base = mul i32 %pid, 32
%offsets = add <32 x i32> splat(%base), <0, 1, 2, ..., 31>
```

### 3.5 `tl.exp` / `tl.sin` → math dialect → SLEEF / libm

数学函数的编译路径经历三层降级：

```
tl.exp(x)
  → math::ExpOp (MLIR math dialect)
    → [MathToVecLib pass]
      → 如果是 riscv64+v 且 SLEEF 可用：
          func.call @Sleef_expfx_u10rvvm1(%vec)   # SLEEF RVVM1 向量化版本
      → 如果是 riscv64+v 但 SLEEF 不可用：
          [math_to_llvmir pass]
            → llvm.exp intrinsic（由 LLVM 后端展开为标量循环 + libm 调用）
      → 如果是 riscv64 无 +v：
          [math_to_libm pass]
            → func.call @expf(%scalar)             # 标量 libm
```

`MathToVecLibPass` 的 SLEEF RVVM1 分支使用特殊的命名约定：

```cpp
// SleefNameGenerator for RVV：
// "Sleef_" + baseName + ("f" for f32 | "d" for f64) + "x" + ulpSuffix + "rvvm1"
// 例如：Sleef_expfx_u10rvvm1  = exp, f32, ulp<10, rvvm1 向量寄存器组
```

RVVM1 表示 SLEEF 使用 LMUL=1 的 RVV 向量寄存器组，这是一种与向量长度无关（VLA）的 ABI。

### 3.6 Reduction ops（`tl.sum`, `tl.max`）→ 向量规约

```python
row_max = tl.max(row, axis=0)
total = tl.sum(values, axis=0)
```

在 `make_ttcir()` 的 `add_convert_reduction_op` pass 中被转换为 MLIR 的 `vector.reduction` 操作，最终映射到 LLVM 的向量规约 intrinsic：

```llvm
; tl.sum → llvm.vector.reduce.fadd
%sum = call float @llvm.vector.reduce.fadd.v32f32(float 0.0, <32 x float> %vec)

; tl.max → llvm.vector.reduce.fmax
%max = call float @llvm.vector.reduce.fmax.v32f32(<32 x float> %vec)
```

在 RISC-V 后端，这些被降级为 RVV 的 `vfredosum.vs` / `vfredmax.vs` 指令。

---

## 4. RISC-V 目标特化

### 4.1 ConvertDotToRVV pass 的工作原理

该 pass 位于 `third_party/cpu/lib/TritonCPUTransforms/ConvertDotOp/ConvertDotToRVV.cpp`，是 RISC-V 上 `tl.dot` 的核心优化。

**匹配条件**（`isRvvCandidate`）：
1. 输入必须是 2D 向量（`rank == 2`）
2. 所有元素类型必须是 `f32` 或 `f64`（`isSupportedRvvFloat`）
3. 不要求特定的 shape 大小

**转换策略**（`convertRvvCandidate`）：

给定 `C[M,N] += A[M,K] * B[K,N]`，生成如下 MLIR 操作序列：

```
// 1. 提取累加器的每一行
for m in 0..M:
    accRow[m] = vector.extract C, [m]        // <N x f32>

// 2. 外积累加
for m in 0..M:
    for k in 0..K:
        scalar = vector.extract A, [m, k]     // f32
        splat  = vector.broadcast scalar → <N x f32>
        row_b  = vector.extract B, [k]        // <N x f32>
        accRow[m] = vector.fma(splat, row_b, accRow[m])

// 3. 写回结果
for m in 0..M:
    result = vector.insert accRow[m], result, [m]
```

这个模式的关键优势是：**每次 FMA 操作都是行级向量操作**，LLVM 后端可以直接映射到 RVV 的 `vfmacc.vf` 指令（标量-向量 FMA），无需额外的向量 shuffle。

**环回累加器优化**：`isLoopCarriedAcc()` 检测累加器是否在循环中被反复更新（如 matmul 的 K 维循环），如果是，累加器值可以保持在寄存器中，避免重复 load/store。

### 4.2 SLEEF RVVM1 数学库集成

SLEEF（SIMD Library for Evaluating Elementary Functions）为 RVV 提供了向量化的数学函数实现。集成涉及三个层面：

**编译时 pass 层（MathToVecLib.cpp）**：

当 `isRvv == true` 时，`populateSleefRvvPatterns()` 注册了 26 个数学函数的 RVVM1 变体：

```cpp
// 每个函数都使用 SleefNameGenerator("name", ulp, /*rvvm1=*/true)
populatePatternsForOp<math::SinOp>(patterns, gen("sin"), ...);
populatePatternsForOp<math::CosOp>(patterns, gen("cos"), ...);
populatePatternsForOp<math::ExpOp>(patterns, gen("exp"), ...);
// ... 共 26 个数学操作
```

RVVM1 的名称生成规则：
```
Sleef_sinfx_u10rvvm1    → sin, f32, ulp<=10, rvvm1
Sleef_cosdx_u10rvvm1    → cos, f64, ulp<=10, rvvm1
Sleef_ceilfx_u00rvvm1   → ceil, f32, 忠实舍入, rvvm1
```

与固定宽度向量的 SLEEF 不同（如 `Sleef_sinf4` 表示 4 个 float），RVVM1 变体使用可缩放向量类型，LLVM 在代码生成时根据目标硬件的 VLEN 决定实际向量长度。

**编译时门控层（compiler.py）**：

```python
def _riscv_sleef_available(options):
    # 条件 1：目标必须是 riscv64
    # 条件 2：特征集中必须有 +v
    # 条件 3：TRITON_CPU_RISCV64_SLEEF_DIR 环境变量必须指向包含 libsleef.a 的目录
    # 条件 4：libsleef.a 必须包含 4 个必需符号
    # 条件 5：libsleef.a 的所有目标文件都必须是 RISC-V 架构
```

必需符号验证（防止链接错误架构的库）：

```python
_REQUIRED_RVVM1_SYMBOLS = (
    "Sleef_sinfx_u10rvvm1", "Sleef_cosfx_u10rvvm1",
    "Sleef_expfx_u10rvvm1", "Sleef_logfx_u10rvvm1",
)
```

此外还检查 ELF 头的 Machine 字段必须为 RISC-V（e_machine = 243），防止误用 x86 编译的 libsleef.a。

**链接时层（_cross_build）**：

```python
if _riscv_sleef_available(options):
    sleef_dir = os.environ.get(f"TRITON_CPU_{arch_upper}_SLEEF_DIR", "")
    cc_cmd += [f"-L{sleef_dir}", "-lsleef"]
```

只有当 SLEEF 验证通过时，链接命令才会加入 `-lsleef`。否则 LLVM IR 中不会生成 SLEEF 符号调用，自然不需要链接。

### 4.3 BF16/FP16 条件编译策略

RISC-V 的 BF16 和 FP16 支持取决于可选扩展：

| 扩展 | 功能 | 条件编译策略 |
|------|------|-------------|
| 无 `zfbfmin` | 无 BF16 硬件支持 | `promote_bf16_to_fp32=True`：BF16 提升到 FP32 计算 |
| `+zfbfmin` | BF16 ↔ FP32 转换指令 | `promote_bf16_to_fp32=False`：保留 BF16 |
| 无 `zfh` | 无 FP16 硬件支持 | `promote_lib_math_to_fp32=True`：数学函数输入提升到 FP32 |
| `+zfh` | 完整 FP16 算术 | `promote_lib_math_to_fp32=False`：保留 FP16 |

相关代码逻辑：

```python
def _bf16_conversion_policy(arch, features):
    if arch == "riscv64":
        has_hw_bf16 = bool(_RISCV_BF16_FEATURES & feature_set)  # {"zfbfmin"}
        return not has_hw_bf16, not has_hw_bf16
        # 返回 (promote_bf16_to_fp32, decompose_bf16_conv)

def _fp16_math_promotion_policy(arch, features):
    if arch == "riscv64":
        return "zfh" not in feature_set
        # 返回 promote_lib_math_to_fp32
```

在 `make_tttcir()` 中应用：
```python
cpu.passes.ttcpuir.add_convert_unsupported_ops(
    pm, promote_bf16_to_fp32, convert_mixed_precision_matmul,
    promote_lib_math_to_fp32)
cpu.passes.ttcpuir.add_decompose_fp_conversions(
    pm, decompose_bf16_conv, decompose_fp8_conv)
```

### 4.4 特征到 `-march` 的映射

`_riscv_features_to_march()` 将 Triton 的 `target_features` 字符串转换为 GCC 的 `-march` 标志：

```python
# 映射规则：
# 1. 基础始终是 "rv64gc"（= rv64imafdc）
# 2. 如果有 +v，追加 "v"
# 3. 按 _RISCV_GCC_EXTENSION_ORDER 追加扩展（用 _ 分隔）

_RISCV_GCC_EXTENSION_ORDER = ("zfh", "zfbfmin", "zvfh", "zvfhmin")

# 示例：
# "+m,+a,+f,+d,+c"           → "rv64gc"
# "+m,+a,+f,+d,+c,+v"        → "rv64gcv"
# "+m,+a,+f,+d,+c,+v,+zfh"   → "rv64gcv_zfh"
# "+m,+a,+f,+d,+c,+zfbfmin"  → "rv64gc_zfbfmin"
# "+m,+a,+f,+d,+c,+v,+zvfh,+zfh" → "rv64gcv_zfh_zvfh"
```

扩展依赖检查：

```python
_RISCV_EXTENSION_DEPS = {
    "zvfh": {"v", "zfh"},     # zvfh 需要 v 和 zfh
    "zvfhmin": {"v"},          # zvfhmin 需要 v
}
```

### 4.5 交叉编译流程（`_cross_build`）

当 `target_triple` 指示非宿主架构时，`make_so()` 调用 `_cross_build()` 而非本地的 `_build()`。

完整流程：

```
1. 查找交叉编译器
   优先级：$TRITON_CPU_RISCV64_CC > riscv64-linux-gnu-gcc > riscv64-unknown-linux-gnu-gcc

2. 计算 -march 标志
   _target_features_to_march(options) → "rv64gcv_zfh" 等

3. 构建编译命令
   riscv64-linux-gnu-gcc kernel.s -O3 -shared -fPIC -Wno-psabi \
       -o kernel.so \
       -march=rv64gcv -mabi=lp64d \
       [--sysroot=...] \
       -lm \
       [-L/path/to/sleef -lsleef]           # 仅当 SLEEF 验证通过
       [-L/path/to/runtime -lTritonCPURuntime -Wl,-rpath,...]  # 如有运行时库
       [-fopenmp]                             # 除非 TRITON_DISABLE_OPENMP

4. 验证产物
   _validate_elf_machine(so, "riscv64")
   - 检查 ELF magic: \x7fELF
   - 检查 EI_CLASS = 2 (ELF64)
   - 检查 EI_DATA = 1 (little-endian)
   - 检查 e_machine = 243 (RISC-V)
   - 用 readelf -h 确认 "RISC-V" 字样
```

环境变量清单：

| 变量 | 用途 |
|------|------|
| `TRITON_CPU_RISCV64_CC` | 交叉编译器路径 |
| `TRITON_CPU_RISCV64_SYSROOT` | sysroot 路径 |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | libTritonCPURuntime.so 所在目录 |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | libsleef.a 所在目录 |
| `TRITON_CPU_RISCV64_QEMU` | qemu-riscv64 可执行文件路径 |
| `TRITON_DISABLE_OPENMP` | 设置后禁用 OpenMP |

---

## 5. Kernel 的运行时执行模型

### 5.1 Grid → OpenMP 线程映射

Triton kernel 的并行模型是：**每个 program 实例独立处理一个 tile，所有实例构成一个 3D grid**。在 CPU 后端，这个 grid 通过 OpenMP `parallel for` 映射到线程。

核心调度代码在 `driver.py` 的 `run_omp_kernels` 模板中：

```cpp
// 1. 展平 3D grid 为 1D
size_t N = gridX * gridY * gridZ;
auto all_grids = get_all_grids(gridX, gridY, gridZ);

// 2. 特殊情况：单实例直接调用
if (N == 1) {
    (*kernel_ptr)(args..., 0, 0, 0, 1, 1, 1);
    return;
}

// 3. 特殊情况：单线程顺序执行（避免 OMP 开销）
if (max_threads == 1) {
    for (size_t i = 0; i < N; ++i) {
        const auto [x, y, z] = all_grids[i];
        (*kernel_ptr)(args..., x, y, z, gridX, gridY, gridZ);
    }
    return;
}

// 4. 多线程并行执行
#pragma omp parallel for schedule(static) num_threads(max_threads)
for (size_t i = 0; i < N; ++i) {
    const auto [x, y, z] = all_grids[i];
    (*kernel_ptr)(args..., x, y, z, gridX, gridY, gridZ);
}
```

Grid 展开顺序是 `(z, y, x)`（z 最外层），这与 CUDA 的 grid 遍历顺序一致。每个 OpenMP 线程调用 kernel 函数时传入不同的 `(x, y, z)` 值，这就是 `tl.program_id()` 的来源。

### 5.2 Kernel 函数 ABI

编译后的 kernel 函数签名遵循以下 ABI 约定：

```c
typedef void (*kernel_ptr_t)(
    // 用户定义的参数（非 constexpr）
    float* x_ptr,        // tl.pointer
    float* y_ptr,
    float* out_ptr,
    int32_t n_elements,  // tl.int32

    // 固定的 6 个调度参数（由编译器自动追加）
    uint32_t pid0,       // tl.program_id(0)
    uint32_t pid1,       // tl.program_id(1)
    uint32_t pid2,       // tl.program_id(2)
    uint32_t gridX,      // tl.num_programs(0)
    uint32_t gridY,      // tl.num_programs(1)
    uint32_t gridZ       // tl.num_programs(2)
);
```

注意 `pid0/pid1/pid2` 使用 `int32_t`（有符号），而 `gridX/gridY/gridZ` 使用 `uint32_t`（无符号），这与 `FuncOpToLLVM.cpp` 中的类型定义一致：

```cpp
amendedInputTy.push_back(i32_ty);     // pid: signed
amendedInputTy.push_back(ui32_ty);    // grid: unsigned
```

### 5.3 constexpr 参数在编译时消除

`tl.constexpr` 参数在 Triton 编译时被**常量折叠**，不会出现在运行时函数签名中：

```python
@triton.jit
def kernel(x_ptr, n, BLOCK_SIZE: tl.constexpr):
    ...

# 编译时指定 BLOCK_SIZE=1024
compiled = triton.compile(src, constexprs={"BLOCK_SIZE": 1024}, ...)

# 运行时函数签名：void kernel(float* x_ptr, int n, pid0, pid1, pid2, gX, gY, gZ)
# BLOCK_SIZE 已被内联为常量 1024，不出现在参数列表中
```

这意味着不同的 `BLOCK_SIZE` 值会产生不同的编译产物（不同的 .so 文件），每个都是为特定 block size 高度优化的。

### 5.4 dlopen/dlsym 动态加载

`CPUUtils.load_binary()` 使用 Python 的 `ctypes.cdll.LoadLibrary()` 动态加载编译好的 .so：

```python
def load_binary(self, name, kernel, shared_mem, device):
    # 1. 检查 ELF 架构匹配
    machine = _elf_machine(kernel)
    if machine != host_machine:
        raise RuntimeError("Cannot load ... ELF binary on ... host")

    # 2. 写入临时文件并加载
    with tempfile.NamedTemporaryFile(suffix=".so") as f:
        f.write(kernel)
        f.flush()
        lib = ctypes.cdll.LoadLibrary(f.name)
        fn_ptr = getattr(lib, name)
        return (lib, fn_ptr, 0, 0, 0)
```

交叉编译的产物在宿主机上无法直接加载（ELF machine 不匹配），必须通过 QEMU 或真实目标硬件执行。

---

## 6. QEMU 验证体系

### 6.1 qemu-user vs qemu-system 的区别

Triton CPU 使用的是 **qemu-user（用户态仿真）**而非 qemu-system（全系统仿真）：

| 特性 | qemu-user | qemu-system |
|------|-----------|-------------|
| 仿真范围 | 仅用户态指令 | 完整系统（内核 + 用户态） |
| 系统调用 | 转发到宿主内核 | 由虚拟硬件处理 |
| 性能 | 快（适合测试） | 慢（需启动整个 OS） |
| 需要 | 目标架构的 sysroot | 完整的根文件系统镜像 |
| 共享库 | 通过 `-L sysroot` 查找 | 虚拟磁盘中的库 |

`qemu-riscv64` 命令行参数示例：

```bash
qemu-riscv64 \
    -cpu max \                           # 启用所有 CPU 扩展（含 RVV）
    -L /usr/riscv64-linux-gnu \          # sysroot
    -E LD_LIBRARY_PATH=/path/to/libs \   # 动态库搜索路径
    ./driver kernel.so kernel_name ...   # 执行驱动程序
```

`-cpu max` 在需要 RVV 扩展时自动启用，由 `_needs_cpu_max()` 检查 `+v` 特征：

```python
def _needs_cpu_max(self):
    feature_set = _target_feature_set(self.target_features)
    return "v" in feature_set
```

### 6.2 QemuRunner 的 C 驱动模板架构

由于交叉编译的 Triton kernel 是一个 .so 共享库（没有 `main` 函数），QemuRunner 为每种测试场景生成一个独立的 C 驱动程序，负责：

1. `dlopen` 加载 kernel .so
2. `dlsym` 获取 kernel 函数指针
3. 准备输入数据（从文件读取）
4. 按 grid 遍历方式调用 kernel
5. 输出结果（写入文件）

`qemu_runner.py` 中定义的驱动模板：

| 模板 | 用途 | kernel 签名 |
|------|------|-------------|
| `_VECTOR_ADD_DRIVER` | 单线程向量加法 | `(float*, float*, float*, int, pid, ...)` |
| `_VECTOR_ADD_OMP_DRIVER` | 多线程向量加法 | 同上，+ OpenMP |
| `_BF16_DRIVER` | BF16 向量加法 | `(uint16_t*, uint16_t*, uint16_t*, ...)` |
| `_FP16_DRIVER` | FP16 向量加法 | `(_Float16*, _Float16*, _Float16*, ...)` |
| `_SOFTMAX_DRIVER` | Softmax | `(float* out, float* in, int n_cols, ...)` |
| `_SOFTMAX_OMP_DRIVER` | 多线程 Softmax | 同上，+ OpenMP |
| `_LAYERNORM_DRIVER` | LayerNorm 前向 | `(X, Y, W, B, Mean, Rstd, ...)` |
| `_LAYERNORM_OMP_DRIVER` | 多线程 LayerNorm | 同上，+ OpenMP |
| `_MATMUL_DRIVER` | 矩阵乘法 | `(float* a, float* b, float* c, M, N, K, strides..., pid, ...)` |
| `_MLP_DRIVER` | MLP 三阶段流水线 | matmul1 → GeLU → matmul2 |

驱动程序的编译和执行流程：

```python
def _compile_driver(self, driver_src, tmpdir, extra_flags=None):
    # 1. 写入 C 源码
    Path(src_path).write_text(driver_src)
    # 2. 交叉编译
    cmd = [self.cc, src_path, "-o", bin_path,
           f"-march={march}", f"-mabi={self.target_abi}",
           "-ldl", "-lm", "-O2"]
    # 3. 可选 OpenMP 支持
    if extra_flags:
        cmd.extend(extra_flags)  # e.g., ["-fopenmp"]

def _run_qemu(self, binary, args, tmpdir):
    # 1. 构建 qemu 命令
    qemu_cmd = [self.qemu]
    if self._needs_cpu_max():
        qemu_cmd += ["-cpu", "max"]
    # 2. 设置库搜索路径
    qemu_cmd += ["-L", self.sysroot]
    qemu_cmd += ["-E", f"LD_LIBRARY_PATH={':'.join(lib_paths)}"]
    # 3. 执行（60 秒超时）
    ret = subprocess.run(qemu_cmd, capture_output=True, text=True, timeout=60)
```

### 6.3 模型片段测试的分层设计

测试文件 `python/test/unit/cpu/riscv64/test_triton_pipeline.py` 采用分层验证策略：

**第一层：单算子正确性**
- `test_triton_vector_add_runs_under_qemu` — 基本向量加法
- `test_rvv_vector_add_runs_under_qemu` — RVV 向量加法
- `test_bf16_vector_add_qemu_correctness` — BF16 类型
- `test_fp16_vector_add_qemu_correctness` — FP16 类型

**第二层：归约操作正确性**
- `test_softmax_baseline_qemu_correctness` — Softmax（含 exp, max, sum 归约）
- `test_softmax_rvv_qemu_correctness` — RVV 版本 Softmax
- `test_layernorm_baseline_qemu_correctness` — LayerNorm（含 mean, variance）

**第三层：组合 kernel 正确性**
- `test_mlp_baseline_qemu_correctness` — MLP = matmul + GeLU + matmul
- `test_mlp_rvv_qemu_correctness` — RVV 版本 MLP

**横切验证维度**：
- **基线 vs RVV 对比**：`test_softmax_baseline_vs_rvv_match` — 确保两种代码路径产生相同结果
- **OMP 线程安全**：`test_softmax_omp_exact_cross_thread_equality` — threads=1 vs threads=4 位精确一致
- **SLEEF 派发验证**：`test_softmax_rvv_sleef_dispatch` — 确认汇编中出现 SLEEF 符号
- **指令集验证**：`test_rvv_vector_add_produces_rvv_instructions` — 确认汇编中有 vsetvli
- **负向测试**：`test_baseline_vector_add_has_no_rvv` — 确认基线不包含 RVV 指令
- **错误路径测试**：`test_mlp_invalid_so_raises`, `test_missing_cross_compiler_raises` 等

---

## 7. 代码导航指南

### 7.1 关键文件路径和各自职责

```
third_party/cpu/backend/
    compiler.py              # 编译流水线主入口（CPUBackend, make_ttir..make_so）
    driver.py                # 运行时加载器（CPULauncher, run_omp_kernels 模板）
    qemu_runner.py           # QEMU 用户态仿真执行器（QemuRunner, C 驱动模板）

third_party/cpu/lib/TritonCPUTransforms/
    ConvertDotOp/
        ConvertDotCommon.h     # DotOp 转换的共享数据结构（MemBuffer, isLoopCarriedAcc）
        ConvertDotCommon.cpp   # 共享工具函数实现
        ConvertDotToRVV.cpp    # RVV 特化的 DotOp 转换 pass
        ConvertDotToFMA.cpp    # x86 FMA 特化（可参考的同级实现）
        ConvertDotToAMX.cpp    # Intel AMX 特化（可参考的同级实现）
        ConvertDotOpToUkernelOps.cpp  # MKL/OneDNN ukernel 转换

third_party/cpu/lib/TritonCPUToLLVM/
    FuncOpToLLVM.cpp           # tt::FuncOp → LLVM::FuncOp（追加 6 个 pid/grid 参数）
    GetProgramIdOpToLLVM.cpp   # GetProgramIdOp → 函数参数读取
    Utility.cpp                # getProgramId()/getNumPrograms() 实现
    MathToVecLib.cpp           # math ops → SLEEF/libmvec 向量化数学库调用
    MemoryOpToLLVM.cpp         # 内存操作到 LLVM 降级
    AtomicOpsToLLVM.cpp        # 原子操作到 LLVM 降级
    DebugOpsToLLVM.cpp         # 调试操作到 LLVM 降级

third_party/cpu/include/TritonCPUTransforms/
    Passes.h                   # pass 声明和注册
    Passes.td                  # TableGen pass 定义

python/test/unit/cpu/riscv64/
    test_triton_pipeline.py    # 完整的 RISC-V 交叉编译 + QEMU 验证测试
```

### 7.2 如果要添加一个新的 RISC-V 扩展支持

假设你要支持 RISC-V 的一个新扩展（例如 `zvbb` — 位操纵向量扩展）：

**步骤 1：注册扩展特征**

文件：`third_party/cpu/backend/compiler.py`

```python
# 在 _RISCV_SUPPORTED_EXTENSION_FEATURES 中添加：
_RISCV_SUPPORTED_EXTENSION_FEATURES = frozenset({
    "v", "zfh", "zfbfmin", "zvfh", "zvfhmin",
    "zvbb",  # 新增
})

# 如果有依赖关系，在 _RISCV_EXTENSION_DEPS 中添加：
_RISCV_EXTENSION_DEPS = {
    "zvfh": {"v", "zfh"},
    "zvfhmin": {"v"},
    "zvbb": {"v"},  # 新增：zvbb 依赖 v
}

# 在 _RISCV_GCC_EXTENSION_ORDER 中添加排序位置：
_RISCV_GCC_EXTENSION_ORDER = ("zfh", "zfbfmin", "zvfh", "zvfhmin", "zvbb")
```

**步骤 2：（可选）添加架构特化 pass**

如果新扩展需要特殊的 IR 转换（例如将某些操作映射到新指令）：

1. 在 `third_party/cpu/lib/TritonCPUTransforms/` 下创建新的 pass 文件
2. 在 `Passes.td` 中声明 pass
3. 在 `compiler.py` 的 `make_tttcir()` 中，依据特征集条件注册 pass：

```python
if arch == "riscv64" and "zvbb" in features:
    cpu.passes.ttcpuir.add_convert_xxx_to_zvbb(pm)
```

**步骤 3：更新交叉编译链路**

`_riscv_features_to_march()` 已经能自动处理新扩展（如果加入了 `_RISCV_GCC_EXTENSION_ORDER`），因此 `-march=rv64gcv_zvbb` 会自动正确生成。

**步骤 4：添加测试**

在 `python/test/unit/cpu/riscv64/test_triton_pipeline.py` 中：

```python
def test_zvbb_feature_produces_expected_instructions(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(
        monkeypatch, tmp_path, "fp32",
        "+m,+a,+f,+d,+c,+v,+zvbb")
    asm = compiled.asm.get("asm", "")
    # 验证汇编中包含 zvbb 特定指令
    assert "vandn" in asm or "vbrev" in asm, \
        "Kernel with +zvbb must produce zvbb instructions"
```

### 7.3 如果要添加一个新的测试

遵循以下模式：

**1. 编写 Triton kernel**

```python
@triton.jit
def my_kernel(in_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(in_ptr + offsets, mask=mask)
    result = ...  # 你的计算
    tl.store(out_ptr + offsets, result, mask=mask)
```

**2. 编写编译辅助函数**

```python
def _compile_my_kernel(monkeypatch, tmp_path, features=None, block_size=32):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=my_kernel,
        signature={
            "in_ptr": "*fp32", "out_ptr": "*fp32",
            "n": "i32", "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)
```

**3. 编写 QEMU C 驱动**（如果需要端到端验证）

按照 `_VECTOR_ADD_DRIVER` 的模式编写 C 驱动，注意：
- 使用 `dlopen/dlsym` 加载 kernel .so
- 按 grid 维度遍历调用 kernel，传入正确的 6 个 pid/grid 参数
- 从文件读取输入，将输出写入文件

**4. 编写 QemuRunner 方法**（可选，如果驱动程序足够通用）

```python
def run_my_test(self, kernel_so_bytes, kernel_name, ...):
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = os.path.join(tmpdir, "kernel.so")
        Path(so_path).write_bytes(kernel_so_bytes)
        driver_bin = self._compile_driver(MY_DRIVER, tmpdir)
        # ... 准备输入、调用 _run_qemu、验证输出
```

**5. 编写 pytest 测试函数**

```python
# 汇编级验证（不需要 QEMU）
def test_my_kernel_produces_expected_asm(monkeypatch, tmp_path):
    compiled = _compile_my_kernel(monkeypatch, tmp_path, "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert "expected_instruction" in asm

# QEMU 端到端正确性验证
def test_my_kernel_qemu_correctness(monkeypatch, tmp_path):
    compiled = _compile_my_kernel(monkeypatch, tmp_path, "+m,+a,+f,+d,+c,+v")
    out, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_my_test(compiled.asm["so"], compiled.metadata.name, ...)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)

# 基线 vs RVV 对比
def test_my_kernel_baseline_vs_rvv_match(monkeypatch, tmp_path):
    baseline = _compile_my_kernel(monkeypatch, tmp_path, None)
    rvv = _compile_my_kernel(monkeypatch, tmp_path, "+m,+a,+f,+d,+c,+v")
    out_base = ...
    out_rvv = ...
    np.testing.assert_allclose(out_base, out_rvv, atol=1e-4)
```

**测试命名约定**：
- `test_{kernel}_{variant}_qemu_correctness` — QEMU 端到端
- `test_{kernel}_{variant}_produces_{feature}_instructions` — 汇编检查
- `test_{kernel}_baseline_has_no_{feature}` — 负向验证
- `test_{kernel}_baseline_vs_{variant}_match` — 一致性对比
- `test_{kernel}_omp_exact_cross_thread_equality` — OMP 位精确

---

## 附录 A：编译产物层级

一次完整编译会产生以下中间产物，可通过 `compiled.asm` 字典访问：

| 键 | 内容 | 用途 |
|-----|------|------|
| `"ttir"` | Triton IR 文本 | 调试前端转换 |
| `"ttcir"` | Triton CPU IR 文本 | 调试 CPU 降级 |
| `"tttcir"` | Target Triton CPU IR 文本 | 调试架构特化 |
| `"llir"` | LLVM IR 文本 | 检查向量化、类型转换 |
| `"asm"` | 汇编文本 | 验证指令选择（vsetvli, vfmacc 等） |
| `"so"` | ELF 共享库二进制 | 实际执行的 kernel |

## 附录 B：缓存键与重编译

`CPUOptions.hash()` 计算缓存键时，除了所有编译选项外，还包括以下环境变量的值：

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

这意味着更改 SLEEF 目录、sysroot 等环境变量会自动触发重编译，确保缓存的产物与当前环境一致。

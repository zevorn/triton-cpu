# ConvertDotToRVV：RISC-V 向量点积降级

## 策略

ConvertDotToRVV 将 Triton 的 `DotOp`（2D 矩阵乘分块）降级为 MLIR `vector`
方言操作（`vector::ExtractOp`、`vector::BroadcastOp`、`vector::FMAOp`、
`vector::InsertOp`）。当目标特征包含 `+v` 时，LLVM 的 RISC-V 后端会将这些
定宽向量操作映射为 RVV 指令。

## 与现有 ConvertDot Pass 的比较

### ConvertDotToFMA（x86，445 行）

FMA 和 RVV 共享相同的高层策略：

1. 遍历 `DotOp` 操作，通过 `isFmaCandidate()` 找到候选
2. 分析内存缓冲区：`findInputBuffer()` 处理 LHS/RHS
3. 检查累加器循环携带：`isLoopCarriedAcc()`
4. 逐行降级为 FMA：提取 LHS 标量，广播为 N 宽向量，
   与 RHS 行进行乘加累加

关键差异：FMA 针对定宽 x86 SIMD（SSE/AVX）。LLVM 对 x86（直接指令选择）和
RISC-V（vsetvli + RVV 指令选择）使用不同的后端策略。

### ConvertDotToAMX（x86，875 行）

AMX 复杂得多：

- 使用硬件 tile 寄存器（`_tile_loadd`、`_tile_dpbssd`）
- 有显式 tile 大小约束（int8 最大 16x16 等）
- 需要 VNNI（交错 32 位组）编码用于打包类型
- 有由 pass 参数控制的独立 int8/fp16/bf16 选项

RVV 没有 tile 寄存器。向量 FMA 方法更简单，更接近 FMA 而非 AMX。

### ConvertDotToRVV（170 行）

- 与 FMA 使用相同的 `ConvertDotCommon.h` 中的 `isLoopCarriedAcc()` 和
  `findInputBuffer()`
- `lhsBuf`/`rhsBuf` 经过分析但不直接用于内存级优化
  （LLVM 在降级过程中处理向量 load/store 插入）
- `keepAccOnRegs` 跟踪循环携带的累加器以便潜在优化
- 元素类型门控：仅接受 f32/f64；整数/f16/bf16 类型
  回退到 ConvertDotGeneric

## 支持的类型和形状

| 元素类型 | 支持 | 备注 |
|----------|------|------|
| f32 | 是 | 主要目标；通过 qemu 测试 16x16 分块 |
| f64 | 是 | 被 `checkRvvElemTypes()` 接受；超出类型检查未测试 |
| i8/i16/i32/i64 | 否 | 拒绝："不支持整数类型" |
| f16/bf16 | 否 | 拒绝："仅支持 f32/f64" |

分块形状：任何带 rank-2 LHS、RHS、ACC 向量的 2D DotOp。该 pass 不施加
分块大小约束；LLVM 通过 `vsetvli` 驱动的条带挖掘处理任意向量宽度。

## 降级算法

对于 LHS[M, K] @ RHS[K, N] + ACC[M, N] 的 DotOp：

1. 将 ACC 的每一行提取为大小为 N 的 1D 向量
2. 对每个 (m, k) 对：
   - 提取标量 LHS[m, k]
   - 通过 `vector::BroadcastOp` 广播为大小为 N 的向量
   - 通过 `vector::ExtractOp` 提取 RHS 行[k]（大小为 N 的向量）
   - FMA：`acc_row[m] = vector::FMAOp(broadcast, rhs_row, acc_row[m])`
3. 通过 `vector::InsertOp` 将更新后的行插回结果
4. 用累加结果替换原始 DotOp

## VLEN 无关性与 RVV 指令生成

该 pass 使用与 DotOp 分块维度匹配的**定宽**向量类型发出 MLIR `vector`
方言操作。LLVM 的 RISC-V 后端随后：

1. 在运行时通过 `csrr vlenb` 查询 VLEN
2. 插入 `vsetvli`/`vsetivli` 配置元素宽度和分组乘数
3. 当 MLIR 向量宽度超过硬件 VLEN 时生成条带挖掘循环
4. 将向量操作映射为 RVV 指令：
   - `vector::BroadcastOp` + `vector::FMAOp` → `vfmadd.vf` 或 `vfmacc.vf`
   - 向量加载 → `vle32.v` / `vle64.v`
   - 向量存储 → `vse32.v` / `vse64.v`

这种委托给 LLVM 的方式是有意为之的：避免在 pass 中硬编码 VLEN 假设，
同时确保生成的代码能适应任何支持 RVV 的硬件。

**观察到的汇编证据**（16x16 f32 分块，QEMU VLEN=1024）：
- `csrr vlenb`：运行时 VLEN 查询
- `vsetivli zero, 16, e32, m4`：配置 16 个 f32 元素，LMUL=4
- `vle32.v v*, (addr)`：向量加载
- `vfmadd.vf v*, fa*, v*`：标量广播 FMA
- `vse32.v v*, (addr)`：向量存储

总计：一个 Triton 矩阵乘 kernel 含 1303 条 RVV 指令；基线 rv64gc 为 0 条。

## MemBuffer 使用

在候选分析过程中对 LHS 和 RHS 均调用 `findInputBuffer()`。
产生的 `MemBuffer` 结构体（包含 memref、索引、步长和转置信息）
存储在候选中，但当前未被 `convertRvvCandidate()` 使用。
这与 FMA 模式一致，即缓冲区分析用于候选选择，
而实际降级使用 MLIR 向量 extract/insert 操作而非直接 memref 访问。

未来优化：缓冲区感知的降级可以在 DotOp 输入来自简单连续读取时
消除冗余的 load/store 对。

## 回退行为

| 条件 | 结果 |
|------|------|
| 目标特征中无 `+v` | ConvertDotToRVV 不在管线中激活 |
| 整数元素类型 | 候选被拒绝；回退到 ConvertDotGeneric |
| f16/bf16 元素类型 | 候选被拒绝；回退到 ConvertDotGeneric |
| 非 2D 输入 | 候选被拒绝；回退到 ConvertDotGeneric |
| 未知目标特征 | 特征清理移除 `v`；pass 不激活 |

## 测试证据

| 测试 | 验证内容 |
|------|----------|
| `test_rvv_matmul_produces_rvv_fma_instructions` | +v tl.dot 生成 vfmacc/vfmadd + vsetvli + vle/vse |
| `test_baseline_matmul_has_no_rvv` | 基线 rv64gc 生成 0 条 RVV 指令 |
| `test_rvv_matmul_correctness_under_qemu` | 256x256x128 矩阵乘 max_diff < 0.1 对比 NumPy |
| `test_rvv_vector_add_produces_rvv_instructions` | +v vector_add 生成 RVV 指令 |
| `test_baseline_vector_add_has_no_rvv` | 基线 vector_add 生成 0 条 RVV |

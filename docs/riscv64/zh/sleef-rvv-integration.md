# SLEEF RVV（RVVM1）集成

## 当前状态

`compiler.py` 中的 `vec_lib_requirements` 包含 `"v"` 用于 libsleef。
当 `TRITON_CPU_RISCV64_SLEEF_DIR` 指向包含 RVVM1 符号的有效交叉编译
SLEEF 库时，MathToVecLib 生成 RVVM1 符号名称
（如 `Sleef_sinfx_u10rvvm1`），并在交叉编译时链接该库。
当 SLEEF 不可用时，数学函数优雅回退到 libm。

## SLEEF RVVM1/RVVM2 架构

### CMake 目标

SLEEF 的 `CMakeLists.txt` 将 RVVM1 和 RVVM2 定义为支持的架构：

```cmake
set(COSTOVERRIDE_RVVM1 10)
set(COSTOVERRIDE_RVVM1NOFMA 10)
```

### 符号命名约定

SLEEF RVVM1 使用与定宽 SIMD 不同的命名约定：

| 定宽（SSE/AVX/NEON） | RVVM1（可伸缩） |
|----------------------|------------------|
| `Sleef_sinf4_u10` | `Sleef_sinf_u10rvvm1` |
| `Sleef_cosd2_u10` | `Sleef_cosd_u10rvvm1` |
| `Sleef_expf8_u10` | `Sleef_expf_u10rvvm1` |

关键差异：
- 定宽：名称中包含元素数量（`f4`、`d2`、`f8`）
- RVVM1：无元素数量，使用 `rvvm1` 后缀
- RVVM2：使用 `rvvm2` 后缀（更宽分组，LMUL=2）

### 重命名头文件

由 `mkrename.c` 生成，参数如下：
```cmake
command_arguments(RENAME_PARAMS_RVVM1 finz_ x x rvvm1)
command_arguments(HEADER_PARAMS_RVVM1 finz_ x x
    vfloat64m1_t vfloat32m1_t vint32mf2_t vint32m1_t __riscv_v rvvm1)
```

### 向量类型

RVVM1 使用 RISC-V 可伸缩向量类型：
- `vfloat32m1_t` 用于 f32（LMUL=1）
- `vfloat64m1_t` 用于 f64（LMUL=1）
- `vint32m1_t` 用于 i32（LMUL=1）

RVVM2 使用 LMUL=2 变体（`vfloat32m2_t` 等）以获得更高吞吐量。

## 与当前 MathToVecLib 的不兼容性

### 问题

`MathToVecLib.cpp` 中 `SleefNameGenerator::operator()` 基于固定元素数量
生成名称：

```cpp
return "Sleef_" + baseName + (bitwidth == 32 ? "f" : "d") +
       std::to_string(numel) + ulpSuffix;
```

这会产生 `Sleef_sinf4_u10`（4 个 f32 元素），这是定宽 SSE/NEON 函数。
RVVM1 需要 `Sleef_sinf_u10rvvm1`。

### 根因

Triton CPU MLIR 管线使用定宽向量类型（如 `vector<128xf32>`）。
`MathToVecLib` 调用 `vecTy.getNumElements()` 来确定 SLEEF 符号名称的
元素数量。对于可伸缩的 RVV 向量，此数量没有意义，因为 VLEN 在运行时变化。

### 实现：`update_vec_size()`

```cpp
if (feature == "v") {
    isRvv = true;
    vec_size_in_bits = std::max<size_t>(vec_size_in_bits, 128);
}
```

当 `isRvv` 为 true 时，`SleefNameGenerator` 使用 RVVM1 模式。

## 实现

### MathToVecLib 符号生成（已实现）

`SleefNameGenerator` 有 RVVM1 模式：
```cpp
if (useRvvm1) {
    return "Sleef_" + baseName + (bitwidth == 32 ? "f" : "d") +
           "x" + ulpSuffix + "rvvm1";
}
```

### 可用性门控（已实现）

`_riscv_sleef_available(options)` 按以下顺序执行检查：

1. `options.target_arch == "riscv64"`
2. 清理后的目标特征包含 `"v"`（需要 RVV）
3. 设置了 `TRITON_CPU_RISCV64_SLEEF_DIR` 环境变量
4. 该路径下存在 `libsleef.a`
5. `riscv64-linux-gnu-nm` 可用（需要交叉前缀的 nm）
6. `riscv64-linux-gnu-nm --defined-only libsleef.a` 成功执行
7. 所有 4 个必需的 RVVM1 符号以已定义（`T`/`t`）形式出现：
   `Sleef_sinfx_u10rvvm1`、`Sleef_cosfx_u10rvvm1`、
   `Sleef_expfx_u10rvvm1`、`Sleef_logfx_u10rvvm1`
8. `readelf -h libsleef.a` 可用且成功执行（必需）
9. readelf 输出中的所有 `Machine:` 行均包含 `RISC-V`
   （拒绝混合 x86/riscv64 或错误架构的归档文件）

任何检查失败则返回 false，数学函数回退到 libm。

`make_llir()`（MathToVecLib 分派）和 `_cross_build()`
（链接器 `-lsleef` 标志）均使用同一门控。

### 缓存键（已实现）

`TRITON_CPU_RISCV64_SLEEF_DIR` 被纳入 `CPUOptions.hash()` 中，
以防止 SLEEF 可用性变化时使用过期的缓存产物。

### 交叉编译链接（已实现）

当库可用且有效时，`_cross_build()` 从 `TRITON_CPU_RISCV64_SLEEF_DIR`
链接 `-lsleef`。

## 当前行为

| 目标 | SLEEF_DIR 状态 | 数学库 | 状态 |
|------|----------------|--------|------|
| rv64gc（无 +v） | 任意 | libm | 正常（门控拒绝：无 +v） |
| rv64gcv（+v） | 有效的 riscv64 SLEEF | SLEEF RVVM1 | 正常 |
| rv64gcv（+v） | 未设置 | libm（回退） | 正常 |
| rv64gcv（+v） | 格式错误的文件 | libm（回退） | 正常（nm 失败） |
| rv64gcv（+v） | 错误架构 | libm（回退） | 正常（readelf 拒绝） |
| rv64gcv（+v） | 混合 x86+riscv64 | libm（回退） | 正常（逐成员检查） |
| rv64gcv（+v） | 仅未定义符号 | libm（回退） | 正常（--defined-only） |
| x86 SSE/AVX | 内置 | libsleef | 正常 |
| ARM NEON | 内置 | libsleef | 正常 |

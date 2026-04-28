# Triton CPU RISC-V 64 参考手册

本文档汇总所有表格、映射关系和参考数据，作为唯一权威来源。

---

## 1. 特征到 `-march` 的映射

### 1.1 单字母扩展折叠

基线 `+m,+a,+f,+d,+c` 映射为 `rv64gc`（"G" 简写加 "C" 压缩指令）。当存在 `+v` 时直接追加。所有基线特征（`m`、`a`、`f`、`d`、`c`）均为必需；缺少任何一个将导致硬错误。

| target\_features | GCC -march |
|-----------------|------------|
| `+m,+a,+f,+d,+c` | `rv64gc` |
| `+m,+a,+f,+d,+c,+v` | `rv64gcv` |

### 1.2 多字母扩展排序

多字母扩展以下划线分隔追加在基础架构之后，按 `_RISCV_GCC_EXTENSION_ORDER` 定义的固定规范顺序排列：

```
("zfh", "zfbfmin", "zvfh", "zvfhmin")
```

| target\_features | GCC -march |
|-----------------|------------|
| `+m,+a,+f,+d,+c,+zfbfmin` | `rv64gc_zfbfmin` |
| `+m,+a,+f,+d,+c,+zfh` | `rv64gc_zfh` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin` | `rv64gcv_zfh_zfbfmin` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin,+zvfh,+zvfhmin` | `rv64gcv_zfh_zfbfmin_zvfh_zvfhmin` |
| `+m,+a,+f,+d,+c,+zzzz`（未知） | `rv64gc`（警告 + 安全回退） |

排序遵循 RISC-V ISA 规范约定。

### 1.3 扩展依赖

| 扩展 | 依赖 |
|------|------|
| `zvfh` | `v`、`zfh` |
| `zvfhmin` | `v` |

请求 `+zvfh` 但缺少 `+v` 或 `+zfh` 会触发硬错误。

### 1.4 支持的扩展

| 特征 | 用途 | 标量/向量 | 编译器行为 |
|------|------|-----------|-----------|
| `v` | RISC-V 向量扩展（RVV 1.0） | 向量 | 激活 ConvertDotToRVV + SLEEF RVVM1 |
| `zfh` | 标量 FP16 运算 | 标量 | FP16 不强制提升到 FP32 |
| `zfbfmin` | 标量 BF16 转换 | 标量 | BF16 不强制提升到 FP32 |
| `zvfh` | 向量 FP16 运算 | 向量（需要 `v` + `zfh`） | 向量 FP16 路径 |
| `zvfhmin` | 仅向量 FP16 加宽 | 向量（需要 `v`） | 向量 FP16 加宽路径 |

### 1.5 实现函数

- `_target_feature_set(features)`：将 `+m,+a,...` 字符串解析为小写集合
- `_validate_riscv_features(features)`：检查基线、警告未知扩展、验证依赖
- `_sanitized_riscv_features(features)`：存在未知特征时返回仅基线集合
- `_riscv_features_to_march(features)`：从已验证的特征构建 march 字符串
- `_target_features_to_march(options)`：按 target\_arch 分派

---

## 2. 数据类型支持

| 类型 | riscv64 (rv64gc) | 行为 |
|------|------------------|------|
| f32 | 原生支持 | 直接 LLVM 降级 |
| f64 | 原生支持 | 直接 LLVM 降级 |
| BF16 | 基线提升至 FP32；`+zfbfmin` 不强制提升 | 由 `target_features` 决定策略 |
| FP16 | 基线数学运算提升至 FP32；`+zfh` 不强制提升 | 由 `target_features` 决定策略 |
| FP8 | 分解处理 | 类型转换分解为已支持的类型 |
| i32/i64 | 原生支持 | 直接 LLVM 降级 |

### SLEEF 数学库行为

| 目标 | SLEEF\_DIR 状态 | 数学库 | 说明 |
|------|----------------|--------|------|
| rv64gc（无 +v） | 任意 | libm | 门控拒绝：无 +v |
| rv64gcv（+v） | 有效的 riscv64 SLEEF | SLEEF RVVM1 | 完整分派 |
| rv64gcv（+v） | 未设置 | libm（回退） | 门控：无目录 |
| rv64gcv（+v） | 格式错误的文件 | libm（回退） | nm 失败 |
| rv64gcv（+v） | 错误架构 | libm（回退） | readelf 拒绝 |
| rv64gcv（+v） | 混合 x86+riscv64 | libm（回退） | 逐成员检查 |
| rv64gcv（+v） | 仅未定义符号 | libm（回退） | --defined-only |

---

## 3. 环境变量

| 变量 | 用途 | 默认值 |
|------|------|--------|
| `TRITON_CPU_RISCV64_CC` | 交叉编译器路径 | 自动检测：`riscv64-linux-gnu-gcc` 或 `riscv64-unknown-linux-gnu-gcc` |
| `TRITON_CPU_RISCV64_SYSROOT` | 交叉编译 sysroot 路径 | （无） |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | riscv64 版 `libTritonCPURuntime.so` 所在路径 | （无） |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | 交叉编译 SLEEF 库目录（含 `libsleef.a`）。设置后 `+v` 目标使用 RVVM1 数学函数 | （无，回退到 libm） |
| `TRITON_CPU_RISCV64_QEMU` | qemu-riscv64 可执行文件路径 | 自动检测 |
| `TRITON_DISABLE_OPENMP` | 在交叉编译中禁用 OpenMP | （无，默认启用） |
| `OMP_NUM_THREADS` | OpenMP 并行线程数 | 系统核心数 |

### 编译产物

一次完整编译会产生以下中间产物，可通过 `compiled.asm` 字典访问：

| 键 | 内容 | 用途 |
|-----|------|------|
| `"ttir"` | Triton IR 文本 | 调试前端转换 |
| `"ttcir"` | Triton CPU IR 文本 | 调试 CPU 降级 |
| `"tttcir"` | Target Triton CPU IR 文本 | 调试架构特化 |
| `"llir"` | LLVM IR 文本 | 检查向量化、类型转换 |
| `"asm"` | 汇编文本 | 验证指令选择（vsetvli, vfmacc 等） |
| `"so"` | ELF 共享库二进制 | 实际执行的 kernel |

### 缓存键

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

更改 SLEEF 目录、sysroot 等环境变量会自动触发重编译，确保缓存的产物与当前环境一致。

---

## 4. QemuRunner API

### 4.1 驱动模板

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

### 4.2 API 方法

| 方法 | 用途 | 参数 |
|------|------|------|
| `run_vector_add()` | 向量加法正确性 | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_vector_add_omp()` | 多线程向量加法 | 同上 + num\_threads |
| `run_bf16_vector_add()` | BF16 向量加法 | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_fp16_vector_add()` | FP16 向量加法 | kernel\_so\_bytes, kernel\_name, n, block\_size |
| `run_softmax()` | Softmax 正确性 | kernel\_so\_bytes, kernel\_name, n\_rows, n\_cols, block\_size |
| `run_softmax_omp()` | 多线程 Softmax | 同上 + num\_threads |
| `run_layernorm_fwd()` | LayerNorm 前向 | kernel\_so\_bytes, kernel\_name, M, N, block\_size |
| `run_layernorm_fwd_omp()` | 多线程 LayerNorm | 同上 + num\_threads |
| `run_matmul()` | 矩阵乘法 | kernel\_so\_bytes, kernel\_name, M, N, K, block\_m/n/k |
| `run_mlp()` | MLP 端到端 | mm1/gelu/mm2 的 so\_bytes + names, M, K, H, N |

---

## 5. 测试覆盖矩阵

| 测试文件 | 测试数 | 覆盖内容 |
|----------|--------|---------|
| `test_qemu_extensions.py` | 27 | QEMU 扩展验证（max/rv64/rva23u64/SIGILL/zvfh） |
| `test_backend.py` | 61+14 | 后端单元测试（选项解析、策略、ELF 验证、缓存键） |
| `test_parametric.py` | 1170+30 | 参数化算子（202 算子 x 5 形状 + 30 RVV VP-intrinsic） |
| `test_triton_pipeline.py` | 75 | Triton 端到端（RVV/BF16/FP16/OMP/模型片段/负向） |
| `test_ops.py` | 26 | LLVM IR 算子冒烟测试 |

### Makefile 测试目标

| 目标 | 测试数 | 覆盖内容 |
|------|--------|---------|
| `test-riscv64` | 3 | 冒烟：宿主机 CPU、交叉编译、qemu |
| `test-riscv64-ops` | 26 | LLVM IR 算子 qemu 验证 |
| `test-riscv64-backend` | 136 | 后端 + 管线 + 模型片段 |
| `test-riscv64-parametric` | 1200 | 202 算子 x 5 形状 + 30 RVV |
| `test-riscv64-all` | 全部 | 上述所有 |

### 参数化算子分类

| 类别 | 包含算子 |
|------|---------|
| 浮点算术 | f32/f64 add/sub/mul/div/neg/fma |
| 整数算术 | i8/i16/i32/i64 x 9 ops |
| 无符号算术 | u8/u16/u32/u64 x 7 ops |
| libm 数学函数 | 36 unary + 10 binary |
| LLVM intrinsic | ctpop/ctlz/cttz/smin/smax/bswap |
| 类型转换 | 26 pairs（signed/unsigned/float） |
| 规约 | f32/f64/i8-i64 reduce\_sum |
| BF16 | add/sub/mul/neg + cvt（bfloat16 位操作） |
| FP16 | add/sub/mul/neg/fabs |
| RVV VP-intrinsic | 6 ops x 5 shapes（可伸缩向量） |

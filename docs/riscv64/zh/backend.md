# Triton RISC-V 64 位 CPU 后端

本文档介绍 triton-cpu 中新增的 RISC-V 64 位后端支持，涵盖构建配置、交叉编译流程和 qemu 验证方法。

## 概述

riscv64 后端使 triton-cpu 能够将 Triton kernel 编译为 RISC-V 64 位机器码。支持特性：

- **基线指令集**: `rv64gc`（`+m,+a,+f,+d,+c`），ABI 为 `lp64d`
- **交叉编译**: 从 x86\_64 宿主生成 riscv64 目标产物
- **执行验证**: 通过 `qemu-riscv64` 用户态模拟运行
- **数据类型回退**: 基线 `rv64gc` 将 BF16/FP16 提升至 FP32，FP8 进行分解；带 `+zfbfmin` 时 BF16 不强制提升

## 前置条件

### 包含 RISC-V 目标的 LLVM

triton 预编译的 LLVM 包仅包含 X86/NVPTX/AMDGPU 目标，不含 RISC-V。必须从源码构建带 RISC-V 的 LLVM：

```bash
# 切换到 triton-cpu 所需的 LLVM 提交（见 cmake/llvm-hash.txt）
cd /path/to/llvm-project
git checkout $(head -c 8 /path/to/triton-cpu/cmake/llvm-hash.txt)

# 配置，启用 RISCV 目标
cmake -S llvm -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir;lld" \
  -DLLVM_TARGETS_TO_BUILD="X86;NVPTX;AMDGPU;RISCV" \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=ON

# 编译（内存 <=32GB 的机器建议 -j4 避免 OOM）
ninja -C build -j4

# 验证 RISC-V 目标已包含
build/bin/llc --version | grep riscv64
# 预期输出: riscv64   - 64-bit RISC-V
```

### 交叉编译工具链

安装 riscv64 交叉编译器和 qemu 用户态模拟器：

```bash
# Ubuntu/Debian
sudo apt install gcc-riscv64-linux-gnu qemu-user-static

# 或使用独立工具链并设置环境变量：
export TRITON_CPU_RISCV64_CC=/path/to/riscv64-unknown-linux-gnu-gcc
```

### 构建 Triton

```bash
cd triton-cpu
git submodule update --init third_party/sleef

# 配置（指向你的 RISCV LLVM 构建目录）
LLVM_BUILD=/path/to/llvm-project/build
cmake . -G Ninja -B build/riscv \
  -DTRITON_CODEGEN_BACKENDS="nvidia;amd;cpu" \
  -DLLVM_INCLUDE_DIRS=$LLVM_BUILD/include \
  -DLLVM_LIBRARY_DIR=$LLVM_BUILD/lib \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
  -DLLD_DIR=$LLVM_BUILD/lib/cmake/lld \
  -DCMAKE_CXX_FLAGS="-Wno-error=stringop-overflow" \
  # ... 其他参数详见 Makefile

ninja -C build/riscv -j4
```

> **注意**: GCC 15+ 会在 `TritonGPUToLLVM/ControlFlowOpToLLVM.cpp`
> 中产生误报的 `stringop-overflow` 警告。
> `-Wno-error=stringop-overflow` 用于规避此问题。

## 架构设计

### 编译管线

```
GPUTarget("cpu", "riscv64", 0)
  → CPUBackend.__init__() 从 _TARGET_DEFAULTS["riscv64"] 推导目标配置
    → CPUOptions(target_arch="riscv64",
                 target_triple="riscv64-unknown-linux-gnu",
                 target_cpu="generic-rv64",
                 target_features="+m,+a,+f,+d,+c",
                 target_abi="lp64d")

Triton IR
  → make_ttir()   [通用优化：内联、CSE、DCE]
  → make_ttcir()  [TritonCPU 方言转换]
  → make_tttcir() [目标特定优化：riscv64 分支]
      - RVV dot 优化（`+v` 时使用 ConvertDotToRVV），通用 dot 回退
      - BF16 按目标特征选择硬件路径或 FP32 回退（`+zfbfmin`）
      - FP8 分解
      - FP16 数学运算按目标特征选择硬件路径或 FP32 提升（`+zfh`）
  → make_llir()   [TritonCPU → LLVM IR]
      - llvm.set_target("riscv64-unknown-linux-gnu", "generic-rv64", ...)
      - llvm.optimize_module() 传入目标 CPU 和特征
      - 向量降级：OuterProduct 模式（不设置 x86/ARM 标志）
  → make_asm()    [LLVM IR → RISC-V 汇编]
      - llvm.translate_to_asm() 使用 riscv64 triple/cpu/features
  → make_so()     [汇编 → 共享库]
      - _cross_build() 调用 riscv64-linux-gnu-gcc
      - -march 从 target_features 推导，例如 rv64gc 或 rv64gc_zfbfmin
      - -mabi=lp64d
      - readelf 验证输出为 RISC-V ELF
```

### 相对上游 triton-cpu 的关键修改

| 文件 | 修改内容 |
|------|----------|
| `triton_cpu.cc` | `add_vector_to_llvmir` 接受 `target_arch` 参数，按架构条件设置 `opts.x86`/`opts.armNeon` |
| `compiler.py` | 新增 `_TARGET_DEFAULTS`、`CPUOptions` 目标字段、`_effective_arch`/`_effective_features`、交叉编译管线 |
| `llvm.cc` | 新增 `set_target()` 绑定，扩展 `translate_to_asm()` 支持 `enable_fast_math` 参数 |
| `driver.py` | `load_binary()` 中新增外来 ELF 架构检测 |
| `qemu_runner.py` | 独立的 qemu-riscv64 执行工具 |

## 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `TRITON_CPU_RISCV64_CC` | 交叉编译器路径 | 自动检测：`riscv64-linux-gnu-gcc` 或 `riscv64-unknown-linux-gnu-gcc` |
| `TRITON_CPU_RISCV64_SYSROOT` | 交叉编译 sysroot 路径 | （无） |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | riscv64 版 `libTritonCPURuntime.so` 所在路径 | （无） |
| `TRITON_CPU_RISCV64_QEMU` | qemu 可执行文件路径 | 自动检测：`qemu-riscv64` |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | 交叉编译 SLEEF 库目录（含 `libsleef.a`）。设置后 `+v` 目标使用 RVVM1 数学函数；未设置或无效时回退到 `libm` | （无，回退到 libm） |
| `TRITON_DISABLE_OPENMP` | 在交叉编译中禁用 OpenMP | （无） |

## 验证方法

### 快速冒烟测试

```bash
TRITON_BACKENDS_IN_TREE=1 PYTHONPATH=python python3 test_riscv64.py
```

测试包含三个阶段：
1. **宿主 CPU 测试**（需要 torch）：x86 上运行 vector\_add
2. **交叉编译测试**：LLVM IR → riscv64 .so，readelf 确认 RISC-V 架构
3. **qemu 执行测试**：交叉编译的 kernel 在 qemu-riscv64 下运行并验证输出正确性

### 手动交叉编译测试

```python
from triton._C.libtriton import llvm

llvm.init_targets()

ir = '''
target triple = "riscv64-unknown-linux-gnu"
define void @my_kernel(ptr %p) { ret void }
'''

asm = llvm.translate_to_asm(
    ir, "riscv64-unknown-linux-gnu", "generic-rv64",
    "+m,+a,+f,+d,+c", [], False, False, False
)
print(asm)  # 输出 RISC-V 汇编
```

## 数据类型支持

| 类型 | riscv64 (rv64gc) 支持情况 | 行为 |
|------|---------------------------|------|
| f32 | 原生支持 | 直接 LLVM 降级 |
| f64 | 原生支持 | 直接 LLVM 降级 |
| BF16 | 基线提升至 FP32；`+zfbfmin` 不强制提升 | 由 `target_features` 决定 BF16 转换策略 |
| FP16 | 基线数学运算提升至 FP32；`+zfh` 不强制提升 | 由 `target_features` 决定 FP16 数学函数策略 |
| FP8 | 分解处理 | 类型转换分解为已支持的类型 |
| i32/i64 | 原生支持 | 直接 LLVM 降级 |

## 已知限制

- **RVV 优化（实验性）**：`+v` 目标通过 ConvertDotToRVV pass 将矩阵乘
  降级到向量 FMA 操作，LLVM 后端自动映射到 RVV 指令。基线 rv64gc
  使用通用 LLVM 降级。
- **libsleef RVV（已实现）**：`+v` 目标在 `TRITON_CPU_RISCV64_SLEEF_DIR`
  指向有效的交叉编译 SLEEF 库时使用 RVVM1 数学函数
  （`Sleef_sinfx_u10rvvm1` 等）。未设置时优雅回退到 `libm`。
- **交叉编译的 .so 无法在 x86 宿主加载**：`driver.py` 会检测外来 ELF
  并抛出明确错误，需使用 qemu 执行。
- **qemu 局限**：适用于正确性验证，不适用于性能基准测试。
  线程调度行为可能与真实硬件不同。

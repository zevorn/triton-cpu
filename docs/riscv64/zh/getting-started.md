# Triton CPU RISC-V 64 快速入门

本文档介绍如何搭建环境、构建 Triton CPU 并在 RISC-V 64 位目标上运行
Triton kernel（通过交叉编译 + qemu 用户态模拟）。

## 环境要求

### 宿主机系统

- Linux x86_64（已在 Ubuntu 22.04+、Arch Linux 上验证）
- Python 3.12+
- CMake 3.18+

### 交叉编译工具链

```bash
# Ubuntu/Debian
sudo apt install gcc-riscv64-linux-gnu g++-riscv64-linux-gnu \
    binutils-riscv64-linux-gnu qemu-user-static

# Arch Linux
sudo pacman -S riscv64-linux-gnu-gcc riscv64-linux-gnu-binutils qemu-user
```

验证工具链：

```bash
riscv64-linux-gnu-gcc --version   # 推荐 GCC 13+
qemu-riscv64 --version            # 推荐 QEMU 7.0+
```

### RISC-V Sysroot

交叉链接器需要访问 RISC-V 系统库：

```bash
# Ubuntu 自动提供 sysroot 在 /usr/riscv64-linux-gnu
ls /usr/riscv64-linux-gnu/lib/libc.so.6

# 如果使用自定义 sysroot：
export TRITON_CPU_RISCV64_SYSROOT=/path/to/riscv64-sysroot
```

## 构建 Triton CPU

```bash
git clone https://github.com/triton-lang/triton-cpu.git
cd triton-cpu

# 安装 Python 依赖并构建
pip install -e . --no-build-isolation -v

# 验证构建成功
TRITON_CPU_BACKEND=1 python -c "import triton; print('OK')"
```

## 构建 RISC-V SLEEF 数学库（可选）

SLEEF 为 RVV 提供向量化数学函数（sin、cos、exp、log）。
不构建 SLEEF 时，数学运算回退到标量 libm。

```bash
# 两阶段构建：先编译本地工具，再交叉编译库
make build-sleef-riscv64

# 验证 RVVM1 符号存在
riscv64-linux-gnu-nm --defined-only build/sleef-riscv64-install/lib/libsleef.a \
    | grep Sleef_sinfx_u10rvvm1
```

Makefile 中的测试目标会自动设置 `TRITON_CPU_RISCV64_SLEEF_DIR`。

## 运行测试

### 快速冒烟测试

```bash
make test-riscv64
```

执行三个测试：宿主机 CPU vector_add、riscv64 交叉编译、qemu 执行验证。

### 完整测试套件

```bash
# 后端 + 管线测试（含模型片段）
make test-riscv64-backend

# 参数化算子测试（1170+ 测试）
make test-riscv64-parametric-smoke   # 排除慢速测试
make test-riscv64-parametric         # 完整矩阵

# 全部测试
make test-riscv64-all
```

### 测试分层

| 目标 | 测试数 | 覆盖内容 |
|------|-------|---------|
| `test-riscv64` | 3 | 冒烟：宿主机 CPU、交叉编译、qemu |
| `test-riscv64-ops` | 26 | LLVM IR 算子 qemu 验证 |
| `test-riscv64-backend` | 136 | 后端 + 管线 + 模型片段 |
| `test-riscv64-parametric` | 1200 | 202 算子 x 5 形状 + 30 RVV |

## 编写 Triton Kernel

CPU 后端的 Triton kernel 写法与 GPU 完全相同，唯一区别是启动机制。

### 示例：向量加法

```python
import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

# 在宿主机 CPU 上运行
# 需要设置环境变量 TRITON_CPU_BACKEND=1
n = 1024
x = torch.randn(n)
y = torch.randn(n)
out = torch.empty(n)
grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=256)
```

### 交叉编译到 RISC-V

使用 `triton.compile()` API 指定 riscv64 目标：

```python
from triton.backends.compiler import GPUTarget

src = triton.compiler.ASTSource(
    fn=vector_add_kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32",
               "n": "i32", "BLOCK_SIZE": "constexpr"},
    constexprs={"BLOCK_SIZE": 256},
)

# 编译到 riscv64 基线
compiled = triton.compile(
    src,
    target=GPUTarget("cpu", "riscv64", 0),
)

# 编译并启用 RVV 向量扩展
compiled_rvv = triton.compile(
    src,
    target=GPUTarget("cpu", "riscv64", 0),
    options={"target_features": "+m,+a,+f,+d,+c,+v"},
)

# 访问编译产物
asm = compiled.asm["asm"]       # RISC-V 汇编
so_bytes = compiled.asm["so"]   # 交叉链接的共享库 (ELF)
```

### 在 QEMU 下执行

使用 `QemuRunner` 执行交叉编译的 kernel：

```python
from triton.backends.cpu.qemu_runner import QemuRunner

runner = QemuRunner(target_features="+m,+a,+f,+d,+c,+v")
output, expected = runner.run_vector_add(
    compiled_rvv.asm["so"],
    compiled_rvv.metadata.name,
    n=1024, block_size=256,
)
```

### 模型片段测试

除了基础算子，还支持更复杂的模型片段级 kernel：

```python
# Softmax（单遍行归约）
output, expected = runner.run_softmax(
    softmax_compiled.asm["so"], softmax_compiled.metadata.name,
    n_rows=64, n_cols=256, block_size=256,
)

# LayerNorm（多遍归约）
out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = \
    runner.run_layernorm_fwd(
        layernorm_compiled.asm["so"], layernorm_compiled.metadata.name,
        M=32, N=128, block_size=128,
    )

# MLP（三 kernel 链式组合：matmul → GELU → matmul）
output, expected = runner.run_mlp(
    matmul1_so_bytes=mm1.asm["so"], matmul1_name=mm1.metadata.name,
    gelu_so_bytes=gelu.asm["so"], gelu_name=gelu.metadata.name,
    matmul2_so_bytes=mm2.asm["so"], matmul2_name=mm2.metadata.name,
    M=16, K=64, H=128, N=64,
)
```

## 环境变量参考

| 变量 | 用途 | 默认值 |
|------|------|--------|
| `TRITON_CPU_BACKEND` | 启用 CPU 后端 | 未设置 |
| `TRITON_CPU_RISCV64_CC` | 交叉编译器路径 | 自动检测 |
| `TRITON_CPU_RISCV64_SYSROOT` | 交叉链接 sysroot | `/usr/riscv64-linux-gnu` |
| `TRITON_CPU_RISCV64_RUNTIME_DIR` | libTritonCPURuntime.so 路径 | 未设置 |
| `TRITON_CPU_RISCV64_SLEEF_DIR` | 交叉编译 SLEEF 库路径 | 未设置（回退 libm） |
| `TRITON_CPU_RISCV64_QEMU` | qemu-riscv64 路径 | 自动检测 |
| `TRITON_DISABLE_OPENMP` | 禁用 OpenMP 并行 | 未设置（启用） |
| `OMP_NUM_THREADS` | OpenMP 线程数 | 系统核心数 |

## 支持的 RISC-V 扩展

| 特征标志 | GCC -march | 效果 |
|---------|------------|------|
| `+m,+a,+f,+d,+c` | `rv64gc` | 基线（必需） |
| `+v` | `rv64gcv` | RVV 向量指令 + SLEEF RVVM1 数学库 |
| `+zfbfmin` | `rv64gc_zfbfmin` | BF16 硬件转换（fcvt.bf16.s） |
| `+zfh` | `rv64gc_zfh` | FP16 硬件运算（fadd.h） |
| 未知特征 | `rv64gc`（警告） | 安全回退并打印警告 |

## 多核并行

Triton CPU 通过 OpenMP 将 grid point 映射到多个线程。每个
`tl.program_id(axis)` 返回当前线程的网格坐标。

```python
# 16 个 grid point，4 个线程
kernel[(16,)](x, y, out, n, BLOCK_SIZE=1024)
# OMP_NUM_THREADS=4 时：每个线程处理 4 个 block
```

qemu-riscv64 用户态模式完整支持 OpenMP 多线程（pthread 映射为宿主机线程）。

## 常见问题

### "Torch not compiled with CUDA enabled"

运行时需设置 `TRITON_CPU_BACKEND=1`：

```bash
TRITON_CPU_BACKEND=1 python your_script.py
```

### 找不到交叉编译器

安装 `riscv64-linux-gnu-gcc` 或手动指定路径：

```bash
export TRITON_CPU_RISCV64_CC=/opt/riscv/bin/riscv64-unknown-linux-gnu-gcc
```

### QEMU 执行失败

确认 sysroot 包含所需的库：

```bash
qemu-riscv64 -L /usr/riscv64-linux-gnu /usr/riscv64-linux-gnu/bin/ls
```

### SLEEF 测试被跳过

需要先构建 RISC-V SLEEF 库：

```bash
make build-sleef-riscv64
```

### 向量库测试失败

确认 `test_math.py` 的向量大小检测与后端一致：

```bash
# 运行 x86 向量库测试
TRITON_CPU_BACKEND=1 python -m pytest python/test/unit/cpu/test_math.py --device=cpu -q
```

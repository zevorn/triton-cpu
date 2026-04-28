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

### 包含 RISC-V 目标的 LLVM

Triton 预编译的 LLVM 包仅包含 X86/NVPTX/AMDGPU 目标，不含 RISC-V。必须从源码构建带 RISC-V 的 LLVM：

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

编译流水线的内部设计见 [架构文档](architecture.md)。

## 构建 Triton CPU

```bash
git clone https://github.com/triton-lang/triton-cpu.git
cd triton-cpu
git submodule update --init third_party/sleef

# 方法 1：pip 安装（简易）
pip install -e . --no-build-isolation -v

# 方法 2：使用自定义 LLVM 构建目录（指向上面编译的 RISCV LLVM）
LLVM_BUILD=/path/to/llvm-project/build
cmake . -G Ninja -B build/riscv \
  -DTRITON_CODEGEN_BACKENDS="nvidia;amd;cpu" \
  -DLLVM_INCLUDE_DIRS=$LLVM_BUILD/include \
  -DLLVM_LIBRARY_DIR=$LLVM_BUILD/lib \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
  -DLLD_DIR=$LLVM_BUILD/lib/cmake/lld \
  -DCMAKE_CXX_FLAGS="-Wno-error=stringop-overflow"
ninja -C build/riscv -j4

# 验证构建成功
TRITON_CPU_BACKEND=1 python -c "import triton; print('OK')"
```

> **注意**: GCC 15+ 会在 `TritonGPUToLLVM/ControlFlowOpToLLVM.cpp` 中产生误报的 `stringop-overflow` 警告。`-Wno-error=stringop-overflow` 用于规避此问题。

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
SLEEF 集成的技术细节见 [架构文档](architecture.md)。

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

完整的测试覆盖矩阵见 [参考手册](reference.md)。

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

更多 QemuRunner 方法和支持的模型片段（Softmax、LayerNorm、MLP）见 [参考手册](reference.md)。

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

完整的环境变量列表和支持的 RISC-V 扩展见 [参考手册](reference.md)。

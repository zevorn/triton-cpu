# CPU 后端交叉编译内部设计

本文档面向开发者，介绍 triton-cpu 后端交叉编译支持的内部设计，
便于理解和扩展 riscv64 代码路径。

## 目标解析流程

```
GPUTarget("cpu", arch, warp_size=0)
        │
        v
CPUBackend.__init__(target)
  ├─ arch == 宿主架构 → 原生路径（与上游一致）
  └─ arch != 宿主架构 → 查找 _TARGET_DEFAULTS[arch]
       ├─ 找到   → 从默认值设置 cpu_arch/cpu_name/cpu_features
       └─ 未找到 → 抛出 ValueError
        │
        v
parse_options(opts)
  ├─ 从 _TARGET_DEFAULTS 填充 target_{arch,triple,cpu,features,abi}
  ├─ 校验：如果设置了任一 target 字段，则所有字段必须齐全
  └─ 校验：target_arch 必须出现在 target_triple 中
        │
        v
CPUOptions(target_arch="riscv64", target_triple="riscv64-unknown-linux-gnu",
           target_cpu="generic-rv64", target_features="+m,+a,+f,+d,+c",
           target_abi="lp64d")
```

## 编译阶段分支逻辑

每个阶段通过检查 `options.target_triple` 判断走原生路径还是交叉路径。

### make_tttcir（目标特定 TritonCPU IR）

使用 `_effective_arch(opt)` 和 `_effective_features(opt)` 获取有效目标信息，
当选项中有值时使用选项值，否则回退到宿主检测值。

riscv64 分支行为：
- 不启用 BF16 dot product（需要 aarch64+neon）
- 不启用 AMX（需要 amx-tile）
- 不启用 FMA dot（需要 avx512f）
- 走 `convert_dot_generic` 通用路径
- BF16 始终提升到 FP32
- BF16 转换始终进行分解
- FP8 转换始终进行分解

### make_llir（LLVM IR 生成）

```python
if options.target_triple:
    llvm.set_target(mod, triple, cpu, features)       # 显式设置目标
    llvm.optimize_module(mod, O3, cpu, features, [],   # 目标感知优化
                         enable_fp_fusion)
else:
    llvm.set_host_target(mod)                          # 宿主目标
    llvm.optimize_module(mod, O3)                      # 宿主优化
```

向量降级通过 `_effective_arch()` 传递给 `add_vector_to_llvmir`：
- x86\_64: 设置 `opts.x86 = true`
- aarch64: 设置 `opts.armNeon = true`
- riscv64: 不设置架构特定标志，使用 OuterProduct 降级

### make_asm（汇编生成）

```python
if options.target_triple:
    llvm.translate_to_asm(src, triple, cpu, features,
                          [], fp_fusion, False, fast_math)
else:
    llvm.translate_to_host_asm(src, fp_fusion, fast_math)
```

### make_so（共享库链接）

```python
if options.target_triple:
    _cross_build("kernel", asm_path, tmpdir, options)
    # 使用 riscv64-linux-gnu-gcc
    # 传入 -march=rv64gc, -mabi=lp64d
    # 链接 -lm，可选 -lTritonCPURuntime，可选 -fopenmp
    # 通过 readelf 或内部 ELF 解析器验证输出
else:
    _build(...)  # 原生宿主构建，链接 sleef
```

## 添加新目标架构

1. 在 `compiler.py` 的 `_TARGET_DEFAULTS` 中添加条目：

```python
_TARGET_DEFAULTS = {
    "riscv64": { ... },
    "aarch64": {
        "target_arch": "aarch64",
        "target_triple": "aarch64-linux-gnu",
        "target_cpu": "generic",
        "target_features": "+neon",
        "target_abi": "",
    },
}
```

2. 在 `_find_cross_compiler()` 中添加该架构的交叉编译器候选名称。

3. 更新 `_cross_build()` 以从新目标的 features 和 ABI 推导 `-march`/`-mabi` 标志。

4. 更新 `_validate_elf_machine()` 添加新的 ELF machine 常量。

5. 如需要，更新 `driver.py` 中的 `_ELF_MACHINES` 常量。

6. 确保 LLVM 构建时在 `LLVM_TARGETS_TO_BUILD` 中包含新目标。

## C++ 绑定修改

### triton_cpu.cc: add_vector_to_llvmir

```cpp
m.def("add_vector_to_llvmir",
      [](mlir::PassManager &pm, bool reassoc_fp_reduction,
         const std::string &target_arch) {
        mlir::ConvertVectorToLLVMPassOptions opts;
        opts.reassociateFPReductions = reassoc_fp_reduction;
        if (target_arch == "x86_64" || ...) {
          opts.x86 = true;
        } else if (target_arch == "aarch64" || ...) {
          opts.armNeon = true;
        }
        // riscv64 及未知架构：不设置架构特定标志
        opts.vectorContractLowering = OuterProduct;
        pm.addPass(createConvertVectorToLLVMPass(opts));
      });
```

### llvm.cc: set_target

```cpp
m.def("set_target",
      [](llvm::Module *mod, const std::string &triple,
         const std::string &cpu, const std::string &features) {
        mod->setTargetTriple(Triple(triple));
        auto target = TargetRegistry::lookupTarget(...);
        auto machine = target->createTargetMachine(
            triple, cpu, features, {}, Reloc::PIC_);
        mod->setDataLayout(machine->createDataLayout());
      });
```

### llvm.cc: translate_to_asm

扩展了 `enable_fast_math` 参数（默认 `false`），
使交叉目标的行为与 `translate_to_host_asm` 一致。

## 外来 ELF 检测

`driver.py` 在调用 `ctypes.LoadLibrary` 之前读取 ELF 头部的 `e_machine`
字段（偏移 18 字节）。已知的机器码：

| 架构 | e_machine 值 |
|------|-------------|
| x86\_64 | 62 |
| aarch64 | 183 |
| riscv64 | 243 |

若二进制的机器码与宿主不匹配，抛出 `RuntimeError` 并提示使用 qemu 执行。

## qemu 执行工具

`qemu_runner.py` 提供 `QemuRunner` 类用于测试阶段的验证：

1. 将 kernel `.so` 写入临时目录
2. 生成使用 `dlopen`/`dlsym` 加载 kernel 的 C 测试驱动程序
3. 使用交叉编译器将驱动程序编译为 riscv64 可执行文件
4. 通过 `qemu-riscv64 -L <sysroot>` 执行
5. 通过二进制文件传递输入/输出数据
6. 返回 numpy 数组供宿主侧结果对比

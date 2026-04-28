# CPU Backend Cross-Compilation Internal Design

This document is intended for developers and describes the internal design of
cross-compilation support in the triton-cpu backend, to aid understanding and
extension of the riscv64 code path.

## Target Resolution Flow

```
GPUTarget("cpu", arch, warp_size=0)
        │
        v
CPUBackend.__init__(target)
  ├─ arch == host architecture → native path (same as upstream)
  └─ arch != host architecture → look up _TARGET_DEFAULTS[arch]
       ├─ found   → set cpu_arch/cpu_name/cpu_features from defaults
       └─ not found → raise ValueError
        │
        v
parse_options(opts)
  ├─ populate target_{arch,triple,cpu,features,abi} from _TARGET_DEFAULTS
  ├─ validation: if any target field is set, all fields must be present
  └─ validation: target_arch must appear in target_triple
        │
        v
CPUOptions(target_arch="riscv64", target_triple="riscv64-unknown-linux-gnu",
           target_cpu="generic-rv64", target_features="+m,+a,+f,+d,+c",
           target_abi="lp64d")
```

## Compilation Stage Branching Logic

Each stage checks `options.target_triple` to determine whether to take the
native path or the cross-compilation path.

### make_tttcir (Target-Specific TritonCPU IR)

Uses `_effective_arch(opt)` and `_effective_features(opt)` to obtain effective
target information; uses option values when present, otherwise falls back to
host detection values.

riscv64 branch behavior:
- Does not enable BF16 dot product (requires aarch64+neon)
- Does not enable AMX (requires amx-tile)
- Does not enable FMA dot (requires avx512f)
- Takes the `convert_dot_generic` generic path
- BF16 is always promoted to FP32
- BF16 conversion is always decomposed
- FP8 conversion is always decomposed

### make_llir (LLVM IR Generation)

```python
if options.target_triple:
    llvm.set_target(mod, triple, cpu, features)       # Explicitly set target
    llvm.optimize_module(mod, O3, cpu, features, [],   # Target-aware optimization
                         enable_fp_fusion)
else:
    llvm.set_host_target(mod)                          # Host target
    llvm.optimize_module(mod, O3)                      # Host optimization
```

Vector lowering passes the architecture via `_effective_arch()` to `add_vector_to_llvmir`:
- x86\_64: sets `opts.x86 = true`
- aarch64: sets `opts.armNeon = true`
- riscv64: does not set architecture-specific flags, uses OuterProduct lowering

### make_asm (Assembly Generation)

```python
if options.target_triple:
    llvm.translate_to_asm(src, triple, cpu, features,
                          [], fp_fusion, False, fast_math)
else:
    llvm.translate_to_host_asm(src, fp_fusion, fast_math)
```

### make_so (Shared Library Linking)

```python
if options.target_triple:
    _cross_build("kernel", asm_path, tmpdir, options)
    # Uses riscv64-linux-gnu-gcc
    # Passes -march=rv64gc, -mabi=lp64d
    # Links -lm, optionally -lTritonCPURuntime, optionally -fopenmp
    # Verifies output via readelf or internal ELF parser
else:
    _build(...)  # Native host build, links sleef
```

## Adding a New Target Architecture

1. Add an entry in `_TARGET_DEFAULTS` in `compiler.py`:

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

2. Add cross-compiler candidate names for the architecture in `_find_cross_compiler()`.

3. Update `_cross_build()` to derive `-march`/`-mabi` flags from the new target's features and ABI.

4. Update `_validate_elf_machine()` to add the new ELF machine constant.

5. If needed, update the `_ELF_MACHINES` constant in `driver.py`.

6. Ensure the LLVM build includes the new target in `LLVM_TARGETS_TO_BUILD`.

## C++ Binding Modifications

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
        // riscv64 and unknown architectures: no architecture-specific flags set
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

Extended with an `enable_fast_math` parameter (default `false`),
making the cross-target behavior consistent with `translate_to_host_asm`.

## Foreign ELF Detection

`driver.py` reads the `e_machine` field (offset 18 bytes) from the ELF header
before calling `ctypes.LoadLibrary`. Known machine codes:

| Architecture | e_machine Value |
|------|-------------|
| x86\_64 | 62 |
| aarch64 | 183 |
| riscv64 | 243 |

If the binary's machine code does not match the host, a `RuntimeError` is raised
with a message suggesting to use qemu for execution.

## qemu Execution Utility

`qemu_runner.py` provides the `QemuRunner` class for test-phase verification:

1. Write the kernel `.so` to a temporary directory
2. Generate a C test driver that loads the kernel via `dlopen`/`dlsym`
3. Compile the driver to a riscv64 executable using the cross-compiler
4. Execute via `qemu-riscv64 -L <sysroot>`
5. Pass input/output data through binary files
6. Return numpy arrays for host-side result comparison

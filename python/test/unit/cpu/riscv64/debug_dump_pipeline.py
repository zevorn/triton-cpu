"""
Dump every compilation stage of a simple vector_add kernel for RISC-V 64.

Stages produced (in order):
  0. source   -- Original Python source (Triton DSL)
  1. ttir     -- Triton IR (generic, after inlining/CSE/canonicalize)
  2. ttcir    -- TritonCPU IR (memory/elementwise/dot ops converted)
  3. tttcir   -- Target TritonCPU IR (RVV-specific lowering)
  4. llir     -- LLVM IR (after MLIR->LLVM conversion + O3 opt)
  5. asm      -- RISC-V assembly
  6. so       -- Shared object (ELF binary)
  7. disasm   -- objdump disassembly (bonus, requires cross-toolchain)

Usage:
    python debug_dump_pipeline.py [OUTPUT_DIR]

All artifacts are written to OUTPUT_DIR (default: build/riscv64-debug).
"""

import inspect
import os
import shutil
import subprocess
import sys

import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


STAGE_DESCRIPTIONS = [
    ("0_source.py",    "Original Python/Triton DSL source"),
    ("1_ttir.mlir",    "Triton IR (generic optimizations)"),
    ("2_ttcir.mlir",   "TritonCPU IR (CPU dialect conversion)"),
    ("3_tttcir.mlir",  "Target TritonCPU IR (RVV lowering)"),
    ("4_llir.ll",      "LLVM IR (after O3 optimization)"),
    ("5_asm.s",        "RISC-V assembly"),
    ("6_kernel.so",    "Shared object (ELF binary)"),
    ("7_disasm.txt",   "objdump disassembly"),
]

TARGET_FEATURES = "+m,+a,+f,+d,+c,+v,+zfh,+zvfh"


def dump_pipeline(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    os.environ.setdefault("TRITON_CPU_BACKEND", "1")
    os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

    from triton._C.libtriton import ir, llvm
    from triton.backends.compiler import GPUTarget
    from triton.backends.cpu.compiler import CPUBackend
    from triton.compiler.compiler import ASTSource

    llvm.init_targets()

    # ---- Step 0: source ----
    source = inspect.getsource(vector_add_kernel.fn)
    _write_text(output_dir, 0, source)

    # ---- Prepare backend & options ----
    target = GPUTarget("cpu", "riscv64", 1)
    backend = CPUBackend(target)

    options_dict = {
        "target_arch": "riscv64",
        "target_triple": "riscv64-unknown-linux-gnu",
        "target_cpu": "generic-rv64",
        "target_features": TARGET_FEATURES,
        "target_abi": "lp64d",
    }
    options = backend.parse_options(options_dict)

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()

    src_obj = ASTSource(
        fn=vector_add_kernel,
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "out_ptr": "*fp32",
            "n_elements": "i32",
        },
        constexprs={"BLOCK_SIZE": 1024},
    )
    module = src_obj.make_ir(target, options, codegen_fns, module_map, context)

    metadata = {"target": target, **options.__dict__}

    # ---- Run each stage ----
    stages = {}
    backend.add_stages(stages, options, src_obj.language)

    ttir_mod = stages["ttir"](module, metadata)
    _write_text(output_dir, 1, str(ttir_mod))

    ttcir_mod = stages["ttcir"](ttir_mod, metadata)
    _write_text(output_dir, 2, str(ttcir_mod))

    tttcir_mod = stages["tttcir"](ttcir_mod, metadata)
    _write_text(output_dir, 3, str(tttcir_mod))

    llir_str = stages["llir"](tttcir_mod, metadata)
    _write_text(output_dir, 4, llir_str)

    asm_str = stages["asm"](llir_str, metadata)
    _write_text(output_dir, 5, asm_str)

    so_bytes = stages["so"](asm_str, metadata)
    so_path = os.path.join(output_dir, STAGE_DESCRIPTIONS[6][0])
    with open(so_path, "wb") as f:
        f.write(so_bytes)
    print(f"[6/7] {STAGE_DESCRIPTIONS[6][1]:<40s} -> {so_path}")

    # ---- Bonus: objdump disassembly ----
    objdump = shutil.which("riscv64-linux-gnu-objdump")
    if objdump:
        ret = subprocess.run(
            [objdump, "-d", "-M", "no-aliases", so_path],
            capture_output=True, text=True,
        )
        if ret.returncode == 0:
            _write_text(output_dir, 7, ret.stdout)
        else:
            print(f"[7/7] objdump failed: {ret.stderr.strip()}")
    else:
        print("[7/7] disasm SKIPPED (riscv64-linux-gnu-objdump not found)")

    # ---- Summary ----
    readme = _build_readme(options_dict)
    readme_path = os.path.join(output_dir, "README.txt")
    with open(readme_path, "w") as f:
        f.write(readme)

    print(f"\nAll artifacts in: {output_dir}")


def _write_text(output_dir, stage_idx, content):
    filename, desc = STAGE_DESCRIPTIONS[stage_idx]
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        f.write(content)
    print(f"[{stage_idx}/7] {desc:<40s} -> {path}")


def _build_readme(options_dict):
    lines = [
        "Triton CPU -> RISC-V Compilation Pipeline Debug Output",
        "=" * 56,
        "",
        "Kernel: vector_add_kernel(x, y, out, n, BLOCK_SIZE=1024)",
        f"Target: {options_dict['target_triple']} ({options_dict['target_cpu']})",
        f"Features: {options_dict['target_features']}",
        "",
        f"{'Stage':<6s} {'File':<22s} Description",
        "-" * 56,
    ]
    for i, (filename, desc) in enumerate(STAGE_DESCRIPTIONS):
        lines.append(f"{i:<6d} {filename:<22s} {desc}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out = sys.argv[1]
    else:
        root = os.path.realpath(os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "..", "..", ".."))
        out = os.path.join(root, "build", "riscv64-debug")
    dump_pipeline(os.path.realpath(out))

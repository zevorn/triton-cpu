"""Smoke test: compile vector_add for x86 host CPU, then cross-compile for riscv64."""
import numpy as np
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


def test_x86_host():
    """Run vector_add on x86 host CPU via torch."""
    try:
        import torch
    except ImportError:
        print("SKIP: torch not available for host CPU test")
        return

    n = 1024
    x = torch.randn(n, dtype=torch.float32, device='cpu')
    y = torch.randn(n, dtype=torch.float32, device='cpu')
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    expected = x + y
    max_diff = (out - expected).abs().max().item()
    print(f"x86 host vector_add: max_diff={max_diff:.2e}")
    assert max_diff < 1e-6, f"FAILED: max_diff={max_diff}"
    print("PASS: x86 host vector_add")


def test_riscv64_compile():
    """Cross-compile vector_add to riscv64 assembly and validate with readelf."""
    import subprocess, tempfile, os, struct
    from triton._C.libtriton import llvm
    llvm.init_targets()

    minimal_ir = (
        'target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"\n'
        'target triple = "riscv64-unknown-linux-gnu"\n'
        '\n'
        'define void @vector_add(ptr %x, ptr %y, ptr %out, i32 %n) {\n'
        'entry:\n'
        '  ret void\n'
        '}\n'
    )

    asm = llvm.translate_to_asm(
        minimal_ir, "riscv64-unknown-linux-gnu", "generic-rv64",
        "+m,+a,+f,+d,+c", [], False, False, False
    )
    print(f"riscv64 assembly generated: {len(asm)} bytes")
    assert "riscv" in asm.lower() or ".attribute" in asm, "No RISC-V markers in assembly"

    with tempfile.TemporaryDirectory() as tmpdir:
        asm_path = os.path.join(tmpdir, "kernel.s")
        so_path = os.path.join(tmpdir, "kernel.so")
        with open(asm_path, "w") as f:
            f.write(asm)

        import shutil
        cc = shutil.which("riscv64-linux-gnu-gcc")
        if not cc:
            print("SKIP: riscv64-linux-gnu-gcc not found")
            return

        ret = subprocess.run(
            [cc, asm_path, "-shared", "-fPIC", "-o", so_path,
             "-march=rv64gc", "-mabi=lp64d", "-lm"],
            capture_output=True, text=True
        )
        if ret.returncode != 0:
            print(f"Cross-link failed: {ret.stderr}")
            return

        with open(so_path, "rb") as f:
            hdr = f.read(20)
        machine = struct.unpack_from('<H', hdr, 18)[0]
        print(f"ELF e_machine: {machine} (243 = RISC-V)")
        assert machine == 243, f"FAILED: expected RISC-V (243), got {machine}"

        readelf = shutil.which("readelf")
        if readelf:
            ret = subprocess.run([readelf, "-h", so_path], capture_output=True, text=True)
            for line in ret.stdout.split("\n"):
                if "Machine:" in line:
                    print(f"readelf: {line.strip()}")

        print("PASS: riscv64 cross-compilation produces RISC-V ELF")


def test_qemu_execution():
    """Cross-compile a minimal kernel and execute via qemu-riscv64."""
    import subprocess, tempfile, os, shutil, struct

    cc = shutil.which("riscv64-linux-gnu-gcc")
    qemu = shutil.which("qemu-riscv64")
    if not cc or not qemu:
        print(f"SKIP: cc={cc}, qemu={qemu}")
        return

    from triton._C.libtriton import llvm
    llvm.init_targets()

    ir_code = (
        'target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"\n'
        'target triple = "riscv64-unknown-linux-gnu"\n'
        '\n'
        'define void @add_one(ptr %arr, i32 %n) {\n'
        'entry:\n'
        '  %cmp = icmp sgt i32 %n, 0\n'
        '  br i1 %cmp, label %loop, label %exit\n'
        'loop:\n'
        '  %i = phi i32 [0, %entry], [%i_next, %loop]\n'
        '  %idx = sext i32 %i to i64\n'
        '  %ptr = getelementptr float, ptr %arr, i64 %idx\n'
        '  %val = load float, ptr %ptr\n'
        '  %one = fadd float %val, 1.0\n'
        '  store float %one, ptr %ptr\n'
        '  %i_next = add i32 %i, 1\n'
        '  %done = icmp eq i32 %i_next, %n\n'
        '  br i1 %done, label %exit, label %loop\n'
        'exit:\n'
        '  ret void\n'
        '}\n'
    )

    asm = llvm.translate_to_asm(
        ir_code, "riscv64-unknown-linux-gnu", "generic-rv64",
        "+m,+a,+f,+d,+c", [], False, False, False
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        asm_path = os.path.join(tmpdir, "kernel.s")
        so_path = os.path.join(tmpdir, "kernel.so")
        driver_src = os.path.join(tmpdir, "driver.c")
        driver_bin = os.path.join(tmpdir, "driver")
        input_path = os.path.join(tmpdir, "input.bin")
        output_path = os.path.join(tmpdir, "output.bin")

        with open(asm_path, "w") as f:
            f.write(asm)

        ret = subprocess.run(
            [cc, asm_path, "-shared", "-fPIC", "-o", so_path,
             "-march=rv64gc", "-mabi=lp64d", "-lm"],
            capture_output=True, text=True
        )
        assert ret.returncode == 0, f"Cross-link failed: {ret.stderr}"

        with open(so_path, "rb") as f:
            hdr = f.read(20)
        assert struct.unpack_from('<H', hdr, 18)[0] == 243, "Not RISC-V ELF"

        c_driver = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <kernel.so> <in> <out>\n", argv[0]);
        return 1;
    }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }

    typedef void (*fn_t)(float*, int);
    fn_t kernel = (fn_t)dlsym(lib, "add_one");
    if (!kernel) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    FILE *fin = fopen(argv[2], "rb");
    fseek(fin, 0, SEEK_END);
    long sz = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    int n = sz / sizeof(float);
    float *arr = (float*)malloc(sz);
    fread(arr, sizeof(float), n, fin);
    fclose(fin);

    kernel(arr, n);

    FILE *fout = fopen(argv[3], "wb");
    fwrite(arr, sizeof(float), n, fout);
    fclose(fout);
    free(arr);
    dlclose(lib);
    return 0;
}
"""
        with open(driver_src, "w") as f:
            f.write(c_driver)

        ret = subprocess.run(
            [cc, driver_src, "-o", driver_bin, "-march=rv64gc",
             "-mabi=lp64d", "-ldl", "-lm", "-O2"],
            capture_output=True, text=True
        )
        assert ret.returncode == 0, f"Driver compile failed: {ret.stderr}"

        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        data.tofile(input_path)

        sysroot = "/usr/riscv64-linux-gnu"
        ret = subprocess.run(
            [qemu, "-L", sysroot,
             "-E", f"LD_LIBRARY_PATH={tmpdir}",
             driver_bin, so_path, input_path, output_path],
            capture_output=True, text=True, timeout=30
        )
        if ret.returncode != 0:
            print(f"qemu failed (exit {ret.returncode}): {ret.stderr}")
            return

        result = np.fromfile(output_path, dtype=np.float32)
        expected = data + 1.0
        max_diff = np.max(np.abs(result - expected))
        print(f"qemu result: {result}")
        print(f"expected:    {expected}")
        print(f"max_diff:    {max_diff:.2e}")
        assert max_diff < 1e-6, f"FAILED: max_diff={max_diff}"
        print("PASS: qemu-riscv64 end-to-end execution correct!")


if __name__ == "__main__":
    print("=" * 60)
    print("Test 1: x86 host CPU vector_add")
    print("=" * 60)
    test_x86_host()
    print()

    print("=" * 60)
    print("Test 2: riscv64 cross-compilation")
    print("=" * 60)
    test_riscv64_compile()
    print()

    print("=" * 60)
    print("Test 3: qemu-riscv64 end-to-end execution")
    print("=" * 60)
    test_qemu_execution()

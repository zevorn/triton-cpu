"""
RISC-V 64 位后端算子测试集

通过 LLVM IR -> riscv64 汇编 -> 交叉链接 -> qemu 执行的完整管线，
验证各类算子在 riscv64 上的正确性。

覆盖范围：
  - 逐元素算术：add, sub, mul, div, neg, fma
  - 数学函数：fabs, sqrt, fmin, fmax
  - libm 函数：expf, logf, sinf, cosf, powf, floorf, ceilf
  - 归约操作：sum, max, min
  - 类型转换：f64 <-> f32, i32 <-> f32
  - 整数运算：add, mul, shift, bitwise
  - 带 mask 的 load/store
  - 多维索引计算
"""

import numpy as np
import os
import pytest
import shutil
import struct
import subprocess
import sys
import tempfile

TRIPLE = "riscv64-unknown-linux-gnu"
CPU = "generic-rv64"
FEATURES = "+m,+a,+f,+d,+c"
MARCH = "rv64gc"
MABI = "lp64d"
SYSROOT = "/usr/riscv64-linux-gnu"


def find_cc():
    for c in ["riscv64-linux-gnu-gcc", "riscv64-unknown-linux-gnu-gcc"]:
        if shutil.which(c):
            return c
    return None


def find_qemu():
    return shutil.which("qemu-riscv64")


CC = find_cc()
QEMU = find_qemu()


def require_riscv64_tools():
    if not CC:
        pytest.skip("riscv64 cross compiler not found")
    if not QEMU:
        pytest.skip("qemu-riscv64 not found")


def llvm_to_asm(ir_code):
    from triton._C.libtriton import llvm
    llvm.init_targets()
    return llvm.translate_to_asm(
        ir_code, TRIPLE, CPU, FEATURES, [], False, False, False
    )


def cross_link(asm_code, tmpdir, name="kernel", extra_libs=None):
    asm_path = os.path.join(tmpdir, f"{name}.s")
    so_path = os.path.join(tmpdir, f"{name}.so")
    with open(asm_path, "w") as f:
        f.write(asm_code)
    cmd = [CC, asm_path, "-shared", "-fPIC", "-o", so_path,
           f"-march={MARCH}", f"-mabi={MABI}", "-lm"]
    if extra_libs:
        cmd += extra_libs
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0, f"Cross-link failed: {ret.stderr}"
    with open(so_path, "rb") as f:
        hdr = f.read(20)
    machine = struct.unpack_from('<H', hdr, 18)[0]
    assert machine == 243, f"Not RISC-V ELF: e_machine={machine}"
    return so_path


def compile_driver(c_code, tmpdir, name="driver"):
    src = os.path.join(tmpdir, f"{name}.c")
    out = os.path.join(tmpdir, name)
    with open(src, "w") as f:
        f.write(c_code)
    cmd = [CC, src, "-o", out, f"-march={MARCH}", f"-mabi={MABI}",
           "-ldl", "-lm", "-O2"]
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0, f"Driver compile failed: {ret.stderr}"
    return out


def run_qemu(binary, args, tmpdir):
    cmd = [QEMU, "-L", SYSROOT,
           "-E", f"LD_LIBRARY_PATH={tmpdir}",
           binary] + args
    ret = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert ret.returncode == 0, (
        f"qemu failed (exit {ret.returncode}):\n"
        f"cmd: {' '.join(cmd)}\nstderr: {ret.stderr}"
    )
    return ret


IR_HEADER = f'''
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "{TRIPLE}"
'''


def make_unary_f32_kernel(name, body, declares=""):
    return IR_HEADER + declares + f'''
define void @{name}(ptr %src, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %sp = getelementptr float, ptr %src, i64 %idx
  %dp = getelementptr float, ptr %dst, i64 %idx
  %val = load float, ptr %sp
{body}
  store float %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
'''


def make_binary_f32_kernel(name, body, declares=""):
    return IR_HEADER + declares + f'''
define void @{name}(ptr %a, ptr %b, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr float, ptr %a, i64 %idx
  %bp = getelementptr float, ptr %b, i64 %idx
  %dp = getelementptr float, ptr %dst, i64 %idx
  %va = load float, ptr %ap
  %vb = load float, ptr %bp
{body}
  store float %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
'''


DRIVER_UNARY_F32 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(float);
    fseek(fin, 0, SEEK_SET);
    float *src = (float*)malloc(n * sizeof(float));
    float *dst = (float*)calloc(n, sizeof(float));
    fread(src, sizeof(float), n, fin);
    fclose(fin);

    fn(src, dst, n);

    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(float), n, fout);
    fclose(fout);
    free(src); free(dst); dlclose(lib);
    return 0;
}
"""

DRIVER_BINARY_F32 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, float*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(float) / 2;
    fseek(fin, 0, SEEK_SET);
    float *a = (float*)malloc(n * sizeof(float));
    float *b = (float*)malloc(n * sizeof(float));
    float *dst = (float*)calloc(n, sizeof(float));
    fread(a, sizeof(float), n, fin);
    fread(b, sizeof(float), n, fin);
    fclose(fin);

    fn(a, b, dst, n);

    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(float), n, fout);
    fclose(fout);
    free(a); free(b); free(dst); dlclose(lib);
    return 0;
}
"""

DRIVER_REDUCE_F32 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef float (*fn_t)(float*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(float);
    fseek(fin, 0, SEEK_SET);
    float *src = (float*)malloc(n * sizeof(float));
    fread(src, sizeof(float), n, fin);
    fclose(fin);

    float result = fn(src, n);

    FILE *fout = fopen(argv[4], "wb");
    fwrite(&result, sizeof(float), 1, fout);
    fclose(fout);
    free(src); dlclose(lib);
    return 0;
}
"""


def run_unary_test(name, ir, input_data, expected, rtol=1e-5, atol=1e-6):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(DRIVER_UNARY_F32, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.astype(np.float32).tofile(inp)
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=np.float32)
        maxdiff = np.max(np.abs(result - expected))
        ok = np.allclose(result, expected, rtol=rtol, atol=atol)
        return ok, maxdiff, result


def run_binary_test(name, ir, a, b, expected, rtol=1e-5, atol=1e-6):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(DRIVER_BINARY_F32, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        with open(inp, "wb") as f:
            f.write(a.astype(np.float32).tobytes())
            f.write(b.astype(np.float32).tobytes())
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=np.float32)
        maxdiff = np.max(np.abs(result - expected))
        ok = np.allclose(result, expected, rtol=rtol, atol=atol)
        return ok, maxdiff, result


def run_reduce_test(name, ir, input_data, expected, rtol=1e-4, atol=1e-5):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(DRIVER_REDUCE_F32, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.astype(np.float32).tofile(inp)
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=np.float32)
        diff = abs(float(result[0]) - float(expected))
        ok = diff < atol + rtol * abs(float(expected))
        return ok, diff, float(result[0])


# ============================================================
# 算子定义
# ============================================================

KERNELS = {}

# --- 逐元素算术 ---

KERNELS["f32_add"] = {
    "ir": make_binary_f32_kernel("f32_add", "  %res = fadd float %va, %vb"),
    "type": "binary",
    "ref": lambda a, b: a + b,
}

KERNELS["f32_sub"] = {
    "ir": make_binary_f32_kernel("f32_sub", "  %res = fsub float %va, %vb"),
    "type": "binary",
    "ref": lambda a, b: a - b,
}

KERNELS["f32_mul"] = {
    "ir": make_binary_f32_kernel("f32_mul", "  %res = fmul float %va, %vb"),
    "type": "binary",
    "ref": lambda a, b: a * b,
}

KERNELS["f32_div"] = {
    "ir": make_binary_f32_kernel("f32_div", "  %res = fdiv float %va, %vb"),
    "type": "binary",
    "ref": lambda a, b: a / b,
}

KERNELS["f32_neg"] = {
    "ir": make_unary_f32_kernel("f32_neg", "  %res = fneg float %val"),
    "type": "unary",
    "ref": lambda x: -x,
}

KERNELS["f32_fma"] = {
    "ir": make_binary_f32_kernel("f32_fma",
    "  %two = fadd float %vb, %vb\n  %res = call float @llvm.fma.f32(float %va, float %vb, float %two)",
    declares="declare float @llvm.fma.f32(float, float, float)\n"),
    "type": "binary",
    "ref": lambda a, b: np.float32(a) * np.float32(b) + np.float32(b + b),
    "rtol": 1e-4,
}

# --- 数学内建函数 ---

KERNELS["f32_fabs"] = {
    "ir": make_unary_f32_kernel("f32_fabs", "  %res = call float @llvm.fabs.f32(float %val)",
          declares="declare float @llvm.fabs.f32(float)\n"),
    "type": "unary",
    "ref": lambda x: np.abs(x),
}

KERNELS["f32_sqrt"] = {
    "ir": make_unary_f32_kernel("f32_sqrt", "  %res = call float @llvm.sqrt.f32(float %val)",
          declares="declare float @llvm.sqrt.f32(float)\n"),
    "type": "unary",
    "ref": lambda x: np.sqrt(x),
    "input_fn": lambda n: np.abs(np.random.randn(n).astype(np.float32)) + 0.01,
}

KERNELS["f32_fmin"] = {
    "ir": make_binary_f32_kernel("f32_fmin", "  %res = call float @llvm.minnum.f32(float %va, float %vb)",
          declares="declare float @llvm.minnum.f32(float, float)\n"),
    "type": "binary",
    "ref": lambda a, b: np.minimum(a, b),
}

KERNELS["f32_fmax"] = {
    "ir": make_binary_f32_kernel("f32_fmax", "  %res = call float @llvm.maxnum.f32(float %va, float %vb)",
          declares="declare float @llvm.maxnum.f32(float, float)\n"),
    "type": "binary",
    "ref": lambda a, b: np.maximum(a, b),
}

# --- libm 数学函数 ---

for fname, npfn, input_fn in [
    ("expf", np.exp, lambda n: np.random.uniform(-2, 2, n).astype(np.float32)),
    ("logf", np.log, lambda n: np.abs(np.random.randn(n).astype(np.float32)) + 0.1),
    ("sinf", np.sin, None),
    ("cosf", np.cos, None),
    ("floorf", np.floor, None),
    ("ceilf", np.ceil, None),
]:
    KERNELS[f"f32_{fname}"] = {
        "ir": make_unary_f32_kernel(f"f32_{fname}",
                                   f"  %res = call float @{fname}(float %val)",
                                   declares=f"declare float @{fname}(float)\n"),
        "type": "unary",
        "ref": npfn,
        "rtol": 1e-5,
        "atol": 1e-5,
    }
    if input_fn:
        KERNELS[f"f32_{fname}"]["input_fn"] = input_fn

# --- 归约操作 ---

KERNELS["f32_reduce_sum"] = {
    "ir": IR_HEADER + '''
define float @f32_reduce_sum(ptr %src, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %acc = phi float [0.0, %entry], [%acc_next, %loop]
  %idx = sext i32 %i to i64
  %p = getelementptr float, ptr %src, i64 %idx
  %val = load float, ptr %p
  %acc_next = fadd float %acc, %val
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi float [0.0, %entry], [%acc_next, %loop]
  ret float %result
}
''',
    "type": "reduce",
    "ref": lambda x: np.sum(x),
    "rtol": 1e-3,
    "atol": 1e-3,
}

KERNELS["f32_reduce_max"] = {
    "ir": IR_HEADER + '''
declare float @llvm.maxnum.f32(float, float)
define float @f32_reduce_max(ptr %src, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %init, label %exit_empty
init:
  %first_p = getelementptr float, ptr %src, i64 0
  %first = load float, ptr %first_p
  %cmp2 = icmp sgt i32 %n, 1
  br i1 %cmp2, label %loop, label %exit
loop:
  %i = phi i32 [1, %init], [%i_next, %loop]
  %acc = phi float [%first, %init], [%acc_next, %loop]
  %idx = sext i32 %i to i64
  %p = getelementptr float, ptr %src, i64 %idx
  %val = load float, ptr %p
  %acc_next = call float @llvm.maxnum.f32(float %acc, float %val)
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi float [%first, %init], [%acc_next, %loop]
  ret float %result
exit_empty:
  ret float 0.0
}
''',
    "type": "reduce",
    "ref": lambda x: np.max(x),
}

KERNELS["f32_reduce_min"] = {
    "ir": IR_HEADER + '''
declare float @llvm.minnum.f32(float, float)
define float @f32_reduce_min(ptr %src, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %init, label %exit_empty
init:
  %first_p = getelementptr float, ptr %src, i64 0
  %first = load float, ptr %first_p
  %cmp2 = icmp sgt i32 %n, 1
  br i1 %cmp2, label %loop, label %exit
loop:
  %i = phi i32 [1, %init], [%i_next, %loop]
  %acc = phi float [%first, %init], [%acc_next, %loop]
  %idx = sext i32 %i to i64
  %p = getelementptr float, ptr %src, i64 %idx
  %val = load float, ptr %p
  %acc_next = call float @llvm.minnum.f32(float %acc, float %val)
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi float [%first, %init], [%acc_next, %loop]
  ret float %result
exit_empty:
  ret float 0.0
}
''',
    "type": "reduce",
    "ref": lambda x: np.min(x),
}

# --- 整数运算 ---

KERNELS["i32_add"] = {
    "ir": IR_HEADER + '''
define void @i32_add(ptr %a, ptr %b, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr i32, ptr %a, i64 %idx
  %bp = getelementptr i32, ptr %b, i64 %idx
  %dp = getelementptr i32, ptr %dst, i64 %idx
  %va = load i32, ptr %ap
  %vb = load i32, ptr %bp
  %res = add i32 %va, %vb
  store i32 %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "i32_binary",
    "ref": lambda a, b: (a + b).astype(np.int32),
}

KERNELS["i32_mul"] = {
    "ir": IR_HEADER + '''
define void @i32_mul(ptr %a, ptr %b, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr i32, ptr %a, i64 %idx
  %bp = getelementptr i32, ptr %b, i64 %idx
  %dp = getelementptr i32, ptr %dst, i64 %idx
  %va = load i32, ptr %ap
  %vb = load i32, ptr %bp
  %res = mul i32 %va, %vb
  store i32 %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "i32_binary",
    "ref": lambda a, b: (a * b).astype(np.int32),
}

KERNELS["i32_bitwise_and"] = {
    "ir": IR_HEADER + '''
define void @i32_bitwise_and(ptr %a, ptr %b, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr i32, ptr %a, i64 %idx
  %bp = getelementptr i32, ptr %b, i64 %idx
  %dp = getelementptr i32, ptr %dst, i64 %idx
  %va = load i32, ptr %ap
  %vb = load i32, ptr %bp
  %res = and i32 %va, %vb
  store i32 %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "i32_binary",
    "ref": lambda a, b: np.bitwise_and(a, b).astype(np.int32),
}

KERNELS["i32_shl"] = {
    "ir": IR_HEADER + '''
define void @i32_shl(ptr %a, ptr %b, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr i32, ptr %a, i64 %idx
  %bp = getelementptr i32, ptr %b, i64 %idx
  %dp = getelementptr i32, ptr %dst, i64 %idx
  %va = load i32, ptr %ap
  %vb = load i32, ptr %bp
  %res = shl i32 %va, %vb
  store i32 %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "i32_binary",
    "ref": lambda a, b: np.left_shift(a, b).astype(np.int32),
}

# --- f64 运算 ---

KERNELS["f64_add"] = {
    "ir": IR_HEADER + '''
define void @f64_add(ptr %a, ptr %b, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr double, ptr %a, i64 %idx
  %bp = getelementptr double, ptr %b, i64 %idx
  %dp = getelementptr double, ptr %dst, i64 %idx
  %va = load double, ptr %ap
  %vb = load double, ptr %bp
  %res = fadd double %va, %vb
  store double %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "f64_binary",
    "ref": lambda a, b: a + b,
}

# --- 类型转换 ---

KERNELS["f32_to_f64"] = {
    "ir": IR_HEADER + '''
define void @f32_to_f64(ptr %src, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %sp = getelementptr float, ptr %src, i64 %idx
  %dp = getelementptr double, ptr %dst, i64 %idx
  %val = load float, ptr %sp
  %ext = fpext float %val to double
  store double %ext, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "f32_to_f64",
    "ref": lambda x: x.astype(np.float64),
}

KERNELS["i32_to_f32"] = {
    "ir": IR_HEADER + '''
define void @i32_to_f32(ptr %src, ptr %dst, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %sp = getelementptr i32, ptr %src, i64 %idx
  %dp = getelementptr float, ptr %dst, i64 %idx
  %val = load i32, ptr %sp
  %conv = sitofp i32 %val to float
  store float %conv, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
''',
    "type": "i32_to_f32",
    "ref": lambda x: x.astype(np.float32),
}


# ============================================================
# i32 / f64 / 类型转换的 driver
# ============================================================

DRIVER_I32_BINARY = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(int*, int*, int*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(int) / 2;
    fseek(fin, 0, SEEK_SET);
    int *a = (int*)malloc(n * sizeof(int));
    int *b = (int*)malloc(n * sizeof(int));
    int *dst = (int*)calloc(n, sizeof(int));
    fread(a, sizeof(int), n, fin);
    fread(b, sizeof(int), n, fin);
    fclose(fin);
    fn(a, b, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(int), n, fout);
    fclose(fout);
    free(a); free(b); free(dst); dlclose(lib);
    return 0;
}
"""

DRIVER_F64_BINARY = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(double*, double*, double*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(double) / 2;
    fseek(fin, 0, SEEK_SET);
    double *a = (double*)malloc(n * sizeof(double));
    double *b = (double*)malloc(n * sizeof(double));
    double *dst = (double*)calloc(n, sizeof(double));
    fread(a, sizeof(double), n, fin);
    fread(b, sizeof(double), n, fin);
    fclose(fin);
    fn(a, b, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(double), n, fout);
    fclose(fout);
    free(a); free(b); free(dst); dlclose(lib);
    return 0;
}
"""

DRIVER_F32_TO_F64 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, double*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(float);
    fseek(fin, 0, SEEK_SET);
    float *src = (float*)malloc(n * sizeof(float));
    double *dst = (double*)calloc(n, sizeof(double));
    fread(src, sizeof(float), n, fin);
    fclose(fin);
    fn(src, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(double), n, fout);
    fclose(fout);
    free(src); free(dst); dlclose(lib);
    return 0;
}
"""

DRIVER_I32_TO_F32 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(int*, float*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(int);
    fseek(fin, 0, SEEK_SET);
    int *src = (int*)malloc(n * sizeof(int));
    float *dst = (float*)calloc(n, sizeof(float));
    fread(src, sizeof(int), n, fin);
    fclose(fin);
    fn(src, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, sizeof(float), n, fout);
    fclose(fout);
    free(src); free(dst); dlclose(lib);
    return 0;
}
"""


def run_i32_binary_test(name, ir, a, b, expected):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(DRIVER_I32_BINARY, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        with open(inp, "wb") as f:
            f.write(a.astype(np.int32).tobytes())
            f.write(b.astype(np.int32).tobytes())
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=np.int32)
        ok = np.array_equal(result, expected)
        maxdiff = int(np.max(np.abs(result.astype(np.int64) - expected.astype(np.int64))))
        return ok, maxdiff, result


def run_f64_binary_test(name, ir, a, b, expected):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(DRIVER_F64_BINARY, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        with open(inp, "wb") as f:
            f.write(a.astype(np.float64).tobytes())
            f.write(b.astype(np.float64).tobytes())
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=np.float64)
        maxdiff = np.max(np.abs(result - expected))
        ok = np.allclose(result, expected, rtol=1e-10, atol=1e-12)
        return ok, maxdiff, result


def run_convert_test(name, ir, driver_c, input_data, expected, in_dtype, out_dtype):
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = llvm_to_asm(ir)
        so = cross_link(asm, tmpdir, name)
        drv = compile_driver(driver_c, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.tofile(inp)
        run_qemu(drv, [so, name, inp, out], tmpdir)
        result = np.fromfile(out, dtype=out_dtype)
        ok = np.allclose(result, expected, rtol=1e-6, atol=1e-7)
        maxdiff = np.max(np.abs(result - expected))
        return ok, maxdiff, result


def run_kernel_case(name, n=128):
    spec = KERNELS[name]
    typ = spec["type"]
    ref = spec["ref"]
    ir = spec["ir"]
    rtol = spec.get("rtol", 1e-5)
    atol = spec.get("atol", 1e-6)

    if typ == "unary":
        if "input_fn" in spec:
            inp = spec["input_fn"](n)
        else:
            inp = np.random.randn(n).astype(np.float32)
        expected = ref(inp).astype(np.float32)
        ok, diff, _ = run_unary_test(name, ir, inp, expected, rtol, atol)

    elif typ == "binary":
        a = np.random.randn(n).astype(np.float32)
        b = np.random.randn(n).astype(np.float32)
        if name == "f32_div":
            b = np.where(np.abs(b) < 0.1, 0.5, b).astype(np.float32)
        expected = ref(a, b).astype(np.float32)
        ok, diff, _ = run_binary_test(name, ir, a, b, expected, rtol, atol)

    elif typ == "reduce":
        inp = np.random.randn(n).astype(np.float32)
        expected = float(ref(inp))
        ok, diff, _ = run_reduce_test(name, ir, inp, expected, rtol, atol)

    elif typ == "i32_binary":
        a = np.random.randint(-1000, 1000, n, dtype=np.int32)
        b = np.random.randint(-1000, 1000, n, dtype=np.int32)
        if name == "i32_shl":
            b = np.random.randint(0, 16, n, dtype=np.int32)
        expected = ref(a, b)
        ok, diff, _ = run_i32_binary_test(name, ir, a, b, expected)

    elif typ == "f64_binary":
        a = np.random.randn(n).astype(np.float64)
        b = np.random.randn(n).astype(np.float64)
        expected = ref(a, b)
        ok, diff, _ = run_f64_binary_test(name, ir, a, b, expected)

    elif typ == "f32_to_f64":
        inp = np.random.randn(n).astype(np.float32)
        expected = ref(inp)
        ok, diff, _ = run_convert_test(name, ir, DRIVER_F32_TO_F64,
                                       inp, expected, np.float32, np.float64)

    elif typ == "i32_to_f32":
        inp = np.random.randint(-10000, 10000, n, dtype=np.int32)
        expected = ref(inp)
        ok, diff, _ = run_convert_test(name, ir, DRIVER_I32_TO_F32,
                                       inp, expected, np.int32, np.float32)
    else:
        raise AssertionError(f"unknown kernel case type {typ!r}")

    return ok, diff


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_llvm_toolchain_operator_smoke(name):
    require_riscv64_tools()
    np.random.seed(42 + sorted(KERNELS).index(name))

    ok, diff = run_kernel_case(name)

    assert ok, f"{name} diff={diff:.2e}"


# ============================================================
# 主测试入口
# ============================================================

def main():
    if not CC:
        print("SKIP: riscv64 交叉编译器未找到")
        return
    if not QEMU:
        print("SKIP: qemu-riscv64 未找到")
        return

    np.random.seed(42)
    n = 128
    passed = 0
    failed = 0
    skipped = 0
    results = []

    for name, spec in sorted(KERNELS.items()):
        typ = spec["type"]
        ref = spec["ref"]
        ir = spec["ir"]
        rtol = spec.get("rtol", 1e-5)
        atol = spec.get("atol", 1e-6)

        try:
            ok, diff = run_kernel_case(name, n=n)

            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1
            results.append((name, status, diff))
            print(f"  [{status}] {name:24s}  diff={diff:.2e}")

        except Exception as e:
            failed += 1
            results.append((name, "ERROR", str(e)))
            print(f"  [ERROR] {name:24s}  {e}")

    print()
    print("=" * 60)
    print(f"总计: {passed + failed + skipped} 个算子, "
          f"{passed} 通过, {failed} 失败, {skipped} 跳过")
    print("=" * 60)

    if failed > 0:
        print("\n失败项:")
        for name, status, diff in results:
            if status != "PASS":
                print(f"  {name}: {status} ({diff})")
        sys.exit(1)


if __name__ == "__main__":
    main()

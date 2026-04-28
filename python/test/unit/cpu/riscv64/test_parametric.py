"""
Parametric RISC-V 64-bit operator test suite.

Generates 1000+ test cases through the cartesian product of:
  - Operators: 50+ (arithmetic, math, bitwise, conversion, reduction)
  - Data types: i8, i16, i32, i64, f32, f64
  - Shapes: 1, 32, 128, 1024, 4096

Each test compiles LLVM IR to riscv64 assembly, cross-links with GCC,
and executes via qemu-riscv64 with numpy reference validation.
"""

import numpy as np
import os
import pytest
import shutil
import struct
import subprocess
import tempfile

TRIPLE = "riscv64-unknown-linux-gnu"
CPU = "generic-rv64"
FEATURES = "+m,+a,+f,+d,+c"
MARCH = "rv64gc"
MABI = "lp64d"
SYSROOT = "/usr/riscv64-linux-gnu"


def _has_toolchain():
    return (shutil.which("riscv64-linux-gnu-gcc") is not None
            and shutil.which("qemu-riscv64") is not None)


def _has_triton_llvm():
    try:
        os.environ["TRITON_BACKENDS_IN_TREE"] = "1"
        from triton._C.libtriton import llvm
        llvm.init_targets()
        return True
    except Exception:
        return False


CC = shutil.which("riscv64-linux-gnu-gcc") or "riscv64-linux-gnu-gcc"
QEMU = shutil.which("qemu-riscv64") or "qemu-riscv64"

pytestmark = [
    pytest.mark.skipif(not _has_toolchain(), reason="riscv64 toolchain not found"),
    pytest.mark.skipif(not _has_triton_llvm(), reason="triton LLVM not available"),
]

IR_HEADER = f'''\
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "{TRIPLE}"
'''

# ============================================================
# Data type descriptors
# ============================================================

DTYPE_INFO = {
    "i8":  {"llvm": "i8",     "c": "int8_t",  "np": np.int8,    "sz": 1, "float": False, "signed": True},
    "i16": {"llvm": "i16",    "c": "int16_t", "np": np.int16,   "sz": 2, "float": False, "signed": True},
    "i32": {"llvm": "i32",    "c": "int32_t", "np": np.int32,   "sz": 4, "float": False, "signed": True},
    "i64": {"llvm": "i64",    "c": "int64_t", "np": np.int64,   "sz": 8, "float": False, "signed": True},
    "u8":  {"llvm": "i8",     "c": "uint8_t", "np": np.uint8,   "sz": 1, "float": False, "signed": False},
    "u16": {"llvm": "i16",    "c": "uint16_t","np": np.uint16,  "sz": 2, "float": False, "signed": False},
    "u32": {"llvm": "i32",    "c": "uint32_t","np": np.uint32,  "sz": 4, "float": False, "signed": False},
    "u64": {"llvm": "i64",    "c": "uint64_t","np": np.uint64,  "sz": 8, "float": False, "signed": False},
    "f16": {"llvm": "half",   "c": "_Float16","np": np.float16, "sz": 2, "float": True,  "signed": True},
    "bf16":{"llvm": "bfloat", "c": "uint16_t","np": np.uint16,  "sz": 2, "float": True,  "signed": True, "is_bf16": True},
    "f32": {"llvm": "float",  "c": "float",   "np": np.float32, "sz": 4, "float": True,  "signed": True},
    "f64": {"llvm": "double", "c": "double",  "np": np.float64, "sz": 8, "float": True,  "signed": True},
}

INT_DTYPES = ["i8", "i16", "i32", "i64"]
UINT_DTYPES = ["u8", "u16", "u32", "u64"]
FLOAT_DTYPES = ["f32", "f64"]
FP16_DTYPES = ["f16"]
BF16_DTYPES = ["bf16"]
ALL_INT = INT_DTYPES + UINT_DTYPES
ALL_DTYPES = INT_DTYPES + UINT_DTYPES + FLOAT_DTYPES

SHAPES = [1, 32, 128, 1024, 4096]
FAST_SHAPES = [1, 32, 128]

# ============================================================
# IR template factories
# ============================================================

def _make_unary_ir(name, dtype, body, declares=""):
    lt = DTYPE_INFO[dtype]["llvm"]
    return IR_HEADER + declares + f'''
define void @{name}(ptr %src, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %sp = getelementptr {lt}, ptr %src, i64 %idx
  %dp = getelementptr {lt}, ptr %dst, i64 %idx
  %val = load {lt}, ptr %sp
{body}
  store {lt} %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
'''


def _make_binary_ir(name, dtype, body, declares=""):
    lt = DTYPE_INFO[dtype]["llvm"]
    return IR_HEADER + declares + f'''
define void @{name}(ptr %a, ptr %b, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %ap = getelementptr {lt}, ptr %a, i64 %idx
  %bp = getelementptr {lt}, ptr %b, i64 %idx
  %dp = getelementptr {lt}, ptr %dst, i64 %idx
  %va = load {lt}, ptr %ap
  %vb = load {lt}, ptr %bp
{body}
  store {lt} %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
'''


def _make_reduce_ir(name, dtype, combine_body, init_body="", declares=""):
    lt = DTYPE_INFO[dtype]["llvm"]
    zero = "0.0" if DTYPE_INFO[dtype]["float"] else "0"
    return IR_HEADER + declares + f'''
define {lt} @{name}(ptr %src, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %acc = phi {lt} [{zero}, %entry], [%acc_next, %loop]
  %idx = sext i32 %i to i64
  %p = getelementptr {lt}, ptr %src, i64 %idx
  %val = load {lt}, ptr %p
{combine_body}
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi {lt} [{zero}, %entry], [%acc_next, %loop]
  ret {lt} %result
}}
'''


def _make_convert_ir(name, src_dtype, dst_dtype, conv_inst):
    slt = DTYPE_INFO[src_dtype]["llvm"]
    dlt = DTYPE_INFO[dst_dtype]["llvm"]
    return IR_HEADER + f'''
define void @{name}(ptr %src, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %i = phi i32 [0, %entry], [%i_next, %loop]
  %idx = sext i32 %i to i64
  %sp = getelementptr {slt}, ptr %src, i64 %idx
  %dp = getelementptr {dlt}, ptr %dst, i64 %idx
  %val = load {slt}, ptr %sp
  %res = {conv_inst} {slt} %val to {dlt}
  store {dlt} %res, ptr %dp
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
'''

# ============================================================
# C driver templates
# ============================================================

def _driver_unary(dtype):
    ct = DTYPE_INFO[dtype]["c"]
    sz = DTYPE_INFO[dtype]["sz"]
    return f'''\
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {{
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {{ fprintf(stderr, "dlopen: %s\\n", dlerror()); return 1; }}
    typedef void (*fn_t)({ct}*, {ct}*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) {{ fprintf(stderr, "dlsym: %s\\n", dlerror()); return 1; }}
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END); int n = ftell(fin) / {sz}; fseek(fin, 0, SEEK_SET);
    {ct} *src = ({ct}*)malloc(n * {sz});
    {ct} *dst = ({ct}*)calloc(n, {sz});
    fread(src, {sz}, n, fin); fclose(fin);
    fn(src, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, {sz}, n, fout); fclose(fout);
    free(src); free(dst); dlclose(lib); return 0;
}}
'''


def _driver_binary(dtype):
    ct = DTYPE_INFO[dtype]["c"]
    sz = DTYPE_INFO[dtype]["sz"]
    return f'''\
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {{
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {{ fprintf(stderr, "dlopen: %s\\n", dlerror()); return 1; }}
    typedef void (*fn_t)({ct}*, {ct}*, {ct}*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) {{ fprintf(stderr, "dlsym: %s\\n", dlerror()); return 1; }}
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END); int n = ftell(fin) / {sz} / 2; fseek(fin, 0, SEEK_SET);
    {ct} *a = ({ct}*)malloc(n * {sz});
    {ct} *b = ({ct}*)malloc(n * {sz});
    {ct} *dst = ({ct}*)calloc(n, {sz});
    fread(a, {sz}, n, fin); fread(b, {sz}, n, fin); fclose(fin);
    fn(a, b, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, {sz}, n, fout); fclose(fout);
    free(a); free(b); free(dst); dlclose(lib); return 0;
}}
'''


def _driver_reduce(dtype):
    ct = DTYPE_INFO[dtype]["c"]
    sz = DTYPE_INFO[dtype]["sz"]
    return f'''\
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {{
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {{ fprintf(stderr, "dlopen: %s\\n", dlerror()); return 1; }}
    typedef {ct} (*fn_t)({ct}*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) {{ fprintf(stderr, "dlsym: %s\\n", dlerror()); return 1; }}
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END); int n = ftell(fin) / {sz}; fseek(fin, 0, SEEK_SET);
    {ct} *src = ({ct}*)malloc(n * {sz});
    fread(src, {sz}, n, fin); fclose(fin);
    {ct} result = fn(src, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(&result, {sz}, 1, fout); fclose(fout);
    free(src); dlclose(lib); return 0;
}}
'''


def _driver_convert(src_dtype, dst_dtype):
    sct = DTYPE_INFO[src_dtype]["c"]
    dct = DTYPE_INFO[dst_dtype]["c"]
    ssz = DTYPE_INFO[src_dtype]["sz"]
    dsz = DTYPE_INFO[dst_dtype]["sz"]
    return f'''\
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {{
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {{ fprintf(stderr, "dlopen: %s\\n", dlerror()); return 1; }}
    typedef void (*fn_t)({sct}*, {dct}*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) {{ fprintf(stderr, "dlsym: %s\\n", dlerror()); return 1; }}
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END); int n = ftell(fin) / {ssz}; fseek(fin, 0, SEEK_SET);
    {sct} *src = ({sct}*)malloc(n * {ssz});
    {dct} *dst = ({dct}*)calloc(n, {dsz});
    fread(src, {ssz}, n, fin); fclose(fin);
    fn(src, dst, n);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(dst, {dsz}, n, fout); fclose(fout);
    free(src); free(dst); dlclose(lib); return 0;
}}
'''

# ============================================================
# LLVM translation & execution
# ============================================================

_llvm_module = None


def _llvm():
    global _llvm_module
    if _llvm_module is None:
        from triton._C.libtriton import llvm
        llvm.init_targets()
        _llvm_module = llvm
    return _llvm_module


def _llvm_to_asm(ir_code):
    return _llvm().translate_to_asm(
        ir_code, TRIPLE, CPU, FEATURES, [], False, False, False
    )


def _cross_link(asm_code, tmpdir, name="kernel"):
    asm_path = os.path.join(tmpdir, f"{name}.s")
    so_path = os.path.join(tmpdir, f"{name}.so")
    with open(asm_path, "w") as f:
        f.write(asm_code)
    cmd = [CC, asm_path, "-shared", "-fPIC", "-o", so_path,
           f"-march={MARCH}", f"-mabi={MABI}", "-lm"]
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0, f"Cross-link failed: {ret.stderr}"
    return so_path


def _compile_driver(c_code, tmpdir, name="driver"):
    src = os.path.join(tmpdir, f"{name}.c")
    out = os.path.join(tmpdir, name)
    with open(src, "w") as f:
        f.write(c_code)
    cmd = [CC, src, "-o", out, f"-march={MARCH}", f"-mabi={MABI}",
           "-ldl", "-lm", "-O2"]
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0, f"Driver compile failed: {ret.stderr}"
    return out


def _run_qemu(binary, args, tmpdir):
    cmd = [QEMU, "-L", SYSROOT,
           "-E", f"LD_LIBRARY_PATH={tmpdir}",
           binary] + args
    ret = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert ret.returncode == 0, (
        f"qemu failed (exit {ret.returncode}):\n"
        f"cmd: {' '.join(cmd)}\nstderr: {ret.stderr}")
    return ret

# ============================================================
# Test execution helpers
# ============================================================

def _run_unary(name, ir, dtype, input_data):
    npt = DTYPE_INFO[dtype]["np"]
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = _llvm_to_asm(ir)
        so = _cross_link(asm, tmpdir, name)
        drv = _compile_driver(_driver_unary(dtype), tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.astype(npt).tofile(inp)
        _run_qemu(drv, [so, name, inp, out], tmpdir)
        return np.fromfile(out, dtype=npt)


def _run_binary(name, ir, dtype, a, b):
    npt = DTYPE_INFO[dtype]["np"]
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = _llvm_to_asm(ir)
        so = _cross_link(asm, tmpdir, name)
        drv = _compile_driver(_driver_binary(dtype), tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        with open(inp, "wb") as f:
            f.write(a.astype(npt).tobytes())
            f.write(b.astype(npt).tobytes())
        _run_qemu(drv, [so, name, inp, out], tmpdir)
        return np.fromfile(out, dtype=npt)


def _run_reduce(name, ir, dtype, input_data):
    npt = DTYPE_INFO[dtype]["np"]
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = _llvm_to_asm(ir)
        so = _cross_link(asm, tmpdir, name)
        drv = _compile_driver(_driver_reduce(dtype), tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.astype(npt).tofile(inp)
        _run_qemu(drv, [so, name, inp, out], tmpdir)
        return np.fromfile(out, dtype=npt)


def _run_convert(name, ir, src_dtype, dst_dtype, input_data):
    snpt = DTYPE_INFO[src_dtype]["np"]
    dnpt = DTYPE_INFO[dst_dtype]["np"]
    with tempfile.TemporaryDirectory() as tmpdir:
        asm = _llvm_to_asm(ir)
        so = _cross_link(asm, tmpdir, name)
        drv = _compile_driver(_driver_convert(src_dtype, dst_dtype), tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        out = os.path.join(tmpdir, "out.bin")
        input_data.astype(snpt).tofile(inp)
        _run_qemu(drv, [so, name, inp, out], tmpdir)
        return np.fromfile(out, dtype=dnpt)

# ============================================================
# Input generators
# ============================================================

def _int_input(dtype, n, lo=-100, hi=100):
    npt = DTYPE_INFO[dtype]["np"]
    info = np.iinfo(npt)
    lo = max(lo, int(info.min))
    hi = min(hi, int(info.max))
    return np.random.randint(lo, hi + 1, n, dtype=npt)


def _float_input(n, dtype="f32"):
    npt = DTYPE_INFO[dtype]["np"]
    return np.random.randn(n).astype(npt)


def _positive_float_input(n, dtype="f32"):
    npt = DTYPE_INFO[dtype]["np"]
    return (np.abs(np.random.randn(n)) + 0.01).astype(npt)


def _bounded_float_input(n, lo=-2.0, hi=2.0, dtype="f32"):
    npt = DTYPE_INFO[dtype]["np"]
    return np.random.uniform(lo, hi, n).astype(npt)


def _shift_input(dtype, n):
    npt = DTYPE_INFO[dtype]["np"]
    bits = DTYPE_INFO[dtype]["sz"] * 8
    return np.random.randint(0, min(bits, 16), n, dtype=npt)


def _nonzero_int_input(dtype, n):
    npt = DTYPE_INFO[dtype]["np"]
    vals = np.random.randint(1, 100, n, dtype=npt)
    return vals


def _nonzero_float_input(n, dtype="f32"):
    npt = DTYPE_INFO[dtype]["np"]
    vals = np.random.randn(n).astype(npt)
    return np.where(np.abs(vals) < 0.1, npt(0.5), vals)

# ============================================================
# BFloat16 pack/unpack helpers
# ============================================================

def _f32_to_bf16_bits(f32_arr):
    f32_arr = np.asarray(f32_arr, dtype=np.float32)
    u32 = f32_arr.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))
    return ((u32 + rounding) >> 16).astype(np.uint16)


def _bf16_bits_to_f32(bf16_arr):
    bf16_arr = np.asarray(bf16_arr, dtype=np.uint16)
    u32 = bf16_arr.astype(np.uint32) << 16
    return u32.view(np.float32)


def _bf16_input(n):
    f32 = np.random.randn(n).astype(np.float32)
    bits = _f32_to_bf16_bits(f32)
    return bits


# ============================================================
# Operation registry
# ============================================================

# Each entry: (name_suffix, arity, valid_dtypes, ir_builder, ref_fn, input_spec, tolerance)
# ir_builder(name, dtype) -> IR string
# ref_fn(a, b=None) -> expected numpy result
# input_spec: dict of overrides for input generation

_OPS = []


def _reg(name, arity, dtypes, ir_builder, ref_fn, input_spec=None, rtol=1e-5, atol=1e-6):
    _OPS.append((name, arity, dtypes, ir_builder, ref_fn, input_spec or {}, rtol, atol))


# --- Float arithmetic ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_add", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = fadd {_lt} %va, %vb"),
         lambda a, b: a + b)
    _reg(f"{dt}_sub", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = fsub {_lt} %va, %vb"),
         lambda a, b: a - b)
    _reg(f"{dt}_mul", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = fmul {_lt} %va, %vb"),
         lambda a, b: a * b)
    _reg(f"{dt}_div", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = fdiv {_lt} %va, %vb"),
         lambda a, b: a / b, input_spec={"b_fn": "nonzero_float"})
    _reg(f"{dt}_neg", 1, [dt], lambda n, d, _lt=lt: _make_unary_ir(n, d, f"  %res = fneg {_lt} %val"),
         lambda x: -x)

# --- Float intrinsics ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_fabs", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d, f"  %res = call {_lt} @llvm.fabs.{_lt}({_lt} %val)",
                                             f"declare {_lt} @llvm.fabs.{_lt}({_lt})\n"),
         lambda x: np.abs(x))
    _reg(f"{dt}_sqrt", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d, f"  %res = call {_lt} @llvm.sqrt.{_lt}({_lt} %val)",
                                             f"declare {_lt} @llvm.sqrt.{_lt}({_lt})\n"),
         lambda x: np.sqrt(x), input_spec={"a_fn": "positive_float"})
    _reg(f"{dt}_fmin", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = call {_lt} @llvm.minnum.{_lt}({_lt} %va, {_lt} %vb)",
                                              f"declare {_lt} @llvm.minnum.{_lt}({_lt}, {_lt})\n"),
         lambda a, b: np.minimum(a, b))
    _reg(f"{dt}_fmax", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = call {_lt} @llvm.maxnum.{_lt}({_lt} %va, {_lt} %vb)",
                                              f"declare {_lt} @llvm.maxnum.{_lt}({_lt}, {_lt})\n"),
         lambda a, b: np.maximum(a, b))
    _reg(f"{dt}_copysign", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = call {_lt} @llvm.copysign.{_lt}({_lt} %va, {_lt} %vb)",
                                              f"declare {_lt} @llvm.copysign.{_lt}({_lt}, {_lt})\n"),
         lambda a, b: np.copysign(a, b))

# --- libm math functions ---
_LIBM_F32 = [
    ("expf",   np.exp,   "bounded_float"),
    ("logf",   np.log,   "positive_float"),
    ("sinf",   np.sin,   None),
    ("cosf",   np.cos,   None),
    ("tanf",   np.tan,   "bounded_float"),
    ("floorf", np.floor, None),
    ("ceilf",  np.ceil,  None),
    ("roundf", np.round, None),
    ("truncf", np.trunc, None),
    ("fabsf",  np.abs,   None),
    ("sqrtf",  np.sqrt,  "positive_float"),
    ("cbrtf",  np.cbrt,  None),
    ("tanhf",  np.tanh,  None),
    ("sinhf",  np.sinh,  "bounded_float"),
    ("coshf",  np.cosh,  "bounded_float"),
    ("atanf",  np.arctan, None),
    ("asinf",  np.arcsin, "bounded_float_unit"),
    ("acosf",  np.arccos, "bounded_float_unit"),
    ("erff",   None,      None),
]
_LIBM_F64 = [
    ("exp",   np.exp,   "bounded_float"),
    ("log",   np.log,   "positive_float"),
    ("sin",   np.sin,   None),
    ("cos",   np.cos,   None),
    ("tan",   np.tan,   "bounded_float"),
    ("floor", np.floor, None),
    ("ceil",  np.ceil,  None),
    ("round", np.round, None),
    ("trunc", np.trunc, None),
    ("fabs",  np.fabs,  None),
    ("sqrt",  np.sqrt,  "positive_float"),
    ("cbrt",  np.cbrt,  None),
    ("tanh",  np.tanh,  None),
    ("sinh",  np.sinh,  "bounded_float"),
    ("cosh",  np.cosh,  "bounded_float"),
    ("atan",  np.arctan, None),
    ("asin",  np.arcsin, "bounded_float_unit"),
    ("acos",  np.arccos, "bounded_float_unit"),
]
_LIBM_F32_BINARY = [
    ("powf",   np.power,    "positive_float", "bounded_float_small"),
    ("fmodf",  np.fmod,     None, "nonzero_float"),
    ("atan2f", np.arctan2,  None, None),
    ("fmaxf",  np.maximum,  None, None),
    ("fminf",  np.minimum,  None, None),
]
_LIBM_F64_BINARY = [
    ("pow",   np.power,    "positive_float", "bounded_float_small"),
    ("fmod",  np.fmod,     None, "nonzero_float"),
    ("atan2", np.arctan2,  None, None),
    ("fmax",  np.maximum,  None, None),
    ("fmin",  np.minimum,  None, None),
]

try:
    from scipy.special import erf as _scipy_erf
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

for fname, npfn, input_spec in _LIBM_F32:
    if fname == "erff" and not _HAS_SCIPY:
        continue
    ref = _scipy_erf if fname == "erff" else npfn
    _reg(f"f32_{fname}", 1, ["f32"],
         lambda n, d, _fn=fname: _make_unary_ir(n, d, f"  %res = call float @{_fn}(float %val)",
                                                 f"declare float @{_fn}(float)\n"),
         ref, input_spec={"a_fn": input_spec} if input_spec else {},
         rtol=1e-5, atol=1e-5)

for fname, npfn, input_spec in _LIBM_F64:
    _reg(f"f64_{fname}", 1, ["f64"],
         lambda n, d, _fn=fname: _make_unary_ir(n, d, f"  %res = call double @{_fn}(double %val)",
                                                 f"declare double @{_fn}(double)\n"),
         npfn, input_spec={"a_fn": input_spec} if input_spec else {},
         rtol=1e-10, atol=1e-12)

for fname, npfn, a_spec, b_spec in _LIBM_F32_BINARY:
    spec = {}
    if a_spec:
        spec["a_fn"] = a_spec
    if b_spec:
        spec["b_fn"] = b_spec
    _reg(f"f32_{fname}", 2, ["f32"],
         lambda n, d, _fn=fname: _make_binary_ir(n, d, f"  %res = call float @{_fn}(float %va, float %vb)",
                                                  f"declare float @{_fn}(float, float)\n"),
         npfn, input_spec=spec, rtol=1e-5, atol=1e-5)

for fname, npfn, a_spec, b_spec in _LIBM_F64_BINARY:
    spec = {}
    if a_spec:
        spec["a_fn"] = a_spec
    if b_spec:
        spec["b_fn"] = b_spec
    _reg(f"f64_{fname}", 2, ["f64"],
         lambda n, d, _fn=fname: _make_binary_ir(n, d, f"  %res = call double @{_fn}(double %va, double %vb)",
                                                  f"declare double @{_fn}(double, double)\n"),
         npfn, input_spec=spec, rtol=1e-10, atol=1e-12)

# --- Integer arithmetic (multi-dtype) ---
for dt in INT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    npt = DTYPE_INFO[dt]["np"]
    _reg(f"{dt}_add", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = add {_lt} %va, %vb"),
         lambda a, b: (a + b))
    _reg(f"{dt}_sub", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = sub {_lt} %va, %vb"),
         lambda a, b: (a - b))
    _reg(f"{dt}_mul", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = mul {_lt} %va, %vb"),
         lambda a, b: (a * b))
    _reg(f"{dt}_and", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = and {_lt} %va, %vb"),
         lambda a, b: np.bitwise_and(a, b))
    _reg(f"{dt}_or", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = or {_lt} %va, %vb"),
         lambda a, b: np.bitwise_or(a, b))
    _reg(f"{dt}_xor", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = xor {_lt} %va, %vb"),
         lambda a, b: np.bitwise_xor(a, b))
    _reg(f"{dt}_shl", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = shl {_lt} %va, %vb"),
         lambda a, b: np.left_shift(a, b), input_spec={"b_fn": "shift"})
    _reg(f"{dt}_ashr", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = ashr {_lt} %va, %vb"),
         lambda a, b: np.right_shift(a, b), input_spec={"b_fn": "shift"})
    _reg(f"{dt}_neg", 1, [dt], lambda n, d, _lt=lt: _make_unary_ir(n, d, f"  %res = sub {_lt} 0, %val"),
         lambda x: -x)

# --- Unsigned integer ops ---
for dt in UINT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_add", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = add {_lt} %va, %vb"),
         lambda a, b: a + b)
    _reg(f"{dt}_sub", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = sub {_lt} %va, %vb"),
         lambda a, b: a - b)
    _reg(f"{dt}_mul", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = mul {_lt} %va, %vb"),
         lambda a, b: a * b)
    _reg(f"{dt}_and", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = and {_lt} %va, %vb"),
         lambda a, b: np.bitwise_and(a, b))
    _reg(f"{dt}_or", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = or {_lt} %va, %vb"),
         lambda a, b: np.bitwise_or(a, b))
    _reg(f"{dt}_xor", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = xor {_lt} %va, %vb"),
         lambda a, b: np.bitwise_xor(a, b))
    _reg(f"{dt}_lshr", 2, [dt], lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = lshr {_lt} %va, %vb"),
         lambda a, b: np.right_shift(a, b), input_spec={"b_fn": "shift"})

# --- Float reductions ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    fadd = "fadd" if dt == "f32" else "fadd"
    _reg(f"{dt}_reduce_sum", "reduce", [dt],
         lambda n, d, _lt=lt: _make_reduce_ir(n, d, f"  %acc_next = fadd {_lt} %acc, %val"),
         lambda x: x.sum(), rtol=1e-3, atol=1e-3)

# --- Integer reductions ---
for dt in INT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_reduce_sum", "reduce", [dt],
         lambda n, d, _lt=lt: _make_reduce_ir(n, d, f"  %acc_next = add {_lt} %acc, %val"),
         lambda x: x.sum())

# --- Type conversions ---
_CONVERSIONS = [
    ("f32", "f64", "fpext"),
    ("f64", "f32", "fptrunc"),
    ("i32", "f32", "sitofp"),
    ("i64", "f64", "sitofp"),
    ("i32", "f64", "sitofp"),
    ("i16", "f32", "sitofp"),
    ("i8",  "f32", "sitofp"),
    ("f32", "i32", "fptosi"),
    ("f64", "i64", "fptosi"),
    ("f64", "i32", "fptosi"),
    ("i8",  "i32", "sext"),
    ("i16", "i32", "sext"),
    ("i32", "i64", "sext"),
    ("i8",  "i16", "sext"),
    ("i32", "i16", "trunc"),
    ("i64", "i32", "trunc"),
    ("i16", "i8",  "trunc"),
]

for src, dst, inst in _CONVERSIONS:
    _reg(f"cvt_{src}_to_{dst}", "convert", [src],
         lambda n, d, _s=src, _d=dst, _i=inst: _make_convert_ir(n, _s, _d, _i),
         lambda x, _d=dst: x.astype(DTYPE_INFO[_d]["np"]),
         input_spec={"src_dtype": src, "dst_dtype": dst})

# --- Unsigned type conversions ---
_UNSIGNED_CONVERSIONS = [
    ("u8",  "i32", "zext"),
    ("u16", "i32", "zext"),
    ("u32", "i64", "zext"),
    ("u8",  "i16", "zext"),
    ("u8",  "f32", "uitofp"),
    ("u16", "f32", "uitofp"),
    ("u32", "f64", "uitofp"),
    ("f32", "u32", "fptoui"),
    ("f64", "u32", "fptoui"),
]

for src, dst, inst in _UNSIGNED_CONVERSIONS:
    sdtype = src if src in DTYPE_INFO else src
    ddtype = dst if dst in DTYPE_INFO else dst
    def _mk_ref(x, _d=dst):
        d_info = DTYPE_INFO[_d]
        return x.astype(d_info["np"])
    spec = {"src_dtype": src, "dst_dtype": dst}
    if DTYPE_INFO.get(src, {}).get("float"):
        spec["a_fn"] = "positive_float"
    _reg(f"cvt_{src}_to_{dst}", "convert", [src],
         lambda n, d, _s=src, _d=dst, _i=inst: _make_convert_ir(n, _s, _d, _i),
         _mk_ref, input_spec=spec)

# --- Float FMA ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_fma", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d,
             f"  %two = fadd {_lt} %vb, %vb\n  %res = call {_lt} @llvm.fma.{_lt}({_lt} %va, {_lt} %vb, {_lt} %two)",
             f"declare {_lt} @llvm.fma.{_lt}({_lt}, {_lt}, {_lt})\n"),
         lambda a, b: a * b + (b + b), rtol=1e-4, atol=1e-4)

# --- Additional libm functions ---
for fn, npfn, ispec in [
    ("log2f",  np.log2,  "positive_float"),
    ("log10f", np.log10, "positive_float"),
    ("exp2f",  np.exp2,  "bounded_float"),
]:
    _reg(f"f32_{fn}", 1, ["f32"],
         lambda n, d, _fn=fn: _make_unary_ir(n, d, f"  %res = call float @{_fn}(float %val)",
                                              f"declare float @{_fn}(float)\n"),
         npfn, input_spec={"a_fn": ispec}, rtol=1e-5, atol=1e-5)

for fn, npfn, ispec in [
    ("log2",  np.log2,  "positive_float"),
    ("log10", np.log10, "positive_float"),
    ("exp2",  np.exp2,  "bounded_float"),
]:
    _reg(f"f64_{fn}", 1, ["f64"],
         lambda n, d, _fn=fn: _make_unary_ir(n, d, f"  %res = call double @{_fn}(double %val)",
                                              f"declare double @{_fn}(double)\n"),
         npfn, input_spec={"a_fn": ispec}, rtol=1e-10, atol=1e-12)

# --- libm binary: hypot ---
_reg("f32_hypotf", 2, ["f32"],
     lambda n, d: _make_binary_ir(n, d, "  %res = call float @hypotf(float %va, float %vb)",
                                  "declare float @hypotf(float, float)\n"),
     lambda a, b: np.hypot(a, b), rtol=1e-5, atol=1e-5)
_reg("f64_hypot", 2, ["f64"],
     lambda n, d: _make_binary_ir(n, d, "  %res = call double @hypot(double %va, double %vb)",
                                  "declare double @hypot(double, double)\n"),
     lambda a, b: np.hypot(a, b), rtol=1e-10, atol=1e-12)

# --- Integer sdiv / srem (LLVM truncation-toward-zero semantics) ---
def _trunc_div(a, b):
    return np.trunc(a.astype(np.float64) / b.astype(np.float64)).astype(a.dtype)

def _trunc_rem(a, b):
    q = _trunc_div(a, b)
    return (a - q * b).astype(a.dtype)

for dt in ["i32", "i64"]:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_sdiv", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = sdiv {_lt} %va, %vb"),
         _trunc_div,
         input_spec={"b_fn": "nonzero_int"})
    _reg(f"{dt}_srem", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = srem {_lt} %va, %vb"),
         _trunc_rem,
         input_spec={"b_fn": "nonzero_int"})

# --- Integer lshr (logical shift right for signed types) ---
for dt in INT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_lshr", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d, f"  %res = lshr {_lt} %va, %vb"),
         lambda a, b: (a.view(f"u{a.dtype.itemsize}") >> b.view(f"u{b.dtype.itemsize}")).view(a.dtype),
         input_spec={"a_fn": "default", "b_fn": "shift"})

# --- LLVM integer intrinsics: ctpop, ctlz, cttz ---
def _popcount_ref(x):
    return np.array([bin(int(v) & ((1 << (x.dtype.itemsize * 8)) - 1)).count('1') for v in x], dtype=x.dtype)

def _ctlz_ref(x):
    bits = x.dtype.itemsize * 8
    mask = (1 << bits) - 1
    def clz(v):
        v = int(v) & mask
        if v == 0:
            return bits
        c = 0
        while not (v & (1 << (bits - 1 - c))):
            c += 1
        return c
    return np.array([clz(v) for v in x], dtype=x.dtype)

def _cttz_ref(x):
    bits = x.dtype.itemsize * 8
    mask = (1 << bits) - 1
    def ctz(v):
        v = int(v) & mask
        if v == 0:
            return bits
        c = 0
        while not (v & (1 << c)):
            c += 1
        return c
    return np.array([ctz(v) for v in x], dtype=x.dtype)

for dt in INT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_ctpop", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d,
             f"  %res = call {_lt} @llvm.ctpop.{_lt}({_lt} %val)",
             f"declare {_lt} @llvm.ctpop.{_lt}({_lt})\n"),
         _popcount_ref)
    _reg(f"{dt}_ctlz", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d,
             f"  %res = call {_lt} @llvm.ctlz.{_lt}({_lt} %val, i1 false)",
             f"declare {_lt} @llvm.ctlz.{_lt}({_lt}, i1)\n"),
         _ctlz_ref)
    _reg(f"{dt}_cttz", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d,
             f"  %res = call {_lt} @llvm.cttz.{_lt}({_lt} %val, i1 false)",
             f"declare {_lt} @llvm.cttz.{_lt}({_lt}, i1)\n"),
         _cttz_ref)

# --- LLVM integer intrinsics: smin, smax, umin, umax ---
for dt in INT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_smin", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d,
             f"  %res = call {_lt} @llvm.smin.{_lt}({_lt} %va, {_lt} %vb)",
             f"declare {_lt} @llvm.smin.{_lt}({_lt}, {_lt})\n"),
         lambda a, b: np.minimum(a, b))
    _reg(f"{dt}_smax", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d,
             f"  %res = call {_lt} @llvm.smax.{_lt}({_lt} %va, {_lt} %vb)",
             f"declare {_lt} @llvm.smax.{_lt}({_lt}, {_lt})\n"),
         lambda a, b: np.maximum(a, b))

# --- LLVM bswap ---
def _bswap_ref(x):
    bs = x.dtype.itemsize
    return np.array([int.from_bytes(int(v).to_bytes(bs, 'little', signed=(v < 0)),
                                    'big', signed=(v < 0)) for v in x], dtype=x.dtype)

for dt in ["i16", "i32", "i64"]:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_bswap", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d,
             f"  %res = call {_lt} @llvm.bswap.{_lt}({_lt} %val)",
             f"declare {_lt} @llvm.bswap.{_lt}({_lt})\n"),
         _bswap_ref)

# --- Unsigned div/rem ---
_reg("u32_udiv", 2, ["u32"],
     lambda n, d: _make_binary_ir(n, d, "  %res = udiv i32 %va, %vb"),
     lambda a, b: a // b, input_spec={"b_fn": "nonzero_int"})
_reg("u32_urem", 2, ["u32"],
     lambda n, d: _make_binary_ir(n, d, "  %res = urem i32 %va, %vb"),
     lambda a, b: a % b, input_spec={"b_fn": "nonzero_int"})

# --- Float nearbyint (LLVM intrinsic) ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_nearbyint", 1, [dt],
         lambda n, d, _lt=lt: _make_unary_ir(n, d,
             f"  %res = call {_lt} @llvm.nearbyint.{_lt}({_lt} %val)",
             f"declare {_lt} @llvm.nearbyint.{_lt}({_lt})\n"),
         lambda x: np.rint(x))

# --- Float absolute difference ---
for dt in FLOAT_DTYPES:
    lt = DTYPE_INFO[dt]["llvm"]
    _reg(f"{dt}_absdiff", 2, [dt],
         lambda n, d, _lt=lt: _make_binary_ir(n, d,
             f"  %diff = fsub {_lt} %va, %vb\n  %res = call {_lt} @llvm.fabs.{_lt}({_lt} %diff)",
             f"declare {_lt} @llvm.fabs.{_lt}({_lt})\n"),
         lambda a, b: np.abs(a - b))


# --- u64 operations ---
_reg("u64_add", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = add i64 %va, %vb"),
     lambda a, b: a + b)
_reg("u64_sub", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = sub i64 %va, %vb"),
     lambda a, b: a - b)
_reg("u64_mul", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = mul i64 %va, %vb"),
     lambda a, b: a * b)
_reg("u64_and", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = and i64 %va, %vb"),
     lambda a, b: np.bitwise_and(a, b))
_reg("u64_or", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = or i64 %va, %vb"),
     lambda a, b: np.bitwise_or(a, b))
_reg("u64_xor", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = xor i64 %va, %vb"),
     lambda a, b: np.bitwise_xor(a, b))
_reg("u64_lshr", 2, ["u64"], lambda n, d: _make_binary_ir(n, d, "  %res = lshr i64 %va, %vb"),
     lambda a, b: np.right_shift(a, b), input_spec={"b_fn": "shift"})

# --- FP16 basic ops (require Zfh extension, skip if unsupported) ---
_reg("f16_add", 2, ["f16"], lambda n, d: _make_binary_ir(n, d, "  %res = fadd half %va, %vb"),
     lambda a, b: a + b, rtol=1e-2, atol=1e-2)
_reg("f16_sub", 2, ["f16"], lambda n, d: _make_binary_ir(n, d, "  %res = fsub half %va, %vb"),
     lambda a, b: a - b, rtol=1e-2, atol=1e-2)
_reg("f16_mul", 2, ["f16"], lambda n, d: _make_binary_ir(n, d, "  %res = fmul half %va, %vb"),
     lambda a, b: a * b, rtol=1e-2, atol=1e-2)
_reg("f16_neg", 1, ["f16"], lambda n, d: _make_unary_ir(n, d, "  %res = fneg half %val"),
     lambda x: -x, rtol=1e-2, atol=1e-2)
_reg("f16_fabs", 1, ["f16"],
     lambda n, d: _make_unary_ir(n, d, "  %res = call half @llvm.fabs.f16(half %val)",
                                 "declare half @llvm.fabs.f16(half)\n"),
     lambda x: np.abs(x), rtol=1e-2, atol=1e-2)

# --- BF16 basic ops (baseline promotes to FP32; Zfbfmin uses hardware) ---
# BF16 ops work with uint16 storage (bfloat bits). Reference functions
# unpack to float32, compute, then repack to bfloat bits.
def _bf16_binary_ref(op):
    def ref(a, b):
        fa = _bf16_bits_to_f32(a)
        fb = _bf16_bits_to_f32(b)
        return _f32_to_bf16_bits(op(fa, fb))
    return ref

def _bf16_unary_ref(op):
    def ref(a):
        fa = _bf16_bits_to_f32(a)
        return _f32_to_bf16_bits(op(fa))
    return ref

_reg("bf16_add", 2, ["bf16"], lambda n, d: _make_binary_ir(n, d, "  %res = fadd bfloat %va, %vb"),
     _bf16_binary_ref(lambda a, b: a + b), input_spec={"a_fn": "bf16", "b_fn": "bf16"})
_reg("bf16_sub", 2, ["bf16"], lambda n, d: _make_binary_ir(n, d, "  %res = fsub bfloat %va, %vb"),
     _bf16_binary_ref(lambda a, b: a - b), input_spec={"a_fn": "bf16", "b_fn": "bf16"})
_reg("bf16_mul", 2, ["bf16"], lambda n, d: _make_binary_ir(n, d, "  %res = fmul bfloat %va, %vb"),
     _bf16_binary_ref(lambda a, b: a * b), input_spec={"a_fn": "bf16", "b_fn": "bf16"})
_reg("bf16_neg", 1, ["bf16"], lambda n, d: _make_unary_ir(n, d, "  %res = fneg bfloat %val"),
     _bf16_unary_ref(lambda a: -a), input_spec={"a_fn": "bf16"})
_reg("cvt_bf16_to_f32", "convert", ["bf16"],
     lambda n, d: _make_convert_ir(n, "bf16", "f32", "fpext"),
     lambda x: _bf16_bits_to_f32(x),
     input_spec={"src_dtype": "bf16", "dst_dtype": "f32", "a_fn": "bf16"})
_reg("cvt_f32_to_bf16", "convert", ["f32"],
     lambda n, d: _make_convert_ir(n, "f32", "bf16", "fptrunc"),
     lambda x: _f32_to_bf16_bits(x),
     input_spec={"src_dtype": "f32", "dst_dtype": "bf16"})

# --- RVV-specific tests using VP intrinsics (marked for selective running) ---
_RVV_OPS = []

def _reg_rvv(name, arity, dtypes, ir_builder, ref_fn, input_spec=None, rtol=1e-5, atol=1e-6):
    _RVV_OPS.append((name, arity, dtypes, ir_builder, ref_fn, input_spec or {}, rtol, atol))

RVV_FEATURES = "+m,+a,+f,+d,+c,+v"
RVV_MARCH = "rv64gcv"

_RVV_PATTERN = None
def _rvv_instruction_pattern():
    import re
    global _RVV_PATTERN
    if _RVV_PATTERN is None:
        _RVV_PATTERN = re.compile(
            r'\b(vsetvli|vsetivli|vle\d+|vse\d+|vfadd|vfsub|vfmul|vfmacc|'
            r'vadd\.v|vsub\.v|vmul\.v|vfm)', re.M)
    return _RVV_PATTERN

def _llvm_to_asm_rvv(ir_code):
    return _llvm().translate_to_asm(
        ir_code, TRIPLE, CPU, RVV_FEATURES, [], False, False, False
    )

def _assert_rvv_instructions(asm, name):
    pat = _rvv_instruction_pattern()
    matches = pat.findall(asm)
    assert len(matches) > 0, (
        f"{name}: generated assembly contains no RVV instructions. "
        f"RVV tests require vsetvli/vle/vse/vfadd or equivalent.")

def _cross_link_rvv(asm_code, tmpdir, name="kernel"):
    asm_path = os.path.join(tmpdir, f"{name}.s")
    so_path = os.path.join(tmpdir, f"{name}.so")
    with open(asm_path, "w") as f:
        f.write(asm_code)
    cmd = [CC, asm_path, "-shared", "-fPIC", "-o", so_path,
           f"-march={RVV_MARCH}", f"-mabi={MABI}", "-lm"]
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0, f"Cross-link failed: {ret.stderr}"
    return so_path

def _run_qemu_rvv(binary, args, tmpdir):
    cmd = [QEMU, "-cpu", "max", "-L", SYSROOT,
           "-E", f"LD_LIBRARY_PATH={tmpdir}",
           binary] + args
    ret = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert ret.returncode == 0, (
        f"qemu -cpu max failed (exit {ret.returncode}):\n"
        f"cmd: {' '.join(cmd)}\nstderr: {ret.stderr}")
    return ret


def _make_rvv_binary_ir(name, vp_op, extra_declares=""):
    return IR_HEADER + f'''
define void @{name}(ptr %a, ptr %b, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %rem = phi i32 [%n, %entry], [%rem_next, %loop]
  %pa = phi ptr [%a, %entry], [%pa_next, %loop]
  %pb = phi ptr [%b, %entry], [%pb_next, %loop]
  %pd = phi ptr [%dst, %entry], [%pd_next, %loop]
  %va = call <vscale x 2 x float> @llvm.vp.load.nxv2f32.p0(ptr %pa, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %vb = call <vscale x 2 x float> @llvm.vp.load.nxv2f32.p0(ptr %pb, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %res = {vp_op}
  call void @llvm.vp.store.nxv2f32.p0(<vscale x 2 x float> %res, ptr %pd, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %vl = call i32 @llvm.experimental.get.vector.length.i32(i32 %rem, i32 2, i1 true)
  %vl64 = sext i32 %vl to i64
  %pa_next = getelementptr float, ptr %pa, i64 %vl64
  %pb_next = getelementptr float, ptr %pb, i64 %vl64
  %pd_next = getelementptr float, ptr %pd, i64 %vl64
  %rem_next = sub i32 %rem, %vl
  %done = icmp sle i32 %rem_next, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}

declare <vscale x 2 x float> @llvm.vp.load.nxv2f32.p0(ptr, <vscale x 2 x i1>, i32)
declare void @llvm.vp.store.nxv2f32.p0(<vscale x 2 x float>, ptr, <vscale x 2 x i1>, i32)
declare i32 @llvm.experimental.get.vector.length.i32(i32, i32, i1)
{extra_declares}
'''


def _make_rvv_binary_f64_ir(name, vp_op, extra_declares=""):
    return IR_HEADER + f'''
define void @{name}(ptr %a, ptr %b, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %rem = phi i32 [%n, %entry], [%rem_next, %loop]
  %pa = phi ptr [%a, %entry], [%pa_next, %loop]
  %pb = phi ptr [%b, %entry], [%pb_next, %loop]
  %pd = phi ptr [%dst, %entry], [%pd_next, %loop]
  %va = call <vscale x 1 x double> @llvm.vp.load.nxv1f64.p0(ptr %pa, <vscale x 1 x i1> splat (i1 true), i32 %rem)
  %vb = call <vscale x 1 x double> @llvm.vp.load.nxv1f64.p0(ptr %pb, <vscale x 1 x i1> splat (i1 true), i32 %rem)
  %res = {vp_op}
  call void @llvm.vp.store.nxv1f64.p0(<vscale x 1 x double> %res, ptr %pd, <vscale x 1 x i1> splat (i1 true), i32 %rem)
  %vl = call i32 @llvm.experimental.get.vector.length.i32(i32 %rem, i32 1, i1 true)
  %vl64 = sext i32 %vl to i64
  %pa_next = getelementptr double, ptr %pa, i64 %vl64
  %pb_next = getelementptr double, ptr %pb, i64 %vl64
  %pd_next = getelementptr double, ptr %pd, i64 %vl64
  %rem_next = sub i32 %rem, %vl
  %done = icmp sle i32 %rem_next, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}

declare <vscale x 1 x double> @llvm.vp.load.nxv1f64.p0(ptr, <vscale x 1 x i1>, i32)
declare void @llvm.vp.store.nxv1f64.p0(<vscale x 1 x double>, ptr, <vscale x 1 x i1>, i32)
declare i32 @llvm.experimental.get.vector.length.i32(i32, i32, i1)
{extra_declares}
'''


def _make_rvv_binary_i32_ir(name, vp_op, extra_declares=""):
    return IR_HEADER + f'''
define void @{name}(ptr %a, ptr %b, ptr %dst, i32 %n) {{
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit
loop:
  %rem = phi i32 [%n, %entry], [%rem_next, %loop]
  %pa = phi ptr [%a, %entry], [%pa_next, %loop]
  %pb = phi ptr [%b, %entry], [%pb_next, %loop]
  %pd = phi ptr [%dst, %entry], [%pd_next, %loop]
  %va = call <vscale x 2 x i32> @llvm.vp.load.nxv2i32.p0(ptr %pa, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %vb = call <vscale x 2 x i32> @llvm.vp.load.nxv2i32.p0(ptr %pb, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %res = {vp_op}
  call void @llvm.vp.store.nxv2i32.p0(<vscale x 2 x i32> %res, ptr %pd, <vscale x 2 x i1> splat (i1 true), i32 %rem)
  %vl = call i32 @llvm.experimental.get.vector.length.i32(i32 %rem, i32 2, i1 true)
  %vl64 = sext i32 %vl to i64
  %pa_next = getelementptr i32, ptr %pa, i64 %vl64
  %pb_next = getelementptr i32, ptr %pb, i64 %vl64
  %pd_next = getelementptr i32, ptr %pd, i64 %vl64
  %rem_next = sub i32 %rem, %vl
  %done = icmp sle i32 %rem_next, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}

declare <vscale x 2 x i32> @llvm.vp.load.nxv2i32.p0(ptr, <vscale x 2 x i1>, i32)
declare void @llvm.vp.store.nxv2i32.p0(<vscale x 2 x i32>, ptr, <vscale x 2 x i1>, i32)
declare i32 @llvm.experimental.get.vector.length.i32(i32, i32, i1)
{extra_declares}
'''


_reg_rvv("rvv_f32_add", 2, ["f32"],
     lambda n, d: _make_rvv_binary_ir(n,
         "call <vscale x 2 x float> @llvm.vp.fadd.nxv2f32(<vscale x 2 x float> %va, <vscale x 2 x float> %vb, <vscale x 2 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 2 x float> @llvm.vp.fadd.nxv2f32(<vscale x 2 x float>, <vscale x 2 x float>, <vscale x 2 x i1>, i32)\n"),
     lambda a, b: a + b)
_reg_rvv("rvv_f32_sub", 2, ["f32"],
     lambda n, d: _make_rvv_binary_ir(n,
         "call <vscale x 2 x float> @llvm.vp.fsub.nxv2f32(<vscale x 2 x float> %va, <vscale x 2 x float> %vb, <vscale x 2 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 2 x float> @llvm.vp.fsub.nxv2f32(<vscale x 2 x float>, <vscale x 2 x float>, <vscale x 2 x i1>, i32)\n"),
     lambda a, b: a - b)
_reg_rvv("rvv_f32_mul", 2, ["f32"],
     lambda n, d: _make_rvv_binary_ir(n,
         "call <vscale x 2 x float> @llvm.vp.fmul.nxv2f32(<vscale x 2 x float> %va, <vscale x 2 x float> %vb, <vscale x 2 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 2 x float> @llvm.vp.fmul.nxv2f32(<vscale x 2 x float>, <vscale x 2 x float>, <vscale x 2 x i1>, i32)\n"),
     lambda a, b: a * b)
_reg_rvv("rvv_f64_add", 2, ["f64"],
     lambda n, d: _make_rvv_binary_f64_ir(n,
         "call <vscale x 1 x double> @llvm.vp.fadd.nxv1f64(<vscale x 1 x double> %va, <vscale x 1 x double> %vb, <vscale x 1 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 1 x double> @llvm.vp.fadd.nxv1f64(<vscale x 1 x double>, <vscale x 1 x double>, <vscale x 1 x i1>, i32)\n"),
     lambda a, b: a + b)
_reg_rvv("rvv_i32_add", 2, ["i32"],
     lambda n, d: _make_rvv_binary_i32_ir(n,
         "call <vscale x 2 x i32> @llvm.vp.add.nxv2i32(<vscale x 2 x i32> %va, <vscale x 2 x i32> %vb, <vscale x 2 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 2 x i32> @llvm.vp.add.nxv2i32(<vscale x 2 x i32>, <vscale x 2 x i32>, <vscale x 2 x i1>, i32)\n"),
     lambda a, b: a + b)
_reg_rvv("rvv_f32_fma", 2, ["f32"],
     lambda n, d: _make_rvv_binary_ir(n,
         "call <vscale x 2 x float> @llvm.vp.fma.nxv2f32(<vscale x 2 x float> %va, <vscale x 2 x float> %vb, <vscale x 2 x float> %vb, <vscale x 2 x i1> splat (i1 true), i32 %n)",
         "declare <vscale x 2 x float> @llvm.vp.fma.nxv2f32(<vscale x 2 x float>, <vscale x 2 x float>, <vscale x 2 x float>, <vscale x 2 x i1>, i32)\n"),
     lambda a, b: a * b + b, rtol=1e-4, atol=1e-4)


# ============================================================
# Build test case list
# ============================================================

def _build_test_cases():
    cases = []
    for (name, arity, dtypes, ir_builder, ref_fn, input_spec, rtol, atol) in _OPS:
        for dt in dtypes:
            for shape in SHAPES:
                case_id = f"{name}-n{shape}"
                marks = []
                if shape >= 4096:
                    marks.append(pytest.mark.slow)
                cases.append(pytest.param(
                    name, dt, arity, shape, ir_builder, ref_fn, input_spec, rtol, atol,
                    id=case_id, marks=marks,
                ))
    for (name, arity, dtypes, ir_builder, ref_fn, input_spec, rtol, atol) in _RVV_OPS:
        for dt in dtypes:
            for shape in SHAPES:
                case_id = f"{name}-n{shape}"
                marks = [pytest.mark.rvv]
                if shape >= 4096:
                    marks.append(pytest.mark.slow)
                cases.append(pytest.param(
                    name, dt, arity, shape, ir_builder, ref_fn, input_spec, rtol, atol,
                    id=case_id, marks=marks,
                ))
    return cases


TEST_CASES = _build_test_cases()


def _gen_input(spec_key, dtype, n):
    if spec_key == "bf16":
        return _bf16_input(n)
    if spec_key is None or spec_key == "default":
        if DTYPE_INFO[dtype].get("is_bf16"):
            return _bf16_input(n)
        if DTYPE_INFO[dtype]["float"]:
            return _float_input(n, dtype)
        return _int_input(dtype, n)
    if spec_key == "positive_float":
        return _positive_float_input(n, dtype)
    if spec_key == "bounded_float":
        return _bounded_float_input(n, dtype=dtype)
    if spec_key == "bounded_float_unit":
        return _bounded_float_input(n, lo=-0.99, hi=0.99, dtype=dtype)
    if spec_key == "bounded_float_small":
        return _bounded_float_input(n, lo=0.1, hi=3.0, dtype=dtype)
    if spec_key == "nonzero_float":
        return _nonzero_float_input(n, dtype)
    if spec_key == "shift":
        return _shift_input(dtype, n)
    if spec_key == "nonzero_int":
        return _nonzero_int_input(dtype, n)
    return _float_input(n, dtype) if DTYPE_INFO[dtype]["float"] else _int_input(dtype, n)


# ============================================================
# Main parametric test
# ============================================================

@pytest.mark.parametrize("name,dtype,arity,shape,ir_builder,ref_fn,input_spec,rtol,atol",
                         TEST_CASES)
def test_parametric_op(name, dtype, arity, shape, ir_builder, ref_fn, input_spec, rtol, atol):
    np.random.seed(42 + abs(hash(name)) % 10000)
    is_rvv = name.startswith("rvv_")

    def _translate(ir):
        asm = _llvm_to_asm_rvv(ir) if is_rvv else _llvm_to_asm(ir)
        if is_rvv:
            _assert_rvv_instructions(asm, name)
        return asm

    def _link(asm, tmpdir, fn_name):
        return _cross_link_rvv(asm, tmpdir, fn_name) if is_rvv else _cross_link(asm, tmpdir, fn_name)

    def _qemu(binary, args, tmpdir):
        return _run_qemu_rvv(binary, args, tmpdir) if is_rvv else _run_qemu(binary, args, tmpdir)

    def _exec_unary(fn_name, ir, dt, inp):
        npt = DTYPE_INFO[dt]["np"]
        with tempfile.TemporaryDirectory() as tmpdir:
            asm = _translate(ir)
            so = _link(asm, tmpdir, fn_name)
            drv = _compile_driver(_driver_unary(dt), tmpdir)
            inp_f = os.path.join(tmpdir, "in.bin")
            out_f = os.path.join(tmpdir, "out.bin")
            inp.astype(npt).tofile(inp_f)
            _qemu(drv, [so, fn_name, inp_f, out_f], tmpdir)
            return np.fromfile(out_f, dtype=npt)

    def _exec_binary(fn_name, ir, dt, a, b):
        npt = DTYPE_INFO[dt]["np"]
        with tempfile.TemporaryDirectory() as tmpdir:
            asm = _translate(ir)
            so = _link(asm, tmpdir, fn_name)
            drv = _compile_driver(_driver_binary(dt), tmpdir)
            inp_f = os.path.join(tmpdir, "in.bin")
            out_f = os.path.join(tmpdir, "out.bin")
            with open(inp_f, "wb") as f:
                f.write(a.astype(npt).tobytes())
                f.write(b.astype(npt).tobytes())
            _qemu(drv, [so, fn_name, inp_f, out_f], tmpdir)
            return np.fromfile(out_f, dtype=npt)

    def _exec_reduce(fn_name, ir, dt, inp):
        npt = DTYPE_INFO[dt]["np"]
        with tempfile.TemporaryDirectory() as tmpdir:
            asm = _translate(ir)
            so = _link(asm, tmpdir, fn_name)
            drv = _compile_driver(_driver_reduce(dt), tmpdir)
            inp_f = os.path.join(tmpdir, "in.bin")
            out_f = os.path.join(tmpdir, "out.bin")
            inp.astype(npt).tofile(inp_f)
            _qemu(drv, [so, fn_name, inp_f, out_f], tmpdir)
            return np.fromfile(out_f, dtype=npt)

    if arity == 1:
        a = _gen_input(input_spec.get("a_fn"), dtype, shape)
        ir = ir_builder(name, dtype)
        result = _exec_unary(name, ir, dtype, a) if is_rvv else _run_unary(name, ir, dtype, a)
        expected = ref_fn(a).astype(DTYPE_INFO[dtype]["np"])

    elif arity == 2:
        a = _gen_input(input_spec.get("a_fn"), dtype, shape)
        b = _gen_input(input_spec.get("b_fn"), dtype, shape)
        ir = ir_builder(name, dtype)
        result = _exec_binary(name, ir, dtype, a, b) if is_rvv else _run_binary(name, ir, dtype, a, b)
        expected = ref_fn(a, b).astype(DTYPE_INFO[dtype]["np"])

    elif arity == "reduce":
        a = _gen_input(input_spec.get("a_fn"), dtype, shape)
        ir = ir_builder(name, dtype)
        result = _exec_reduce(name, ir, dtype, a) if is_rvv else _run_reduce(name, ir, dtype, a)
        expected_val = ref_fn(a)
        npt = DTYPE_INFO[dtype]["np"]
        if DTYPE_INFO[dtype]["float"]:
            assert abs(float(result[0]) - float(expected_val)) < atol + rtol * abs(float(expected_val)), \
                f"{name} reduce diff too large"
        else:
            assert result[0] == npt(expected_val), f"{name} reduce mismatch"
        return

    elif arity == "convert":
        src_dt = input_spec.get("src_dtype", dtype)
        dst_dt = input_spec["dst_dtype"]
        if DTYPE_INFO[src_dt]["float"]:
            a = _gen_input(input_spec.get("a_fn"), src_dt, shape)
            if "tosi" in name:
                a = np.clip(a, -1e6, 1e6).astype(DTYPE_INFO[src_dt]["np"])
        else:
            a = _int_input(src_dt, shape)
        ir = ir_builder(name, dtype)
        result = _run_convert(name, ir, src_dt, dst_dt, a)
        expected = ref_fn(a)
        if DTYPE_INFO[dst_dt].get("is_bf16"):
            r_f32 = _bf16_bits_to_f32(result)
            e_f32 = _bf16_bits_to_f32(expected)
            assert np.allclose(r_f32, e_f32, rtol=5e-2, atol=5e-2), \
                f"{name} bf16 convert max_diff={np.max(np.abs(r_f32 - e_f32)):.2e}"
        elif DTYPE_INFO[dst_dt]["float"]:
            assert np.allclose(result, expected, rtol=1e-6, atol=1e-7), \
                f"{name} convert max_diff={np.max(np.abs(result - expected)):.2e}"
        else:
            assert np.array_equal(result, expected), f"{name} convert mismatch"
        return

    else:
        pytest.fail(f"Unknown arity: {arity}")

    if DTYPE_INFO[dtype].get("is_bf16"):
        r_f32 = _bf16_bits_to_f32(result)
        e_f32 = _bf16_bits_to_f32(expected)
        assert np.allclose(r_f32, e_f32, rtol=5e-2, atol=5e-2), \
            f"{name} bf16 max_diff={np.max(np.abs(r_f32 - e_f32)):.2e}"
    elif DTYPE_INFO[dtype]["float"]:
        assert np.allclose(result, expected, rtol=rtol, atol=atol), \
            f"{name} max_diff={np.max(np.abs(result - expected)):.2e}"
    else:
        assert np.array_equal(result, expected), f"{name} mismatch"

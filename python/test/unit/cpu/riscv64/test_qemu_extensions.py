"""
qemu-riscv64 extension verification tests.

Compiles and executes micro-programs under qemu-riscv64 to verify
support for RISC-V extensions: V (RVV), Zfh (FP16), Zfbfmin (BF16).
Also verifies disabled extensions trigger SIGILL.
"""

import os
import pytest
import shutil
import signal
import subprocess
import tempfile

CC = shutil.which("riscv64-linux-gnu-gcc")
QEMU = shutil.which("qemu-riscv64")
SYSROOT = "/usr/riscv64-linux-gnu"

pytestmark = [
    pytest.mark.skipif(CC is None, reason="riscv64-linux-gnu-gcc not found"),
    pytest.mark.skipif(QEMU is None, reason="qemu-riscv64 not found"),
]

EXTENSION_MATRIX = {
    "max":       {"v": True,  "zfh": True,  "zfbfmin": True,  "zvfh": True},
    "rv64":      {"v": False, "zfh": True,  "zfbfmin": True,  "zvfh": False},
    "rva23u64":  {"v": True,  "zfh": True,  "zfbfmin": True,  "zvfh": False},
}

RVV_MICRO = r"""
#include <stdio.h>
#include <riscv_vector.h>
int main() {
    float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[] = {5.0f, 6.0f, 7.0f, 8.0f};
    float c[4] = {0};
    size_t vl = __riscv_vsetvl_e32m1(4);
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);
    vfloat32m1_t vb = __riscv_vle32_v_f32m1(b, vl);
    vfloat32m1_t vc = __riscv_vfadd_vv_f32m1(va, vb, vl);
    __riscv_vse32_v_f32m1(c, vc, vl);
    int ok = (c[0] == 6.0f && c[1] == 8.0f && c[2] == 10.0f && c[3] == 12.0f);
    printf("RVV: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
"""

ZFH_MICRO = r"""
#include <stdio.h>
int main() {
    _Float16 a = 1.5f16;
    _Float16 b = 2.5f16;
    _Float16 c = a + b;
    int ok = (c == 4.0f16);
    printf("Zfh: %s (%.1f)\n", ok ? "PASS" : "FAIL", (double)c);
    return ok ? 0 : 1;
}
"""

ZFBFMIN_MICRO = r"""
#include <stdio.h>
typedef __bf16 bf16_t;
int main() {
    float f = 3.14f;
    bf16_t b = (bf16_t)f;
    float back = (float)b;
    float diff = back - f;
    if (diff < 0) diff = -diff;
    int ok = (diff < 0.05f);
    printf("Zfbfmin: %s (%.4f -> %.4f)\n", ok ? "PASS" : "FAIL", f, back);
    return ok ? 0 : 1;
}
"""

ZVFH_MICRO = r"""
#include <stdio.h>
#include <riscv_vector.h>
int main() {
    _Float16 a[] = {1.0f16, 2.0f16, 3.0f16, 4.0f16};
    _Float16 b[] = {0.5f16, 1.5f16, 2.5f16, 3.5f16};
    _Float16 c[4] = {0};
    size_t vl = __riscv_vsetvl_e16m1(4);
    vfloat16m1_t va = __riscv_vle16_v_f16m1(a, vl);
    vfloat16m1_t vb = __riscv_vle16_v_f16m1(b, vl);
    vfloat16m1_t vc = __riscv_vfadd_vv_f16m1(va, vb, vl);
    __riscv_vse16_v_f16m1(c, vc, vl);
    int ok = (c[0] == 1.5f16 && c[1] == 3.5f16);
    printf("Zvfh: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
"""

MICRO_PROGRAMS = {
    "rvv":     {"src": RVV_MICRO,     "march": "rv64gcv",      "ext": "v"},
    "zfh":     {"src": ZFH_MICRO,     "march": "rv64gc_zfh",   "ext": "zfh"},
    "zfbfmin": {"src": ZFBFMIN_MICRO, "march": "rv64gc_zfbfmin","ext": "zfbfmin"},
    "zvfh":    {"src": ZVFH_MICRO,    "march": "rv64gcv_zvfh", "ext": "zvfh"},
}


def _compile_static(src, march, tmpdir, name="micro"):
    src_path = os.path.join(tmpdir, f"{name}.c")
    out_path = os.path.join(tmpdir, name)
    with open(src_path, "w") as f:
        f.write(src)
    ret = subprocess.run(
        [CC, src_path, "-o", out_path, f"-march={march}",
         "-mabi=lp64d", "-O2", "-static"],
        capture_output=True, text=True)
    assert ret.returncode == 0, f"Compile failed ({march}): {ret.stderr}"
    return out_path


def _run_qemu(binary, cpu="max"):
    cmd = [QEMU, "-cpu", cpu, binary]
    ret = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return ret


class TestQemuExtensionMatrix:
    """Verify qemu-riscv64 extension support matrix."""

    @pytest.mark.parametrize("ext_name", sorted(MICRO_PROGRAMS))
    def test_extension_passes_on_cpu_max(self, ext_name):
        prog = MICRO_PROGRAMS[ext_name]
        with tempfile.TemporaryDirectory() as tmpdir:
            binary = _compile_static(prog["src"], prog["march"], tmpdir, ext_name)
            ret = _run_qemu(binary, cpu="max")
            assert ret.returncode == 0, (
                f"{ext_name} failed on -cpu max: {ret.stderr}\n{ret.stdout}")

    def test_rvv_sigill_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            binary = _compile_static(RVV_MICRO, "rv64gcv", tmpdir, "rvv_sigill")
            ret = _run_qemu(binary, cpu="rv64,v=false")
            assert ret.returncode != 0, "RVV should fail with v=false"
            is_sigill = (ret.returncode == -signal.SIGILL
                         or ret.returncode == 128 + signal.SIGILL
                         or ret.returncode == 132)
            assert is_sigill, f"Expected SIGILL, got exit code {ret.returncode}"

    @pytest.mark.parametrize("cpu_model,ext,expected_pass", [
        ("max", "rvv", True),
        ("max", "zfh", True),
        ("max", "zfbfmin", True),
        ("max", "zvfh", True),
        ("rv64", "zfh", True),
        ("rv64", "zfbfmin", True),
        ("rv64", "rvv", False),
        ("rva23u64", "rvv", True),
        ("rva23u64", "zfh", True),
        ("rva23u64", "zfbfmin", True),
        ("rva23u64", "zvfh", False),
        ("rv64,v=true,zfh=true", "rvv", True),
        ("rv64,v=true,zfh=true", "zfh", True),
        ("rv64,v=true,zfh=true", "zvfh", False),
        ("rv64,v=true,zfh=true,zvfh=true", "zvfh", True),
    ])
    def test_extension_matrix(self, cpu_model, ext, expected_pass):
        prog = MICRO_PROGRAMS[ext]
        with tempfile.TemporaryDirectory() as tmpdir:
            binary = _compile_static(prog["src"], prog["march"], tmpdir, f"{ext}_{cpu_model}")
            ret = _run_qemu(binary, cpu=cpu_model)
            if expected_pass:
                assert ret.returncode == 0, (
                    f"{ext} should pass on -cpu {cpu_model}: {ret.stderr}")
            else:
                assert ret.returncode != 0, (
                    f"{ext} should fail on -cpu {cpu_model}")


class TestGccMarchValidation:
    """Verify GCC accepts all supported -march strings."""

    @pytest.mark.parametrize("march", [
        "rv64gc",
        "rv64gcv",
        "rv64gc_zfh",
        "rv64gc_zfbfmin",
        "rv64gcv_zfh_zfbfmin",
        "rv64gcv_zvfh",
        "rv64gcv_zvfhmin",
    ])
    def test_gcc_accepts_march(self, march):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "empty.c")
            out = os.path.join(tmpdir, "empty.o")
            with open(src, "w") as f:
                f.write("int main(){return 0;}\n")
            ret = subprocess.run(
                [CC, src, "-o", out, f"-march={march}", "-mabi=lp64d", "-static"],
                capture_output=True, text=True)
            assert ret.returncode == 0, f"GCC rejected -march={march}: {ret.stderr}"

"""
TritonCPU RISC-V 64 后端单元测试

使用 unittest 框架测试 riscv64 后端的各项功能：
- 目标解析与选项填充
- 交叉编译管线（LLVM IR → 汇编 → ELF）
- 数据类型回退逻辑
- 外来 ELF 检测
- qemu 端到端执行
"""

import os
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np


def _has_triton():
    try:
        os.environ["TRITON_BACKENDS_IN_TREE"] = "1"
        from triton._C.libtriton import llvm
        llvm.init_targets()
        return True
    except Exception:
        return False


def _has_cross_tools():
    return shutil.which("riscv64-linux-gnu-gcc") is not None


def _has_qemu():
    return shutil.which("qemu-riscv64") is not None


TRIPLE = "riscv64-unknown-linux-gnu"
CPU = "generic-rv64"
FEATURES = "+m,+a,+f,+d,+c"
ABI = "lp64d"
SYSROOT = "/usr/riscv64-linux-gnu"
IR_HEADER = (
    f'target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"\n'
    f'target triple = "{TRIPLE}"\n\n'
)


# ============================================================
# 目标选项测试
# ============================================================

@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestTargetOptions(unittest.TestCase):
    """测试 CPUOptions 目标字段填充和校验逻辑"""

    def _make_backend(self, arch):
        from triton.backends.compiler import GPUTarget
        from triton.backends.cpu.compiler import CPUBackend
        target = GPUTarget("cpu", arch, 0)
        return CPUBackend(target)

    def test_host_target_uses_host_arch(self):
        backend = self._make_backend(platform.machine())
        self.assertEqual(backend.cpu_arch, platform.machine())
        self.assertEqual(backend._target_defaults, {})

    def test_riscv64_target_fills_defaults(self):
        backend = self._make_backend("riscv64")
        self.assertEqual(backend.cpu_arch, "riscv64")
        self.assertEqual(backend.cpu_name, "generic-rv64")
        self.assertIn("target_triple", backend._target_defaults)
        self.assertEqual(backend._target_defaults["target_triple"], TRIPLE)

    def test_unsupported_arch_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._make_backend("mips64")
        self.assertIn("Unsupported", str(ctx.exception))

    def test_parse_options_fills_target_fields(self):
        backend = self._make_backend("riscv64")
        opts = backend.parse_options({})
        self.assertEqual(opts.target_arch, "riscv64")
        self.assertEqual(opts.target_triple, TRIPLE)
        self.assertEqual(opts.target_cpu, CPU)
        self.assertEqual(opts.target_features, FEATURES)
        self.assertEqual(opts.target_abi, ABI)

    def test_parse_options_incomplete_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaises(ValueError) as ctx:
            backend.parse_options({"target_arch": "riscv64"})
        self.assertIn("Incomplete", str(ctx.exception))

    def test_parse_options_mismatch_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaises(ValueError):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": "x86_64-linux-gnu",
                "target_cpu": CPU,
                "target_features": FEATURES,
                "target_abi": ABI,
            })

    def test_parse_options_invalid_riscv64_triple_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "target_triple"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": "riscv64-bad-linux-gnu",
                "target_cpu": CPU,
                "target_features": FEATURES,
                "target_abi": ABI,
            })

    def test_parse_options_invalid_riscv64_cpu_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "target_cpu"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": "skylake",
                "target_features": FEATURES,
                "target_abi": ABI,
            })

    def test_parse_options_invalid_riscv64_features_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "target_features"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": CPU,
                "target_features": "+avx512f",
                "target_abi": ABI,
            })

    def test_parse_options_accepts_supported_riscv64_extension_supersets(self):
        backend = self._make_backend(platform.machine())
        for features in (
            "+m,+a,+f,+d,+c,+zfbfmin",
            "+m,+a,+f,+d,+c,+zfh",
            "+m,+a,+f,+d,+c,+v",
            "+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin",
        ):
            with self.subTest(features=features):
                opts = backend.parse_options({
                    "target_arch": "riscv64",
                    "target_triple": TRIPLE,
                    "target_cpu": CPU,
                    "target_features": features,
                    "target_abi": ABI,
                })
                self.assertEqual(opts.target_features, features)

    def test_parse_options_warns_for_unknown_riscv64_features(self):
        backend = self._make_backend(platform.machine())
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            opts = backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": CPU,
                "target_features": "+m,+a,+f,+d,+c,+zzzz",
                "target_abi": ABI,
            })
            self.assertTrue(any("Unknown" in str(warning.message) for warning in w))
            self.assertEqual(opts.target_features, "+m,+a,+f,+d,+c,+zzzz")

    def test_parse_options_rejects_incomplete_riscv64_features(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "missing baseline"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": CPU,
                "target_features": "+m,+a,+f,+d",
                "target_abi": ABI,
            })

    def test_parse_options_rejects_missing_extension_deps(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "requires"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": CPU,
                "target_features": "+m,+a,+f,+d,+c,+zvfh",
                "target_abi": ABI,
            })

    def test_parse_options_invalid_riscv64_abi_raises(self):
        backend = self._make_backend(platform.machine())
        with self.assertRaisesRegex(ValueError, "target_abi"):
            backend.parse_options({
                "target_arch": "riscv64",
                "target_triple": TRIPLE,
                "target_cpu": CPU,
                "target_features": FEATURES,
                "target_abi": "lp64",
            })

    def test_hash_includes_target(self):
        backend = self._make_backend("riscv64")
        h = backend.hash()
        self.assertIn(TRIPLE, h)
        self.assertIn(CPU, h)

    def test_options_hash_differs_by_target(self):
        backend = self._make_backend("riscv64")
        opts_rv = backend.parse_options({})
        backend_host = self._make_backend(platform.machine())
        opts_host = backend_host.parse_options({})
        self.assertNotEqual(opts_rv.hash(), opts_host.hash())

    def test_options_hash_changes_for_cross_toolchain_env(self):
        backend = self._make_backend("riscv64")
        opts = backend.parse_options({})
        for env_name in (
            "TRITON_CPU_RISCV64_CC",
            "TRITON_CPU_RISCV64_SYSROOT",
            "TRITON_CPU_RISCV64_RUNTIME_DIR",
            "TRITON_CPU_RISCV64_QEMU",
            "TRITON_DISABLE_OPENMP",
        ):
            with self.subTest(env_name=env_name):
                with mock.patch.dict(os.environ, {env_name: "value-a"}):
                    hash_a = opts.hash()
                with mock.patch.dict(os.environ, {env_name: "value-b"}):
                    hash_b = opts.hash()
                self.assertNotEqual(hash_a, hash_b)


@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestCacheInvalidatingEnvironment(unittest.TestCase):
    """测试交叉工具链环境变量参与 artifact cache key"""

    def test_cross_toolchain_env_vars_are_cache_invalidating(self):
        from triton._C.libtriton import get_cache_invalidating_env_vars
        env_values = {
            "TRITON_CPU_RISCV64_CC": "/opt/riscv/bin/riscv64-linux-gnu-gcc",
            "TRITON_CPU_RISCV64_SYSROOT": "/opt/riscv/sysroot",
            "TRITON_CPU_RISCV64_RUNTIME_DIR": "/opt/riscv/runtime",
            "TRITON_CPU_RISCV64_QEMU": "/opt/riscv/bin/qemu-riscv64",
            "TRITON_DISABLE_OPENMP": "1",
        }
        with mock.patch.dict(os.environ, env_values):
            cache_env = get_cache_invalidating_env_vars()
        for env_name, env_value in env_values.items():
            expected = "true" if env_value == "1" else env_value
            with self.subTest(env_name=env_name):
                self.assertEqual(cache_env.get(env_name), expected)


@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestRiscvDtypePolicy(unittest.TestCase):
    """测试 riscv64 dtype fallback policy"""

    def test_riscv64_bf16_baseline_uses_fp32_fallback(self):
        from triton.backends.cpu import compiler as cpu_compiler
        promote, decompose = cpu_compiler._bf16_conversion_policy(
            "riscv64", {"m", "a", "f", "d", "c"})
        self.assertTrue(promote)
        self.assertTrue(decompose)

    def test_riscv64_bf16_extension_does_not_force_fallback(self):
        from triton.backends.cpu import compiler as cpu_compiler
        promote, decompose = cpu_compiler._bf16_conversion_policy(
            "riscv64", {"m", "a", "f", "d", "c", "zfbfmin"})
        self.assertFalse(promote)
        self.assertFalse(decompose)

    def test_existing_arch_bf16_policies_are_preserved(self):
        from triton.backends.cpu import compiler as cpu_compiler
        self.assertEqual(
            (True, True),
            cpu_compiler._bf16_conversion_policy("x86_64", {"avx512f"}))
        self.assertEqual(
            (False, False),
            cpu_compiler._bf16_conversion_policy("x86_64", {"avx512bf16"}))
        self.assertEqual(
            (False, False),
            cpu_compiler._bf16_conversion_policy("aarch64", {"neon"}))
        self.assertEqual(
            (True, True),
            cpu_compiler._bf16_conversion_policy("unknown", set()))

    def test_riscv64_fp16_baseline_promotes_math_to_fp32(self):
        from triton.backends.cpu import compiler as cpu_compiler
        self.assertTrue(cpu_compiler._fp16_math_promotion_policy(
            "riscv64", {"m", "a", "f", "d", "c"}))

    def test_riscv64_fp16_zfh_skips_math_promotion(self):
        from triton.backends.cpu import compiler as cpu_compiler
        self.assertFalse(cpu_compiler._fp16_math_promotion_policy(
            "riscv64", {"m", "a", "f", "d", "c", "zfh"}))

    def test_fp16_math_promotion_defaults_to_true(self):
        from triton.backends.cpu import compiler as cpu_compiler
        self.assertTrue(cpu_compiler._fp16_math_promotion_policy(
            "x86_64", {"avx512f"}))
        self.assertTrue(cpu_compiler._fp16_math_promotion_policy(
            "unknown", set()))

    def test_sanitized_features_strips_unknown(self):
        from triton.backends.cpu import compiler as cpu_compiler
        sanitized = cpu_compiler._sanitized_riscv_features("+m,+a,+f,+d,+c,+v,+zzzz")
        self.assertNotIn("v", sanitized)
        self.assertNotIn("zzzz", sanitized)
        self.assertIn("m", sanitized)

    def test_sanitized_features_preserves_known(self):
        from triton.backends.cpu import compiler as cpu_compiler
        sanitized = cpu_compiler._sanitized_riscv_features("+m,+a,+f,+d,+c,+v,+zfh")
        self.assertIn("v", sanitized)
        self.assertIn("zfh", sanitized)

    def test_march_fallback_with_unknown_returns_rv64gc(self):
        from triton.backends.cpu import compiler as cpu_compiler
        import warnings
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            march = cpu_compiler._riscv_features_to_march("+m,+a,+f,+d,+c,+v,+zzzz")
        self.assertEqual(march, "rv64gc")


# ============================================================
# 交叉编译测试
# ============================================================

@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestCrossCompilation(unittest.TestCase):
    """测试 LLVM IR 到 riscv64 汇编的编译流程"""

    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import llvm
        llvm.init_targets()
        cls.llvm = llvm

    def test_translate_to_riscv64_asm(self):
        ir = IR_HEADER + 'define void @nop() { ret void }\n'
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn(".attribute", asm)
        self.assertGreater(len(asm), 0)

    def test_set_target_riscv64(self):
        ir = IR_HEADER + 'define void @nop() { ret void }\n'
        ctx = self.llvm.context()
        # translate_to_asm exercises the full target lookup path
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn("rv64", asm)

    def test_arithmetic_codegen(self):
        ir = IR_HEADER + '''
define float @fadd(float %a, float %b) {
  %r = fadd float %a, %b
  ret float %r
}
'''
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn("fadd", asm.lower())

    def test_math_intrinsic_codegen(self):
        ir = IR_HEADER + '''
declare float @llvm.sqrt.f32(float)
define float @do_sqrt(float %x) {
  %r = call float @llvm.sqrt.f32(float %x)
  ret float %r
}
'''
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn("sqrt", asm.lower())

    def test_f64_codegen(self):
        ir = IR_HEADER + '''
define double @dadd(double %a, double %b) {
  %r = fadd double %a, %b
  ret double %r
}
'''
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn("fadd", asm.lower())

    def test_integer_codegen(self):
        ir = IR_HEADER + '''
define i32 @imul(i32 %a, i32 %b) {
  %r = mul i32 %a, %b
  ret i32 %r
}
'''
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        self.assertIn("mul", asm.lower())


# ============================================================
# 交叉链接与 ELF 验证
# ============================================================

@unittest.skipUnless(_has_triton(), "triton 未安装")
@unittest.skipUnless(_has_cross_tools(), "riscv64 交叉编译器未安装")
class TestCrossLink(unittest.TestCase):
    """测试交叉链接生成有效的 RISC-V ELF"""

    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import llvm
        llvm.init_targets()
        cls.llvm = llvm

    def _link_kernel(self, ir, name="kernel"):
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        tmpdir = tempfile.mkdtemp()
        asm_path = os.path.join(tmpdir, f"{name}.s")
        so_path = os.path.join(tmpdir, f"{name}.so")
        with open(asm_path, "w") as f:
            f.write(asm)
        cc = shutil.which("riscv64-linux-gnu-gcc")
        ret = subprocess.run(
            [cc, asm_path, "-shared", "-fPIC", "-o", so_path,
             "-march=rv64gc", "-mabi=lp64d", "-lm"],
            capture_output=True, text=True
        )
        self.assertEqual(ret.returncode, 0, f"链接失败: {ret.stderr}")
        return so_path, tmpdir

    def test_elf_machine_is_riscv(self):
        ir = IR_HEADER + 'define void @nop() { ret void }\n'
        so_path, tmpdir = self._link_kernel(ir)
        with open(so_path, "rb") as f:
            hdr = f.read(20)
        machine = struct.unpack_from('<H', hdr, 18)[0]
        self.assertEqual(machine, 243, "ELF machine 应为 243 (RISC-V)")
        shutil.rmtree(tmpdir)

    def test_readelf_shows_riscv(self):
        ir = IR_HEADER + 'define void @nop() { ret void }\n'
        so_path, tmpdir = self._link_kernel(ir)
        readelf = shutil.which("readelf")
        if readelf:
            ret = subprocess.run(
                [readelf, "-h", so_path], capture_output=True, text=True
            )
            self.assertIn("RISC-V", ret.stdout)
        shutil.rmtree(tmpdir)

    def test_multiple_functions_link(self):
        ir = IR_HEADER + '''
define void @kernel_a(ptr %p) { ret void }
define void @kernel_b(ptr %p, ptr %q) { ret void }
'''
        so_path, tmpdir = self._link_kernel(ir, "multi")
        self.assertTrue(os.path.exists(so_path))
        shutil.rmtree(tmpdir)


@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestCrossElfValidation(unittest.TestCase):
    """测试交叉构建 ELF 验证的内部 fallback 路径"""

    def _write_tmp(self, data):
        f = tempfile.NamedTemporaryFile(delete=False)
        self.addCleanup(lambda: os.path.exists(f.name) and os.unlink(f.name))
        with f:
            f.write(data)
        return f.name

    def _elf_header(self, machine, ei_data=1):
        hdr = b'\x7fELF' + bytes([2, ei_data, 1]) + b'\x00' * 9
        endian = '>' if ei_data == 2 else '<'
        hdr += struct.pack(f'{endian}H', 3)
        hdr += struct.pack(f'{endian}H', machine)
        return hdr + b'\x00' * 44

    def _assert_invalid_fallback_elf(self, data, pattern):
        from triton.backends.cpu import compiler as cpu_compiler
        path = self._write_tmp(data)
        with mock.patch.object(cpu_compiler.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, pattern):
                cpu_compiler._validate_elf_machine(path, "riscv64")

    def test_fallback_rejects_non_elf(self):
        self._assert_invalid_fallback_elf(b"not an elf" + b'\x00' * 32, "not an ELF")

    def test_fallback_rejects_short_elf(self):
        self._assert_invalid_fallback_elf(b'\x7fELF', "too small")

    def test_fallback_rejects_wrong_endian(self):
        self._assert_invalid_fallback_elf(
            self._elf_header(243, ei_data=2), "endianness")

    def test_rejects_wrong_endian_even_when_readelf_is_available(self):
        from triton.backends.cpu import compiler as cpu_compiler
        path = self._write_tmp(self._elf_header(243, ei_data=2))
        with self.assertRaisesRegex(RuntimeError, "endianness"):
            cpu_compiler._validate_elf_machine(path, "riscv64")

    def test_fallback_rejects_wrong_machine(self):
        self._assert_invalid_fallback_elf(
            self._elf_header(62), "ELF machine")

    def test_fallback_accepts_riscv_elf(self):
        from triton.backends.cpu import compiler as cpu_compiler
        path = self._write_tmp(self._elf_header(243))
        with mock.patch.object(cpu_compiler.shutil, "which", return_value=None):
            cpu_compiler._validate_elf_machine(path, "riscv64")

    def test_cross_build_validates_runtime_library_before_link(self):
        from triton.backends.cpu import compiler as cpu_compiler
        opts = cpu_compiler.CPUOptions(
            target_arch="riscv64",
            target_triple=TRIPLE,
            target_cpu=CPU,
            target_features=FEATURES,
            target_abi=ABI,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "kernel.c")
            with open(src, "w") as f:
                f.write("void kernel(void) {}\n")
            runtime_dir = os.path.join(tmpdir, "runtime")
            os.mkdir(runtime_dir)
            with mock.patch.dict(os.environ, {"TRITON_CPU_RISCV64_RUNTIME_DIR": runtime_dir}):
                with mock.patch.object(cpu_compiler, "_find_cross_compiler", return_value="/bin/false"):
                    with self.assertRaisesRegex(RuntimeError, "libTritonCPURuntime"):
                        cpu_compiler._cross_build("kernel", src, tmpdir, opts)

    def test_cross_build_validates_runtime_library_machine_before_link(self):
        from triton.backends.cpu import compiler as cpu_compiler
        opts = cpu_compiler.CPUOptions(
            target_arch="riscv64",
            target_triple=TRIPLE,
            target_cpu=CPU,
            target_features=FEATURES,
            target_abi=ABI,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "kernel.c")
            with open(src, "w") as f:
                f.write("void kernel(void) {}\n")
            runtime_dir = os.path.join(tmpdir, "runtime")
            os.mkdir(runtime_dir)
            with open(os.path.join(runtime_dir, "libTritonCPURuntime.so"), "wb") as f:
                f.write(self._elf_header(62))
            with mock.patch.dict(os.environ, {"TRITON_CPU_RISCV64_RUNTIME_DIR": runtime_dir}):
                with mock.patch.object(cpu_compiler, "_find_cross_compiler", return_value="/bin/false"):
                    with mock.patch.object(cpu_compiler.shutil, "which", return_value=None):
                        with self.assertRaisesRegex(RuntimeError, "ELF machine"):
                            cpu_compiler._cross_build("kernel", src, tmpdir, opts)

    def test_cross_build_uses_march_derived_from_target_features(self):
        from triton.backends.cpu import compiler as cpu_compiler
        opts = cpu_compiler.CPUOptions(
            target_arch="riscv64",
            target_triple=TRIPLE,
            target_cpu=CPU,
            target_features="+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin",
            target_abi=ABI,
        )
        completed = subprocess.CompletedProcess(args=[], returncode=0,
                                                stdout="", stderr="")
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "kernel.s")
            with open(src, "w") as f:
                f.write("")
            with mock.patch.object(cpu_compiler, "_find_cross_compiler",
                                   return_value="riscv64-linux-gnu-gcc"):
                with mock.patch.object(cpu_compiler, "_validate_elf_machine"):
                    with mock.patch.object(cpu_compiler.subprocess, "run",
                                           return_value=completed) as run:
                        cpu_compiler._cross_build("kernel", src, tmpdir, opts)
        cmd = run.call_args.args[0]
        self.assertIn("-march=rv64gcv_zfh_zfbfmin", cmd)


# ============================================================
# 汇编扩展标记验证
# ============================================================

def _has_riscv_gcc():
    return shutil.which("riscv64-linux-gnu-gcc") is not None


@unittest.skipUnless(_has_riscv_gcc(), "riscv64-linux-gnu-gcc not found")
class TestAssemblyExtensionMarkers(unittest.TestCase):
    """Verify GCC assembly output contains expected extension markers"""

    def _gcc_asm(self, c_code, march):
        with tempfile.NamedTemporaryFile(suffix=".c", mode="w", delete=False) as f:
            f.write(c_code)
            f.flush()
            ret = subprocess.run(
                ["riscv64-linux-gnu-gcc", "-S", "-o", "-",
                 f"-march={march}", "-mabi=lp64d", "-O2", f.name],
                capture_output=True, text=True)
            os.unlink(f.name)
        self.assertEqual(ret.returncode, 0, f"GCC failed: {ret.stderr}")
        return ret.stdout

    def test_zfbfmin_attribute_present(self):
        code = 'typedef __bf16 b; b cvt(float f) { return (b)f; }\n'
        asm = self._gcc_asm(code, "rv64gc_zfbfmin")
        self.assertIn("zfbfmin", asm)

    def test_zfbfmin_attribute_absent_in_baseline(self):
        code = 'float add(float a, float b) { return a + b; }\n'
        asm = self._gcc_asm(code, "rv64gc")
        self.assertNotIn("zfbfmin", asm)

    def test_zfh_produces_fp16_instructions(self):
        code = '_Float16 add(_Float16 a, _Float16 b) { return a + b; }\n'
        asm = self._gcc_asm(code, "rv64gc_zfh")
        self.assertTrue(
            "fadd.h" in asm or "zfh" in asm,
            f"Expected fadd.h or zfh attribute in assembly:\n{asm[:500]}")

    def test_baseline_no_fp16_hw_instructions(self):
        code = 'float add(float a, float b) { return a + b; }\n'
        asm = self._gcc_asm(code, "rv64gc")
        self.assertNotIn("fadd.h", asm)

    def test_combined_extensions_all_present(self):
        code = 'int dummy(void) { return 0; }\n'
        asm = self._gcc_asm(code, "rv64gcv_zfh_zfbfmin")
        for ext in ("zfh", "zfbfmin"):
            self.assertIn(ext, asm, f"Missing {ext} in assembly")


# ============================================================
# 外来 ELF 检测
# ============================================================

@unittest.skipUnless(_has_triton(), "triton 未安装")
class TestForeignElfDetection(unittest.TestCase):
    """测试 driver.py 的外来 ELF 架构检测"""

    def test_host_elf_accepted(self):
        from triton.backends.cpu.driver import _elf_machine, _host_elf_machine
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            # 写入一个假的宿主 ELF 头
            host_machine = _host_elf_machine()
            hdr = b'\x7fELF' + b'\x02\x01\x01' + b'\x00' * 9
            hdr += struct.pack('<H', 2)  # ET_EXEC
            hdr += struct.pack('<H', host_machine)
            f.write(hdr + b'\x00' * 44)
            f.flush()
            with open(f.name, "rb") as rf:
                data = rf.read()
            machine = _elf_machine(data)
            self.assertEqual(machine, host_machine)

    def test_riscv_elf_detected(self):
        from triton.backends.cpu.driver import _elf_machine
        hdr = b'\x7fELF' + b'\x02\x01\x01' + b'\x00' * 9
        hdr += struct.pack('<H', 2)
        hdr += struct.pack('<H', 243)  # RISC-V
        data = hdr + b'\x00' * 44
        self.assertEqual(_elf_machine(data), 243)

    def test_non_elf_returns_none(self):
        from triton.backends.cpu.driver import _elf_machine
        self.assertIsNone(_elf_machine(b"not an elf"))
        self.assertIsNone(_elf_machine(b""))


# ============================================================
# qemu 端到端执行测试
# ============================================================

@unittest.skipUnless(_has_triton(), "triton 未安装")
@unittest.skipUnless(_has_cross_tools(), "riscv64 交叉编译器未安装")
@unittest.skipUnless(_has_qemu(), "qemu-riscv64 未安装")
class TestQemuExecution(unittest.TestCase):
    """通过 qemu-riscv64 端到端验证各类算子"""

    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import llvm
        llvm.init_targets()
        cls.llvm = llvm
        cls.cc = shutil.which("riscv64-linux-gnu-gcc")
        cls.qemu = shutil.which("qemu-riscv64")

    def _run_f32_unary(self, name, ir, input_data):
        asm = self.llvm.translate_to_asm(
            ir, TRIPLE, CPU, FEATURES, [], False, False, False
        )
        with tempfile.TemporaryDirectory() as d:
            asm_f = os.path.join(d, "k.s")
            so_f = os.path.join(d, "k.so")
            drv_c = os.path.join(d, "d.c")
            drv_f = os.path.join(d, "d")
            inp_f = os.path.join(d, "in.bin")
            out_f = os.path.join(d, "out.bin")

            with open(asm_f, "w") as f:
                f.write(asm)
            subprocess.check_call(
                [self.cc, asm_f, "-shared", "-fPIC", "-o", so_f,
                 "-march=rv64gc", "-mabi=lp64d", "-lm"])

            driver_code = """
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    void *lib = dlopen(argv[1], RTLD_NOW);
    typedef void (*fn_t)(float*, float*, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    FILE *fin = fopen(argv[3], "rb");
    fseek(fin, 0, SEEK_END);
    int n = ftell(fin) / sizeof(float);
    fseek(fin, 0, SEEK_SET);
    float *src = malloc(n * sizeof(float));
    float *dst = calloc(n, sizeof(float));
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
            with open(drv_c, "w") as f:
                f.write(driver_code)
            subprocess.check_call(
                [self.cc, drv_c, "-o", drv_f, "-march=rv64gc",
                 "-mabi=lp64d", "-ldl", "-lm", "-O2"])

            input_data.astype(np.float32).tofile(inp_f)
            subprocess.check_call(
                [self.qemu, "-L", SYSROOT,
                 "-E", f"LD_LIBRARY_PATH={d}",
                 drv_f, so_f, name, inp_f, out_f],
                timeout=30)
            return np.fromfile(out_f, dtype=np.float32)

    def _make_unary_ir(self, name, body, declares=""):
        return (IR_HEADER + declares +
                f'define void @{name}(ptr %src, ptr %dst, i32 %n) {{\n'
                'entry:\n'
                '  %cmp = icmp sgt i32 %n, 0\n'
                '  br i1 %cmp, label %loop, label %exit\n'
                'loop:\n'
                '  %i = phi i32 [0, %entry], [%i_next, %loop]\n'
                '  %idx = sext i32 %i to i64\n'
                '  %sp = getelementptr float, ptr %src, i64 %idx\n'
                '  %dp = getelementptr float, ptr %dst, i64 %idx\n'
                '  %val = load float, ptr %sp\n'
                f'{body}\n'
                '  store float %res, ptr %dp\n'
                '  %i_next = add i32 %i, 1\n'
                '  %done = icmp eq i32 %i_next, %n\n'
                '  br i1 %done, label %exit, label %loop\n'
                'exit:\n'
                '  ret void\n'
                '}\n')

    def test_add_one(self):
        ir = self._make_unary_ir("add_one",
            "  %res = fadd float %val, 1.0")
        data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        result = self._run_f32_unary("add_one", ir, data)
        np.testing.assert_allclose(result, data + 1.0, atol=1e-6)

    def test_square(self):
        ir = self._make_unary_ir("square",
            "  %res = fmul float %val, %val")
        data = np.array([2.0, 3.0, -4.0, 0.5], dtype=np.float32)
        result = self._run_f32_unary("square", ir, data)
        np.testing.assert_allclose(result, data * data, atol=1e-6)

    def test_negate(self):
        ir = self._make_unary_ir("negate",
            "  %res = fneg float %val")
        data = np.array([1.0, -2.0, 0.0, 3.14], dtype=np.float32)
        result = self._run_f32_unary("negate", ir, data)
        np.testing.assert_allclose(result, -data, atol=1e-6)

    def test_sqrt(self):
        ir = self._make_unary_ir("do_sqrt",
            "  %res = call float @llvm.sqrt.f32(float %val)",
            declares="declare float @llvm.sqrt.f32(float)\n")
        data = np.array([4.0, 9.0, 16.0, 0.25], dtype=np.float32)
        result = self._run_f32_unary("do_sqrt", ir, data)
        np.testing.assert_allclose(result, np.sqrt(data), atol=1e-6)

    def test_abs(self):
        ir = self._make_unary_ir("do_abs",
            "  %res = call float @llvm.fabs.f32(float %val)",
            declares="declare float @llvm.fabs.f32(float)\n")
        data = np.array([-1.0, 2.0, -3.0, 0.0], dtype=np.float32)
        result = self._run_f32_unary("do_abs", ir, data)
        np.testing.assert_allclose(result, np.abs(data), atol=1e-6)

    def test_exp(self):
        ir = self._make_unary_ir("do_exp",
            "  %res = call float @expf(float %val)",
            declares="declare float @expf(float)\n")
        data = np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float32)
        result = self._run_f32_unary("do_exp", ir, data)
        np.testing.assert_allclose(result, np.exp(data), rtol=1e-5)

    def test_sin(self):
        ir = self._make_unary_ir("do_sin",
            "  %res = call float @sinf(float %val)",
            declares="declare float @sinf(float)\n")
        data = np.array([0.0, 1.5708, 3.1416, -1.5708], dtype=np.float32)
        result = self._run_f32_unary("do_sin", ir, data)
        np.testing.assert_allclose(result, np.sin(data), atol=1e-5)

    def test_large_array(self):
        ir = self._make_unary_ir("scale",
            "  %res = fmul float %val, 2.0")
        data = np.random.randn(4096).astype(np.float32)
        result = self._run_f32_unary("scale", ir, data)
        np.testing.assert_allclose(result, data * 2.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

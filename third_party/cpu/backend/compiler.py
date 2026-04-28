import functools
import hashlib
import os
import tempfile
from pathlib import Path

from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, Optional, Tuple

import shutil
import subprocess

from triton._C.libtriton import cpu, ir, llvm, passes
from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton.runtime.build import _build
import triton.backends.cpu.driver as cpu_driver


def min_dot_size(target: GPUTarget):
    # Other architectures will only support 16,16,16
    return lambda lhsType, rhsType: (4, 4, 4)


VecLib = cpu.passes.ttcpuir.VecLib
Ukernels = cpu.passes.ttcpuir.Ukernels

_TARGET_DEFAULTS = {
    "riscv64": {
        "target_arch": "riscv64",
        "target_triple": "riscv64-unknown-linux-gnu",
        "target_cpu": "generic-rv64",
        "target_features": "+m,+a,+f,+d,+c",
        "target_abi": "lp64d",
    },
}

_RISCV_BASE_FEATURES = frozenset({"m", "a", "f", "d", "c"})
_RISCV_SUPPORTED_EXTENSION_FEATURES = frozenset({"v", "zfh", "zfbfmin", "zvfh", "zvfhmin"})
_RISCV_BF16_FEATURES = frozenset({"zfbfmin"})
_RISCV_FP16_FEATURES = frozenset({"zfh"})
_RISCV_GCC_EXTENSION_ORDER = ("zfh", "zfbfmin", "zvfh", "zvfhmin")


def _target_feature_set(features):
    return frozenset(feature.strip().lstrip("+").lower()
                     for feature in features.split(",") if feature.strip())


_RISCV_EXTENSION_DEPS = {
    "zvfh": {"v", "zfh"},
    "zvfhmin": {"v"},
}


def _validate_riscv_features(features):
    import warnings
    feature_set = _target_feature_set(features)
    missing_base = _RISCV_BASE_FEATURES - feature_set
    if missing_base:
        raise ValueError(
            f"Unsupported target_features={features!r} for riscv64; "
            f"missing baseline features: {', '.join(sorted(missing_base))}.")
    unknown = feature_set - _RISCV_BASE_FEATURES - _RISCV_SUPPORTED_EXTENSION_FEATURES
    if unknown:
        warnings.warn(
            f"Unknown riscv64 target_features: {', '.join(sorted(unknown))}; "
            f"falling back to baseline rv64gc. "
            f"Supported extensions: {', '.join(sorted(_RISCV_SUPPORTED_EXTENSION_FEATURES))}.",
            stacklevel=3)
    for ext, deps in _RISCV_EXTENSION_DEPS.items():
        if ext in feature_set:
            missing_deps = deps - feature_set
            if missing_deps:
                raise ValueError(
                    f"Extension '{ext}' requires {', '.join(sorted(missing_deps))} "
                    f"but target_features={features!r} is missing them.")


def _sanitized_riscv_features(features):
    feature_set = _target_feature_set(features)
    unknown = feature_set - _RISCV_BASE_FEATURES - _RISCV_SUPPORTED_EXTENSION_FEATURES
    if unknown:
        return _RISCV_BASE_FEATURES.copy()
    return feature_set


def _riscv_features_to_march(features):
    import warnings
    _validate_riscv_features(features)
    feature_set = _target_feature_set(features)
    unknown = feature_set - _RISCV_BASE_FEATURES - _RISCV_SUPPORTED_EXTENSION_FEATURES
    if unknown:
        return "rv64gc"
    march = "rv64gc"
    if "v" in feature_set:
        march += "v"
    ordered_extensions = [
        ext for ext in _RISCV_GCC_EXTENSION_ORDER if ext in feature_set
    ]
    if ordered_extensions:
        march += "_" + "_".join(ordered_extensions)
    return march


def _target_features_to_march(options):
    if options.target_arch == "riscv64":
        return _riscv_features_to_march(options.target_features)
    raise RuntimeError(f"Unsupported target_arch for cross-compilation: {options.target_arch}")


def _feature_name_set(features):
    if isinstance(features, str):
        return _target_feature_set(features)
    return frozenset(str(feature).strip().lstrip("+").lower()
                     for feature in features if str(feature).strip())


def _bf16_conversion_policy(arch, features):
    feature_set = _feature_name_set(features)
    if arch == "x86_64":
        has_hw_bf16 = "avx512bf16" in feature_set
        return not has_hw_bf16, not has_hw_bf16
    if arch == "riscv64":
        has_hw_bf16 = bool(_RISCV_BF16_FEATURES & feature_set)
        return not has_hw_bf16, not has_hw_bf16
    if arch in ("aarch64", "armv8", "arm64"):
        return False, False
    return True, True


def _fp16_math_promotion_policy(arch, features):
    feature_set = _feature_name_set(features)
    if arch == "riscv64":
        return "zfh" not in feature_set
    return True


def _validate_target_tuple(args):
    arch = args.get("target_arch", "")
    defaults = _TARGET_DEFAULTS.get(arch)
    if defaults is None:
        return

    for field in ("target_triple", "target_cpu", "target_abi"):
        value = args.get(field)
        if value != defaults[field]:
            raise ValueError(
                f"Unsupported {field}={value!r} for {arch}; "
                f"expected {defaults[field]!r}.")

    features = args.get("target_features", "")
    if arch == "riscv64":
        _validate_riscv_features(features)
    elif _target_feature_set(features) != _target_feature_set(defaults["target_features"]):
        raise ValueError(
            f"Unsupported target_features={features!r} for {arch}; "
            f"expected {defaults['target_features']!r}.")


def _find_cross_compiler(target_arch):
    env_var = f"TRITON_CPU_{target_arch.upper()}_CC"
    cc = os.environ.get(env_var)
    if cc:
        return cc
    candidates = [
        f"{target_arch}-linux-gnu-gcc",
        f"{target_arch}-unknown-linux-gnu-gcc",
    ]
    for c in candidates:
        if shutil.which(c):
            return c
    raise RuntimeError(
        f"No cross compiler found for {target_arch}. "
        f"Tried: {', '.join(candidates)}. "
        f"Set {env_var} to specify one.")


def _cross_build(name, src, tmpdir, options):
    cc = _find_cross_compiler(options.target_arch)
    so = os.path.join(tmpdir, f"{name}.so")
    arch_upper = options.target_arch.upper()
    sysroot = os.environ.get(f"TRITON_CPU_{arch_upper}_SYSROOT", "")
    runtime_dir = os.environ.get(f"TRITON_CPU_{arch_upper}_RUNTIME_DIR", "")
    if runtime_dir:
        _validate_cross_runtime(runtime_dir, options.target_arch)
    march = _target_features_to_march(options)
    cc_cmd = [cc, src, "-O3", "-shared", "-fPIC", "-Wno-psabi", "-o", so,
              f"-march={march}", f"-mabi={options.target_abi}"]
    if sysroot:
        cc_cmd.append(f"--sysroot={sysroot}")
    cc_cmd += ["-lm"]
    if _riscv_sleef_available(options):
        sleef_dir = os.environ.get(f"TRITON_CPU_{arch_upper}_SLEEF_DIR", "")
        cc_cmd += [f"-L{sleef_dir}", "-lsleef"]
    if runtime_dir:
        cc_cmd += [f"-L{runtime_dir}", "-lTritonCPURuntime",
                   f"-Wl,-rpath,{runtime_dir}"]
    if not os.environ.get("TRITON_DISABLE_OPENMP"):
        cc_cmd.append("-fopenmp")
    ret = subprocess.run(cc_cmd, capture_output=True, text=True)
    if ret.returncode != 0:
        raise RuntimeError(
            f"Cross-compilation failed:\n{' '.join(cc_cmd)}\n{ret.stderr}")
    _validate_elf_machine(so, options.target_arch)
    return so


_REQUIRED_RVVM1_SYMBOLS = (
    "Sleef_sinfx_u10rvvm1", "Sleef_cosfx_u10rvvm1",
    "Sleef_expfx_u10rvvm1", "Sleef_logfx_u10rvvm1",
)


def _riscv_sleef_available(options):
    if options.target_arch != "riscv64":
        return False
    features = _sanitized_riscv_features(options.target_features)
    if "v" not in features:
        return False
    arch_upper = options.target_arch.upper()
    sleef_dir = os.environ.get(f"TRITON_CPU_{arch_upper}_SLEEF_DIR", "")
    if not sleef_dir:
        return False
    lib_path = os.path.join(sleef_dir, "libsleef.a")
    if not os.path.isfile(lib_path):
        return False
    cross_nm = shutil.which("riscv64-linux-gnu-nm")
    if not cross_nm:
        return False
    try:
        ret = subprocess.run([cross_nm, "--defined-only", lib_path],
                            capture_output=True, text=True, timeout=10)
        if ret.returncode != 0:
            return False
        for sym in _REQUIRED_RVVM1_SYMBOLS:
            if f" T {sym}" not in ret.stdout and f" t {sym}" not in ret.stdout:
                return False
        readelf = shutil.which("riscv64-linux-gnu-readelf") or shutil.which("readelf")
        if not readelf:
            return False
        ret = subprocess.run([readelf, "-h", lib_path],
                            capture_output=True, text=True, timeout=10)
        if ret.returncode != 0:
            return False
        import re
        machines = re.findall(r"Machine:\s+(.+)", ret.stdout)
        if not machines:
            return False
        if any("RISC-V" not in m for m in machines):
            return False
        return True
    except Exception:
        return False


def _validate_cross_runtime(runtime_dir, target_arch):
    runtime_so = os.path.join(runtime_dir, "libTritonCPURuntime.so")
    if not os.path.isfile(runtime_so):
        raise RuntimeError(
            f"TRITON_CPU_{target_arch.upper()}_RUNTIME_DIR={runtime_dir!r} "
            f"does not contain libTritonCPURuntime.so.")
    _validate_elf_machine(runtime_so, target_arch)


_EXPECTED_ELF_MACHINES = {"riscv64": (243, "RISC-V")}


def _validate_elf_machine(so_path, target_arch):
    if target_arch not in _EXPECTED_ELF_MACHINES:
        return
    expected_machine, expected_name = _EXPECTED_ELF_MACHINES[target_arch]
    _validate_elf_machine_internal(so_path, target_arch, expected_machine)
    readelf = shutil.which("readelf")
    if not readelf:
        return
    ret = subprocess.run([readelf, "-h", so_path], capture_output=True, text=True)
    if ret.returncode != 0:
        raise RuntimeError(f"readelf failed on {so_path}: {ret.stderr}")
    if expected_name not in ret.stdout:
        raise RuntimeError(
            f"Cross-compiled {so_path} is not a {expected_name} ELF. "
            f"readelf output:\n{ret.stdout}")


def _validate_elf_machine_internal(so_path, target_arch, expected_machine):
    import struct as _struct
    with open(so_path, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20:
        raise RuntimeError(
            f"Cross-compiled {so_path} is too small to be a valid ELF "
            f"({len(hdr)} bytes, need at least 20).")
    if hdr[:4] != b'\x7fELF':
        raise RuntimeError(
            f"Cross-compiled {so_path} is not an ELF file "
            f"(magic: {hdr[:4]!r}, expected b'\\x7fELF').")
    ei_class = hdr[4]
    if ei_class != 2:
        raise RuntimeError(
            f"Cross-compiled {so_path} has unexpected ELF class "
            f"(EI_CLASS={ei_class}, expected 2=ELF64 for {target_arch}).")
    ei_data = hdr[5]
    if ei_data != 1:
        raise RuntimeError(
            f"Cross-compiled {so_path} has unexpected ELF endianness "
            f"(EI_DATA={ei_data}, expected 1=little-endian for {target_arch}).")
    machine = _struct.unpack_from('<H', hdr, 18)[0]
    if machine != expected_machine:
        raise RuntimeError(
            f"Cross-compiled {so_path} has ELF machine {machine}, "
            f"expected {expected_machine} ({target_arch}).")


@dataclass(frozen=True)
class CPUOptions:
    # GPU-specific options are used in several places.
    # For now, we just provide dummy values.
    backend_name: str = "cpu"
    # These options provide compatibility with GPU kernel calls.
    # All of them are ignored.
    num_warps: int = 0
    num_stages: int = 0
    num_ctas: int = 0
    # Max number of threads to be used for a kernel call.
    # Zero value is used to utilize all available CPU cores.
    num_cpu_threads: int = 0
    cluster_dims: tuple = (1, 1, 1)
    extern_libs: dict = None
    debug: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e5b16", "fp8e4nv")
    deprecated_fp8_dtypes: Tuple[str] = ()
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "tf32", "tf32x3")
    deprecated_fp8_dot_operand_dtypes: Tuple[str, ...] = ()
    allow_fp8e4nv: bool = True
    allow_fp8e4b15: bool = True
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    max_num_imprecise_acc_default: int = 0
    enable_fast_math: bool = True
    vec_lib: Optional[str] = 'libsleef'
    # TODO: Try to enable it.
    sanitize_overflow: bool = False
    instrumentation_mode: str = ""

    # TODO: We may introduce CPU-specific options like # of cores.
    ukernels: str = None

    target_arch: str = ""
    target_triple: str = ""
    target_cpu: str = ""
    target_features: str = ""
    target_abi: str = ""

    def __post_init__(self):
        pass

    def hash(self):
        hash_dict = dict(self.__dict__)
        if self.target_arch:
            arch_upper = self.target_arch.upper()
            for env_name in (f"TRITON_CPU_{arch_upper}_CC",
                             f"TRITON_CPU_{arch_upper}_SYSROOT",
                             f"TRITON_CPU_{arch_upper}_RUNTIME_DIR",
                             f"TRITON_CPU_{arch_upper}_SLEEF_DIR",
                             f"TRITON_CPU_{arch_upper}_QEMU",
                             "TRITON_DISABLE_OPENMP"):
                hash_dict[f"_env_{env_name}"] = os.environ.get(env_name, "")
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def get_vec_lib(self) -> VecLib:
        if self.vec_lib is None:
            return None
        # Parse enum from str here (instead of in parse_options()) because the options have to be JSON-serializable,
        # and pybind enums are not serializable.
        vec_lib = VecLib.__members__.get(self.vec_lib, None)
        if vec_lib is None:
            raise ValueError(
                f"Unexpected value for vec_lib: {self.vec_lib}, should be one of {{{', '.join(VecLib.__members__.keys())}}}"
            )
        return vec_lib

    def get_ukernels(self) -> Ukernels:
        raw_ukernels = os.getenv("TRITON_CPU_UKERNELS_LIB", self.ukernels)
        if raw_ukernels is None or raw_ukernels == "None":
            return None
        ukernels = Ukernels.__members__.get(raw_ukernels, None)
        if ukernels is None:
            raise ValueError(
                f"Unexpected value for ukernels: {raw_ukernels}, should be one of {{{', '.join(Ukernels.__members__.keys())}}}"
            )

        if ukernels == Ukernels.OneDNN and not cpu.onednn_available():
            import warnings
            # Warns on each compileation
            warnings.simplefilter('once', category=UserWarning)
            warnings.warn(
                "Warning! Triton build was made without OneDNN support. Check if \"CMAKE_PREFIX_PATH\" contains path to OneDNN during build. \n\t -------OneDNN will NOT be used-------",
                stacklevel=1)
            return None

        if ukernels == Ukernels.XSMM and not cpu.xsmm_available():
            import warnings
            # Warns on each compileation
            warnings.simplefilter('once', category=UserWarning)
            warnings.warn(
                "Warning! Triton build was made without XSMM support. Check if \"CMAKE_PREFIX_PATH\" contains path to XSMM during build. \n\t -------XSMM will NOT be used-------",
                stacklevel=1)
            return None

        return ukernels


class CPUBackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "cpu"

    def __init__(self, target: tuple) -> None:
        super().__init__(target)
        self.binary_ext = "so"
        self._host_arch = llvm.get_cpu_tripple().split("-")[0]
        self._host_name = llvm.get_cpu_name()
        self._host_features = llvm.get_cpu_features()

        target_arch = self.target.arch if isinstance(self.target.arch, str) else ""
        if target_arch and target_arch != self._host_arch:
            defaults = _TARGET_DEFAULTS.get(target_arch)
            if defaults is None:
                raise ValueError(
                    f"Unsupported CPU target architecture: {target_arch}. "
                    f"Supported: {', '.join(sorted(_TARGET_DEFAULTS.keys()))}")
            self.cpu_arch = target_arch
            self.cpu_name = defaults["target_cpu"]
            self.cpu_features = set()
            self._target_defaults = defaults
        else:
            self.cpu_arch = self._host_arch
            self.cpu_name = self._host_name
            self.cpu_features = self._host_features
            self._target_defaults = {}
            if 'amx-tile' in self.cpu_features:
                if not cpu.enable_amx():
                    import warnings
                    warnings.warn("Warning! Couldn't enable AMX for the process. AMX optimizations are disabled.")
                    self.cpu_features.discard('amx-tile')
                    self.cpu_features.discard('amx-int8')
                    self.cpu_features.discard('amx-fp16')
                    self.cpu_features.discard('amx-bf16')

    def parse_options(self, opts) -> Any:
        args = {k: opts[k] for k in CPUOptions.__dataclass_fields__.keys() if k in opts}
        if "enable_fast_math" not in args:
            args["enable_fast_math"] = os.getenv("TRITON_CPU_FAST_MATH", "1") != "0"
        if "supported_fp8_dtypes" not in args:
            supported_fp8_dtypes = set(CPUOptions.supported_fp8_dtypes)
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))
        target_fields = ("target_arch", "target_triple", "target_cpu", "target_features", "target_abi")
        for field in target_fields:
            if field not in args and self._target_defaults.get(field):
                args[field] = self._target_defaults[field]
        has_any = any(args.get(f) for f in target_fields)
        if has_any:
            missing = [f for f in target_fields if not args.get(f)]
            if missing:
                raise ValueError(
                    f"Incomplete cross-target options: {', '.join(missing)} not set. "
                    f"Either use a known target_arch (supported: {', '.join(sorted(_TARGET_DEFAULTS.keys()))}) "
                    f"or provide all target fields explicitly.")
            arch = args.get("target_arch", "")
            triple = args.get("target_triple", "")
            if arch and triple and arch not in triple:
                raise ValueError(
                    f"Mismatched target options: target_arch={arch!r} is not "
                    f"consistent with target_triple={triple!r}.")
            _validate_target_tuple(args)
        return CPUOptions(**args)

    def pack_metadata(self, metadata):
        return metadata

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": min_dot_size(self.target)}
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cpu import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        cpu.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt):
        # This is the same as the Nvidia backend.
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_combine(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        pm.run(mod, "make_ttir")
        return mod

    @staticmethod
    def make_ttcir(mod, metadata, opt):
        # TTIR -> TTCIR
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        cpu.passes.ttcpuir.add_scalarize(pm, True)
        cpu.passes.ttcpuir.add_convert_memory_ops(pm, True)
        cpu.passes.ttcpuir.add_convert_ptr_ops(pm)
        cpu.passes.ttcpuir.add_convert_elementwise_ops(pm)
        cpu.passes.ttcpuir.add_convert_elem_manip_ops(pm)
        cpu.passes.ttcpuir.add_convert_dot_op(pm)
        cpu.passes.ttcpuir.add_convert_histogram_op(pm)
        cpu.passes.ttcpuir.add_convert_reduction_op(pm, True, False)
        cpu.passes.ttcpuir.add_convert_scan_op(pm)
        cpu.passes.ttcpuir.add_convert_cf_ops(pm)
        cpu.passes.ttcpuir.add_convert_atomic_ops(pm)
        cpu.passes.ttcpuir.add_convert_debug_ops(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, "make_ttcir")
        metadata["cluster_dims"] = (opt.cluster_dims[0], opt.cluster_dims[1], opt.cluster_dims[2])
        return mod

    def _effective_arch(self, opt):
        return opt.target_arch if opt.target_arch else self.cpu_arch

    def _effective_features(self, opt):
        if opt.target_features:
            raw = set(f.lstrip("+").lower() for f in opt.target_features.split(",") if f.strip())
            if opt.target_arch == "riscv64":
                return _sanitized_riscv_features(opt.target_features)
            return raw
        return self.cpu_features

    def make_tttcir(self, mod, metadata, opt):
        # TTCIR -> Target TTCIR
        arch = self._effective_arch(opt)
        features = self._effective_features(opt)

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        cpu.passes.ttcpuir.add_triton_cpu_canonicalizer(pm)
        cpu.passes.ttcpuir.add_optimize_masks(pm)
        passes.common.add_canonicalizer(pm)
        if (ukernels := opt.get_ukernels()):
            cpu.passes.ttcpuir.add_loop_invariant_code_motion(pm)
            cpu.passes.ttcpuir.add_convert_dot_to_ukernels(pm, ukernels)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
        convert_bf16_dot_product = ((arch == "aarch64" or arch == "armv8")
                                    and 'fp-armv8' in features and 'neon' in features)
        if convert_bf16_dot_product:
            use_horizontal_sum = os.getenv("TRITON_CPU_DOT_PROD_HORIZ_SUM", "1") == "1"
            cpu.passes.ttcpuir.add_convert_dot_product(pm, use_horizontal_sum)
        if 'amx-tile' in features:
            amx_int8 = 'amx-int8' in features
            amx_fp16 = False
            amx_bf16 = 'amx-bf16' in features
            cpu.passes.ttcpuir.add_convert_dot_to_amx(pm, amx_int8, amx_fp16, amx_bf16)
        if 'avx512f' in features:
            cpu.passes.ttcpuir.add_convert_dot_to_fma(pm)
        if arch == "riscv64" and "v" in features:
            cpu.passes.ttcpuir.add_convert_dot_to_rvv(pm)
        cpu.passes.ttcpuir.add_convert_dot_generic(pm)

        promote_bf16_to_fp32, decompose_bf16_conv = _bf16_conversion_policy(
            arch, features)

        convert_mixed_precision_matmul = True
        promote_lib_math_to_fp32 = _fp16_math_promotion_policy(arch, features)
        cpu.passes.ttcpuir.add_convert_unsupported_ops(pm, promote_bf16_to_fp32, convert_mixed_precision_matmul,
                                                       promote_lib_math_to_fp32)
        decompose_fp8_conv = True
        cpu.passes.ttcpuir.add_decompose_fp_conversions(pm, decompose_bf16_conv, decompose_fp8_conv)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, "make_tttcir")
        return mod

    def make_llir(self, src, metadata, options):
        # warp-specialization mutates num_warps
        num_warp_groups = src.get_int_attr("triton_gpu.num-warp-groups-per-cta")
        if num_warp_groups is not None:
            metadata["num_warps"] *= num_warp_groups
        metadata["threads_per_warp"] = 1
        mod = src
        # TritonCPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        if options.get_ukernels() == Ukernels.OneDNN:
            cpu.passes.ttcpuir.add_ukernels_to_onednn_llvmir(pm)
        if options.get_ukernels() == Ukernels.XSMM:
            cpu.passes.ttcpuir.add_ukernels_to_xsmm_llvmir(pm)
        cpu.passes.ttcpuir.add_lower_vector_multi_dim(pm)
        cpu.passes.ttcpuir.add_expand_strided_metadata(pm)
        cpu.passes.ttcpuir.add_vector_to_scf(pm, True, 1, False)
        cpu.passes.ttcpuir.add_lower_affine(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.convert.add_index_to_llvmir(pm)
        cpu.passes.ttcpuir.add_func_op_to_llvmir(pm)
        cpu.passes.ttcpuir.add_program_id_to_llvmir(pm)
        cpu.passes.ttcpuir.add_memory_op_to_llvmir(pm)
        cpu.passes.ttcpuir.add_atomic_ops_to_llvmir(pm)
        cpu.passes.ttcpuir.add_debug_ops_to_llvmir(pm)

        features = self._effective_features(options)
        arch = self._effective_arch(options)

        vec_lib_requirements = {
            VecLib.libsleef: {"neon", "sse", "avx", "v"},
            VecLib.libmvec: {"avx512f"},
        }
        if (vec_lib := options.get_vec_lib()) and vec_lib_requirements[vec_lib] & features:
            if "v" in features and arch == "riscv64":
                if not _riscv_sleef_available(options):
                    vec_lib = None
            if vec_lib is not None:
                cpu.passes.ttcpuir.add_math_to_vec_lib(pm, vec_lib, features)

        passes.convert.add_math_to_llvmir(pm)
        cpu.passes.ttcpuir.add_math_to_libm(pm)
        cpu.passes.ttcpuir.add_vector_to_llvmir(pm, options.enable_fast_math, arch)
        cpu.passes.ttcpuir.add_memref_to_llvmir(pm)
        passes.convert.add_reconcile_unrealized(pm)
        passes.convert.add_arith_to_llvmir(pm)
        # passes.convert.add_cf_to_llvmir(pm)
        cpu.passes.ttcpuir.add_func_to_llvmir(pm)
        cpu.passes.ttcpuir.add_ub_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        if os.environ.get("TRITON_DISABLE_LINE_INFO", "0") == "0" and not options.target_triple:
            passes.llvmir.add_di_scope(pm)
        pm.run(mod, "make_llir")

        # Find kernel fn
        kernel_names = cpu.find_kernel_names(mod)
        assert len(kernel_names) == 1, f"expected exactly 1 kernel in a module, got {kernel_names}"

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        if llvm_mod is None:
            raise RuntimeError("Failed to convert to LLVM IR")
        if options.target_triple:
            llvm.set_target(llvm_mod, options.target_triple,
                            options.target_cpu, options.target_features)
            llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3,
                                 options.target_cpu, options.target_features,
                                 [], options.enable_fp_fusion)
        else:
            llvm.set_host_target(llvm_mod)
            llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3)
        # Get some metadata
        metadata["shared"] = 0
        metadata["name"] = kernel_names[0]
        ret = str(llvm_mod)
        del llvm_mod
        del context
        return ret

    @staticmethod
    def make_asm(src, metadata, options):
        if options.target_triple:
            return llvm.translate_to_asm(src, options.target_triple,
                                         options.target_cpu, options.target_features,
                                         [], options.enable_fp_fusion, False,
                                         options.enable_fast_math)
        return llvm.translate_to_host_asm(src, options.enable_fp_fusion, options.enable_fast_math)

    @staticmethod
    def make_so(src, metadata, options):
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_path = os.path.join(tmpdir, "kernel.s")
            Path(asm_path).write_text(src)
            if options.target_triple:
                so = _cross_build("kernel", asm_path, tmpdir, options)
            else:
                lib_dirs = cpu_driver.library_dirs
                libs = ["m", "TritonCPURuntime", "sleef"]
                ccflags = []
                so = _build("kernel", asm_path, tmpdir, lib_dirs,
                            cpu_driver.include_dirs, libs, ccflags)
            with open(so, "rb") as f:
                return f.read()

    def add_stages(self, stages, options, language):
        assert language == Language.TRITON
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["ttcir"] = lambda src, metadata: self.make_ttcir(src, metadata, options)
        stages["tttcir"] = lambda src, metadata: self.make_tttcir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["asm"] = lambda src, metadata: self.make_asm(src, metadata, options)
        stages["so"] = lambda src, metadata: self.make_so(src, metadata, options)

    @functools.lru_cache()
    def hash(self):
        defaults = self._target_defaults
        if defaults:
            parts = [defaults.get("target_triple", ""), defaults.get("target_cpu", ""),
                     defaults.get("target_features", ""), defaults.get("target_abi", "")]
            return "-".join(parts)
        return f"{self.cpu_arch}-{self.cpu_name}"

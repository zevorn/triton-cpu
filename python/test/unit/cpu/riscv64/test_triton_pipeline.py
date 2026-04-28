import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import triton
import triton.language as tl

from triton.backends.compiler import GPUTarget
from triton.backends.cpu.driver import _elf_machine
from triton.backends.cpu.qemu_runner import QemuRunner


def _has_cross_tools():
    return shutil.which("riscv64-linux-gnu-gcc") is not None


def _has_riscv_sleef():
    sleef_dir = os.environ.get("TRITON_CPU_RISCV64_SLEEF_DIR", "")
    return sleef_dir and os.path.isfile(os.path.join(sleef_dir, "libsleef.a"))


def _has_qemu():
    return shutil.which("qemu-riscv64") is not None


pytestmark = [
    pytest.mark.skipif(not _has_cross_tools(), reason="riscv64 cross compiler not installed"),
    pytest.mark.skipif(not _has_qemu(), reason="qemu-riscv64 not installed"),
]


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def _compile_vector_add(monkeypatch, tmp_path, block_size=32):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=vector_add_kernel,
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "out_ptr": "*fp32",
            "n_elements": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": block_size},
    )
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0))


def test_triton_vector_add_cross_compile_produces_riscv_elf(monkeypatch, tmp_path):
    compiled = _compile_vector_add(monkeypatch, tmp_path)

    assert _elf_machine(compiled.asm["so"]) == 243


def _assert_memory_alignment_at_most(llir, max_alignment):
    alignments = []
    for line in llir.splitlines():
        if "llvm.masked.load" in line or "llvm.masked.store" in line:
            alignments.extend(int(value) for value in re.findall(r"ptr align ([0-9]+)", line))
    assert alignments, "expected explicit masked memory alignments in generated LLVM IR"
    assert max(alignments) <= max_alignment


@pytest.mark.parametrize(
    ("n_elements", "base_offset_bytes"),
    [
        (257, 0),
        (0, 0),
        (257, 4),
    ],
)
def test_triton_vector_add_runs_under_qemu(monkeypatch, tmp_path, n_elements, base_offset_bytes):
    block_size = 32
    compiled = _compile_vector_add(monkeypatch, tmp_path, block_size=block_size)
    if base_offset_bytes:
        _assert_memory_alignment_at_most(compiled.asm["llir"], base_offset_bytes)

    out, expected = QemuRunner().run_vector_add(
        compiled.asm["so"],
        compiled.metadata.name,
        n=n_elements,
        block_size=block_size,
        base_offset_bytes=base_offset_bytes,
    )

    assert out.dtype == np.float32
    assert expected.dtype == np.float32
    assert out.shape == expected.shape
    if n_elements:
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)
    else:
        assert out.size == 0


def _compile_add_with_features(monkeypatch, tmp_path, dtype_sig, features, block_size=32):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=vector_add_kernel,
        signature={
            "x_ptr": f"*{dtype_sig}",
            "y_ptr": f"*{dtype_sig}",
            "out_ptr": f"*{dtype_sig}",
            "n_elements": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)


def test_rvv_vector_add_produces_rvv_instructions(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp32",
                                          "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    rvv_pattern = re.compile(r"\b(vsetvli|vsetivli|vle\d+|vse\d+|vfadd|vadd\.v)")
    matches = rvv_pattern.findall(asm)
    assert len(matches) > 0, "Triton +v kernel must produce RVV instructions"


def test_baseline_vector_add_has_no_rvv(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp32", None)
    asm = compiled.asm.get("asm", "")
    rvv_ops = re.findall(r"\bvsetvli\b|\bvle\d+\.v\b|\bvse\d+\.v\b|\bvfadd\.vv\b", asm)
    assert len(rvv_ops) == 0, f"Baseline rv64gc must not produce RVV: {rvv_ops[:5]}"


def test_bf16_baseline_no_zfbfmin_in_asm(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "bf16", None)
    asm = compiled.asm.get("asm", "")
    assert "zfbfmin" not in asm, "BF16 baseline must not have zfbfmin attribute"


def test_bf16_baseline_no_hw_bf16_instructions(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "bf16", None)
    asm = compiled.asm.get("asm", "")
    assert "fcvt.s.bf16" not in asm, "BF16 baseline must not use fcvt.s.bf16"
    assert "fcvt.bf16.s" not in asm, "BF16 baseline must not use fcvt.bf16.s"


def test_bf16_zfbfmin_has_hw_instructions(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "bf16",
                                          "+m,+a,+f,+d,+c,+zfbfmin")
    asm = compiled.asm.get("asm", "")
    assert "zfbfmin" in asm, "BF16 +zfbfmin must have extension marker in asm"
    assert "fcvt.s.bf16" in asm, "BF16 +zfbfmin must use fcvt.s.bf16 (bf16->f32 load)"
    assert "fcvt.bf16.s" in asm, "BF16 +zfbfmin must use fcvt.bf16.s (f32->bf16 store)"


def test_fp16_baseline_no_fadd_h(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp16", None)
    asm = compiled.asm.get("asm", "")
    assert "fadd.h" not in asm, "FP16 baseline must not produce fadd.h"


def test_fp16_zfh_produces_fadd_h(monkeypatch, tmp_path):
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp16",
                                          "+m,+a,+f,+d,+c,+zfh")
    asm = compiled.asm.get("asm", "")
    assert "fadd.h" in asm, "FP16 +zfh must produce fadd.h instruction"


def test_rvv_vector_add_runs_under_qemu(monkeypatch, tmp_path):
    block_size = 32
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp32",
                                          "+m,+a,+f,+d,+c,+v", block_size)
    out, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_vector_add(
        compiled.asm["so"],
        compiled.metadata.name,
        n=257,
        block_size=block_size,
    )
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)


# ============================================================
# Multi-threaded OpenMP qemu tests
# ============================================================

@pytest.mark.parametrize("num_threads", [1, 2, 4, 8])
def test_rvv_vector_add_omp_parallel_qemu(monkeypatch, tmp_path, num_threads):
    n, block_size = 4096, 32
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp32",
                                          "+m,+a,+f,+d,+c,+v", block_size)
    out, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_vector_add_omp(
        compiled.asm["so"],
        compiled.metadata.name,
        n=n,
        block_size=block_size,
        num_threads=num_threads,
    )
    assert out.dtype == np.float32
    assert out.shape == expected.shape
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_baseline_vector_add_omp_parallel_qemu(monkeypatch, tmp_path, num_threads):
    n, block_size = 2048, 32
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp32",
                                          None, block_size)
    out, expected = QemuRunner().run_vector_add_omp(
        compiled.asm["so"],
        compiled.metadata.name,
        n=n,
        block_size=block_size,
        num_threads=num_threads,
    )
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)


# ============================================================
# Softmax model fragment tests
# ============================================================

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride,
                   n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
    row_max = tl.max(row, axis=0)
    row_minus_max = tl.where(row_max == -float('inf'), 0.0, row - row_max)
    numerator = tl.where(mask, tl.exp(row_minus_max), 0.0)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    output_row_start = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


def _compile_softmax(monkeypatch, tmp_path, features=None, block_size=128):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=softmax_kernel,
        signature={
            "output_ptr": "*fp32",
            "input_ptr": "*fp32",
            "input_row_stride": "i32",
            "output_row_stride": "i32",
            "n_cols": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)


@pytest.mark.parametrize("n_rows,n_cols", [(1, 128), (4, 256), (8, 100)])
def test_softmax_baseline_qemu_correctness(monkeypatch, tmp_path, n_rows, n_cols):
    block_size = triton.next_power_of_2(n_cols)
    compiled = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=block_size)
    out, expected = QemuRunner().run_softmax(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    row_sums = out.sum(axis=1)
    np.testing.assert_allclose(row_sums, np.ones(n_rows), atol=1e-4)


@pytest.mark.parametrize("n_rows,n_cols", [(4, 256), (8, 100)])
def test_softmax_rvv_qemu_correctness(monkeypatch, tmp_path, n_rows, n_cols):
    block_size = triton.next_power_of_2(n_cols)
    compiled = _compile_softmax(monkeypatch, tmp_path,
                                features="+m,+a,+f,+d,+c,+v",
                                block_size=block_size)
    out, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_softmax(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)


def test_softmax_rvv_asm_has_vector_instructions(monkeypatch, tmp_path):
    compiled = _compile_softmax(monkeypatch, tmp_path,
                                features="+m,+a,+f,+d,+c,+v",
                                block_size=128)
    asm = compiled.asm.get("asm", "")
    rvv_pattern = re.compile(r"\b(vsetvli|vsetivli)\b")
    assert rvv_pattern.search(asm), "Softmax +v must produce RVV setup instructions"


def test_softmax_baseline_asm_no_rvv(monkeypatch, tmp_path):
    compiled = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=128)
    asm = compiled.asm.get("asm", "")
    assert not re.search(r"\b(vsetvli|vsetivli)\b", asm), \
        "Softmax baseline must not contain vsetvli or vsetivli"


@pytest.mark.skipif(not _has_riscv_sleef(), reason="SLEEF not available")
def test_softmax_rvv_sleef_dispatch(monkeypatch, tmp_path):
    compiled = _compile_softmax(monkeypatch, tmp_path,
                                features="+m,+a,+f,+d,+c,+v",
                                block_size=128)
    asm = compiled.asm.get("asm", "")
    assert "Sleef_expfx_u10rvvm1" in asm, \
        "Softmax +v with SLEEF must dispatch tl.exp to Sleef_expfx_u10rvvm1"


@pytest.mark.parametrize("num_threads", [1, 4])
def test_softmax_omp_parallel_qemu(monkeypatch, tmp_path, num_threads):
    n_rows, n_cols, block_size = 64, 128, 128
    compiled = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=block_size)
    out, expected = QemuRunner().run_softmax_omp(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size,
        num_threads=num_threads)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)


# ============================================================
# LayerNorm model fragment tests
# ============================================================

@triton.jit
def layernorm_fwd_kernel(
    X, Y, W, B, Mean, Rstd,
    stride, N, eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    Y += row * stride
    X += row * stride
    _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        a = tl.load(X + cols, mask=cols < N, other=0.).to(tl.float32)
        _mean += a
    mean = tl.sum(_mean, axis=0) / N
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + cols, mask=cols < N, other=0.).to(tl.float32)
        x = tl.where(cols < N, x - mean, 0.)
        _var += x * x
    var = tl.sum(_var, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(W + cols, mask=mask)
        b = tl.load(B + cols, mask=mask)
        x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)
        x_hat = (x - mean) * rstd
        y = x_hat * w + b
        tl.store(Y + cols, y, mask=mask)


def _compile_layernorm(monkeypatch, tmp_path, features=None, block_size=128,
                       N=128, eps=1e-5):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=layernorm_fwd_kernel,
        signature={
            "X": "*fp32", "Y": "*fp32", "W": "*fp32", "B": "*fp32",
            "Mean": "*fp32", "Rstd": "*fp32",
            "stride": "i32", "N": "i32",
            "eps": "constexpr", "BLOCK_SIZE": "constexpr",
        },
        constexprs={"eps": eps, "BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)


def test_layernorm_baseline_qemu_correctness(monkeypatch, tmp_path):
    M, N, block_size = 4, 128, 128
    compiled = _compile_layernorm(monkeypatch, tmp_path, features=None,
                                  block_size=block_size, N=N)
    out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = QemuRunner().run_layernorm_fwd(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size)
    np.testing.assert_allclose(out_y, exp_y, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(out_mean, exp_mean, atol=1e-4)
    np.testing.assert_allclose(out_rstd, exp_rstd, atol=1e-3)


def test_layernorm_multipass_qemu_correctness(monkeypatch, tmp_path):
    M, N, block_size = 2, 256, 64
    compiled = _compile_layernorm(monkeypatch, tmp_path, features=None,
                                  block_size=block_size, N=N)
    out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = QemuRunner().run_layernorm_fwd(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size)
    np.testing.assert_allclose(out_y, exp_y, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(out_mean, exp_mean, atol=1e-4)
    np.testing.assert_allclose(out_rstd, exp_rstd, atol=1e-3)


def test_layernorm_rvv_qemu_correctness(monkeypatch, tmp_path):
    M, N, block_size = 4, 128, 128
    compiled = _compile_layernorm(monkeypatch, tmp_path,
                                  features="+m,+a,+f,+d,+c,+v",
                                  block_size=block_size, N=N)
    out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_layernorm_fwd(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size)
    np.testing.assert_allclose(out_y, exp_y, atol=1e-3, rtol=1e-3)


# ============================================================
# MLP multi-kernel composition tests
# ============================================================

@triton.jit
def gelu_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(input_ptr + offsets, mask=mask)
    c = 0.7978845608028654  # sqrt(2/pi)
    out = 0.5 * x * (1.0 + tl.extra.libdevice.tanh(c * (x + 0.044715 * x * x * x)))
    tl.store(output_ptr + offsets, out, mask=mask)


def _compile_gelu(monkeypatch, tmp_path, features=None, block_size=128):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=gelu_kernel,
        signature={
            "input_ptr": "*fp32",
            "output_ptr": "*fp32",
            "n_elements": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        constexprs={"BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)


def _run_mlp_test(monkeypatch, tmp_path, features=None):
    M, K, H, N = 16, 64, 128, 64
    block_m, block_n, block_k = 16, 16, 16
    gelu_block = 128
    mm1 = _compile_matmul(monkeypatch, tmp_path, block_m=block_m,
                          block_n=block_n, block_k=block_k, features=features)
    gelu_c = _compile_gelu(monkeypatch, tmp_path, features=features,
                           block_size=gelu_block)
    mm2 = _compile_matmul(monkeypatch, tmp_path, block_m=block_m,
                          block_n=block_n, block_k=block_k, features=features)
    runner = QemuRunner(target_features=features) if features else QemuRunner()
    return runner.run_mlp(
        matmul1_so_bytes=mm1.asm["so"], matmul1_name=mm1.metadata.name,
        gelu_so_bytes=gelu_c.asm["so"], gelu_name=gelu_c.metadata.name,
        matmul2_so_bytes=mm2.asm["so"], matmul2_name=mm2.metadata.name,
        M=M, K=K, H=H, N=N,
        block_m=block_m, block_n=block_n, block_k=block_k,
        gelu_block=gelu_block)


def test_mlp_baseline_qemu_correctness(monkeypatch, tmp_path):
    out, expected = _run_mlp_test(monkeypatch, tmp_path, features=None)
    np.testing.assert_allclose(out, expected, atol=0.1, rtol=1e-2)


def test_mlp_rvv_qemu_correctness(monkeypatch, tmp_path):
    out, expected = _run_mlp_test(monkeypatch, tmp_path,
                                  features="+m,+a,+f,+d,+c,+v")
    np.testing.assert_allclose(out, expected, atol=0.1, rtol=1e-2)


# ============================================================
# Cross-path, negative, and OpenMP equality tests
# ============================================================

def test_softmax_all_neg_inf_produces_uniform(monkeypatch, tmp_path):
    import warnings
    n_rows, n_cols = 4, 100
    block_size = triton.next_power_of_2(n_cols)
    compiled = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=block_size)
    neg_inf_input = np.full((n_rows, n_cols), -float('inf'), dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, expected = QemuRunner().run_softmax(
            compiled.asm["so"], compiled.metadata.name,
            n_rows=n_rows, n_cols=n_cols, block_size=block_size,
            input_data=neg_inf_input)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warnings) == 0, \
        f"run_softmax must not emit RuntimeWarning for all-inf input, got: {runtime_warnings}"
    assert not np.any(np.isnan(out)), "all -inf softmax must not produce NaN"
    assert np.all(np.isfinite(out)), "all -inf softmax must produce finite output"
    expected_uniform = 1.0 / n_cols
    np.testing.assert_allclose(out, expected_uniform, atol=1e-6)
    np.testing.assert_allclose(expected, expected_uniform, atol=1e-6)
    row_sums = out.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-4)


def test_softmax_baseline_vs_rvv_match(monkeypatch, tmp_path):
    n_rows, n_cols, block_size = 4, 256, 256
    baseline = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=block_size)
    rvv = _compile_softmax(monkeypatch, tmp_path,
                           features="+m,+a,+f,+d,+c,+v",
                           block_size=block_size)
    rng = np.random.default_rng(99)
    x = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    out_base, _ = QemuRunner().run_softmax(
        baseline.asm["so"], baseline.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size, input_data=x)
    out_rvv, _ = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_softmax(
        rvv.asm["so"], rvv.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size, input_data=x)
    np.testing.assert_allclose(out_base, out_rvv, atol=1e-4, rtol=1e-4)


def test_softmax_no_sleef_fallback_compiles_and_runs(monkeypatch, tmp_path):
    monkeypatch.delenv("TRITON_CPU_RISCV64_SLEEF_DIR", raising=False)
    compiled = _compile_softmax(monkeypatch, tmp_path,
                                features="+m,+a,+f,+d,+c,+v",
                                block_size=128)
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, "no-SLEEF softmax must not dispatch to SLEEF"
    out, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_softmax(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=4, n_cols=128, block_size=128)
    np.testing.assert_allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_softmax_omp_exact_cross_thread_equality(monkeypatch, tmp_path):
    n_rows, n_cols, block_size = 64, 128, 128
    compiled = _compile_softmax(monkeypatch, tmp_path, features=None,
                                block_size=block_size)
    rng = np.random.default_rng(77)
    x = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    out_1, _ = QemuRunner().run_softmax_omp(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size,
        num_threads=1, input_data=x)
    out_4, _ = QemuRunner().run_softmax_omp(
        compiled.asm["so"], compiled.metadata.name,
        n_rows=n_rows, n_cols=n_cols, block_size=block_size,
        num_threads=4, input_data=x)
    assert np.array_equal(out_1, out_4), \
        f"OMP softmax threads=1 vs 4 must be bitwise equal, max_diff={np.max(np.abs(out_1 - out_4))}"


def test_layernorm_baseline_vs_rvv_match(monkeypatch, tmp_path):
    M, N, block_size = 4, 128, 128
    baseline = _compile_layernorm(monkeypatch, tmp_path, features=None,
                                  block_size=block_size, N=N)
    rvv = _compile_layernorm(monkeypatch, tmp_path,
                             features="+m,+a,+f,+d,+c,+v",
                             block_size=block_size, N=N)
    out_base_y, out_base_mean, out_base_rstd, _, _, _ = QemuRunner().run_layernorm_fwd(
        baseline.asm["so"], baseline.metadata.name, M=M, N=N, block_size=block_size)
    out_rvv_y, out_rvv_mean, out_rvv_rstd, _, _, _ = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_layernorm_fwd(
        rvv.asm["so"], rvv.metadata.name, M=M, N=N, block_size=block_size)
    np.testing.assert_allclose(out_base_y, out_rvv_y, atol=1e-3)
    np.testing.assert_allclose(out_base_mean, out_rvv_mean, atol=1e-4)
    np.testing.assert_allclose(out_base_rstd, out_rvv_rstd, atol=1e-3)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_layernorm_omp_parallel_qemu(monkeypatch, tmp_path, num_threads):
    M, N, block_size = 32, 128, 128
    compiled = _compile_layernorm(monkeypatch, tmp_path, features=None,
                                  block_size=block_size, N=N)
    out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd = QemuRunner().run_layernorm_fwd_omp(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size, num_threads=num_threads)
    np.testing.assert_allclose(out_y, exp_y, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(out_mean, exp_mean, atol=1e-4)
    np.testing.assert_allclose(out_rstd, exp_rstd, atol=1e-3)


def test_layernorm_omp_exact_cross_thread_equality(monkeypatch, tmp_path):
    M, N, block_size = 32, 128, 128
    compiled = _compile_layernorm(monkeypatch, tmp_path, features=None,
                                  block_size=block_size, N=N)
    out_y_1, out_mean_1, out_rstd_1, _, _, _ = QemuRunner().run_layernorm_fwd_omp(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size, num_threads=1)
    out_y_4, out_mean_4, out_rstd_4, _, _, _ = QemuRunner().run_layernorm_fwd_omp(
        compiled.asm["so"], compiled.metadata.name,
        M=M, N=N, block_size=block_size, num_threads=4)
    assert np.array_equal(out_y_1, out_y_4), "layernorm OMP Y threads=1 vs 4 must be bitwise equal"
    assert np.array_equal(out_mean_1, out_mean_4), "layernorm OMP Mean must be bitwise equal"
    assert np.array_equal(out_rstd_1, out_rstd_4), "layernorm OMP Rstd must be bitwise equal"


def test_mlp_invalid_so_raises(monkeypatch, tmp_path):
    gelu_c = _compile_gelu(monkeypatch, tmp_path, features=None, block_size=128)
    mm = _compile_matmul(monkeypatch, tmp_path)
    invalid_so = b"not a valid ELF"
    with pytest.raises(RuntimeError):
        QemuRunner().run_mlp(
            matmul1_so_bytes=mm.asm["so"], matmul1_name=mm.metadata.name,
            gelu_so_bytes=gelu_c.asm["so"], gelu_name=gelu_c.metadata.name,
            matmul2_so_bytes=invalid_so, matmul2_name="nonexistent",
            M=16, K=64, H=128, N=64)


def test_mlp_wrong_gelu_symbol_raises(monkeypatch, tmp_path):
    mm = _compile_matmul(monkeypatch, tmp_path)
    gelu_c = _compile_gelu(monkeypatch, tmp_path, features=None, block_size=128)
    with pytest.raises(RuntimeError):
        QemuRunner().run_mlp(
            matmul1_so_bytes=mm.asm["so"], matmul1_name=mm.metadata.name,
            gelu_so_bytes=gelu_c.asm["so"], gelu_name="wrong_symbol",
            matmul2_so_bytes=mm.asm["so"], matmul2_name=mm.metadata.name,
            M=16, K=64, H=128, N=64)


def test_mlp_wrong_matmul2_symbol_raises(monkeypatch, tmp_path):
    mm = _compile_matmul(monkeypatch, tmp_path)
    gelu_c = _compile_gelu(monkeypatch, tmp_path, features=None, block_size=128)
    with pytest.raises(RuntimeError):
        QemuRunner().run_mlp(
            matmul1_so_bytes=mm.asm["so"], matmul1_name=mm.metadata.name,
            gelu_so_bytes=gelu_c.asm["so"], gelu_name=gelu_c.metadata.name,
            matmul2_so_bytes=mm.asm["so"], matmul2_name="wrong_symbol",
            M=16, K=64, H=128, N=64)


def test_mlp_dimension_mismatch_raises(monkeypatch, tmp_path):
    mm = _compile_matmul(monkeypatch, tmp_path)
    gelu_c = _compile_gelu(monkeypatch, tmp_path, features=None, block_size=128)
    with pytest.raises(RuntimeError, match="dimension mismatch|qemu execution failed"):
        QemuRunner().run_mlp(
            matmul1_so_bytes=mm.asm["so"], matmul1_name=mm.metadata.name,
            gelu_so_bytes=gelu_c.asm["so"], gelu_name=gelu_c.metadata.name,
            matmul2_so_bytes=mm.asm["so"], matmul2_name=mm.metadata.name,
            M=16, K=64, H=128, N=64,
            w2_shape=(129, 64))


def test_missing_cross_compiler_raises():
    from unittest.mock import patch
    with patch("triton.backends.cpu.qemu_runner._find_cross_compiler",
               side_effect=RuntimeError("no cross compiler")):
        with pytest.raises(RuntimeError, match="no cross compiler"):
            QemuRunner()


def test_missing_qemu_raises():
    from unittest.mock import patch
    with patch("triton.backends.cpu.qemu_runner._find_qemu",
               side_effect=RuntimeError("qemu not found")):
        with pytest.raises(RuntimeError, match="qemu not found"):
            QemuRunner()


def test_qemu_nonzero_exit_raises(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    runner = QemuRunner()
    fake_result = MagicMock()
    fake_result.returncode = 1
    fake_result.stderr = "simulated qemu failure"
    fake_result.stdout = ""
    monkeypatch.setattr("triton.backends.cpu.qemu_runner.subprocess.run",
                        lambda *a, **kw: fake_result)
    with pytest.raises(RuntimeError, match="qemu execution failed"):
        runner._run_qemu("/tmp/fake-driver", [], str(tmp_path))


def test_qemu_timeout_raises(monkeypatch, tmp_path):
    import subprocess as _subprocess
    runner = QemuRunner()
    def fake_subprocess_run(*args, **kwargs):
        raise _subprocess.TimeoutExpired(cmd="qemu", timeout=60)
    monkeypatch.setattr("triton.backends.cpu.qemu_runner.subprocess.run",
                        fake_subprocess_run)
    with pytest.raises(_subprocess.TimeoutExpired):
        runner._run_qemu("/tmp/fake-driver", [], str(tmp_path))


def test_layernorm_non_power_of_two_block_size_rejected(monkeypatch, tmp_path):
    with pytest.raises(Exception):
        _compile_layernorm(monkeypatch, tmp_path, features=None,
                           block_size=100, N=128)


# ============================================================
# BF16/FP16 qemu correctness tests (AC-3, AC-4)
# ============================================================

@pytest.mark.parametrize("features", [
    None,
    "+m,+a,+f,+d,+c,+zfbfmin",
])
def test_bf16_vector_add_qemu_correctness(monkeypatch, tmp_path, features):
    n, block_size = 128, 32
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "bf16",
                                          features, block_size)
    feat_str = features or "+m,+a,+f,+d,+c"
    result, expected = QemuRunner(
        target_features=feat_str
    ).run_typed_vector_add(compiled.asm["so"], compiled.metadata.name,
                            "bf16", n=n, block_size=block_size)
    np.testing.assert_allclose(result, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("features", [
    None,
    "+m,+a,+f,+d,+c,+zfh",
])
def test_fp16_vector_add_qemu_correctness(monkeypatch, tmp_path, features):
    n, block_size = 128, 32
    compiled = _compile_add_with_features(monkeypatch, tmp_path, "fp16",
                                          features, block_size)
    feat_str = features or "+m,+a,+f,+d,+c"
    result, expected = QemuRunner(
        target_features=feat_str
    ).run_typed_vector_add(compiled.asm["so"], compiled.metadata.name,
                            "fp16", n=n, block_size=block_size)
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3)


# ============================================================
# tl.dot matmul tests (AC-5)
# ============================================================

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _compile_matmul(monkeypatch, tmp_path, features=None,
                    block_m=16, block_n=16, block_k=16):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=matmul_kernel,
        signature={
            "a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
            "M": "i32", "N": "i32", "K": "i32",
            "stride_am": "i32", "stride_ak": "i32",
            "stride_bk": "i32", "stride_bn": "i32",
            "stride_cm": "i32", "stride_cn": "i32",
            "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        constexprs={"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)


def test_rvv_matmul_produces_rvv_fma_instructions(monkeypatch, tmp_path):
    compiled = _compile_matmul(monkeypatch, tmp_path, "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    rvv_fma = re.compile(r"\b(vfmacc|vfmadd|vfnmacc|vfnmadd|vfmsac|vfnmsac)")
    fma_hits = rvv_fma.findall(asm)
    assert len(fma_hits) > 0, "tl.dot matmul with +v must produce RVV FMA instructions"
    rvv_setup = re.compile(r"\b(vsetvli|vsetivli)")
    assert len(rvv_setup.findall(asm)) > 0, "Must have RVV setup (vsetvli)"
    rvv_mem = re.compile(r"\b(vle\d+|vse\d+)")
    assert len(rvv_mem.findall(asm)) > 0, "Must have RVV load/store"


def test_baseline_matmul_has_no_rvv(monkeypatch, tmp_path):
    compiled = _compile_matmul(monkeypatch, tmp_path, None)
    asm = compiled.asm.get("asm", "")
    rvv_ops = re.findall(
        r"\bvsetvli\b|\bvsetivli\b|\bvfmacc\b|\bvfmadd\b|\bvfnmacc\b|"
        r"\bvfmsac\b|\bvle\d+\.v\b|\bvse\d+\.v\b", asm)
    assert len(rvv_ops) == 0, f"Baseline matmul must not produce RVV: {rvv_ops[:5]}"


@triton.jit
def i8_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k).to(tl.int8)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k).to(tl.int8)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def test_unsupported_i8_dot_skips_rvv_fma(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    src = triton.compiler.ASTSource(
        fn=i8_matmul_kernel,
        signature={
            "a_ptr": "*i8", "b_ptr": "*i8", "c_ptr": "*i32",
            "M": "i32", "N": "i32", "K": "i32",
            "stride_am": "i32", "stride_ak": "i32",
            "stride_bk": "i32", "stride_bn": "i32",
            "stride_cm": "i32", "stride_cn": "i32",
            "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        constexprs={"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16},
    )
    compiled = triton.compile(
        src, target=GPUTarget("cpu", "riscv64", 0),
        options={"target_features": "+m,+a,+f,+d,+c,+v"})
    asm = compiled.asm.get("asm", "")
    rvv_fma = re.findall(r"\bvfmacc\b|\bvfmadd\b|\bvfnmacc\b|\bvfnmadd\b", asm)
    assert len(rvv_fma) == 0, (
        f"i8 tl.dot with +v must skip ConvertDotToRVV (no float FMA): {rvv_fma[:5]}")


def test_rvv_matmul_correctness_under_qemu(monkeypatch, tmp_path):
    M, N, K = 256, 256, 128
    compiled = _compile_matmul(monkeypatch, tmp_path, "+m,+a,+f,+d,+c,+v")
    result, expected = QemuRunner(
        target_features="+m,+a,+f,+d,+c,+v"
    ).run_matmul(compiled.asm["so"], compiled.metadata.name, M, N, K)
    max_diff = np.max(np.abs(result - expected))
    assert max_diff < 0.1, f"Matmul max_diff={max_diff:.4f}, expected < 0.1"


# ============================================================
# libsleef RVV fallback tests (AC-6)
# ============================================================

@triton.jit
def math_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, tl.sin(x), mask=mask)


_UNARY_MATH_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 7) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, int, int, int, int, int, int, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    int n = atoi(argv[5]); int bs = atoi(argv[6]);
    FILE *fin = fopen(argv[3], "rb");
    float *x = (float*)malloc(n*4);
    float *out = (float*)calloc(n, 4);
    fread(x, 4, n, fin); fclose(fin);
    int gridX = (n + bs - 1) / bs;
    for (int pid = 0; pid < gridX; pid++) fn(x, out, n, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb");
    fwrite(out, 4, n, fout); fclose(fout);
    free(x); free(out); dlclose(lib); return 0;
}
"""


def _compile_math_kernel(monkeypatch, tmp_path, math_fn, features=None, block_size=32):
    monkeypatch.setenv("TRITON_BACKENDS_IN_TREE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)

    @triton.jit
    def kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, math_fn(x), mask=mask)

    src = triton.compiler.ASTSource(
        fn=kernel,
        signature={"x_ptr": "*fp32", "out_ptr": "*fp32",
                    "n_elements": "i32", "BLOCK_SIZE": "constexpr"},
        constexprs={"BLOCK_SIZE": block_size},
    )
    opts = {"target_features": features} if features else {}
    return triton.compile(src, target=GPUTarget("cpu", "riscv64", 0), options=opts)



_MATH_OPS = [
    (tl.sin, np.sin, "Sleef_sinfx_u10rvvm1"),
    (tl.cos, np.cos, "Sleef_cosfx_u10rvvm1"),
    (tl.exp, np.exp, "Sleef_expfx_u10rvvm1"),
    (tl.log, np.log, "Sleef_logfx_u10rvvm1"),
]


@pytest.mark.skipif(not _has_riscv_sleef(), reason="TRITON_CPU_RISCV64_SLEEF_DIR not set")
@pytest.mark.parametrize("tl_fn,np_fn,sleef_sym", _MATH_OPS,
                         ids=["sin", "cos", "exp", "log"])
def test_rvv_math_dispatches_to_sleef_rvvm1(monkeypatch, tmp_path, tl_fn, np_fn, sleef_sym):
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl_fn,
                                     "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert sleef_sym in asm, (
        f"rv64gcv {tl_fn.__name__} must dispatch to {sleef_sym} when SLEEF available")


@pytest.mark.parametrize("tl_fn", [tl.sin, tl.cos, tl.exp, tl.log],
                         ids=["sin", "cos", "exp", "log"])
def test_rvv_math_no_sleef_without_library(monkeypatch, tmp_path, tl_fn):
    monkeypatch.delenv("TRITON_CPU_RISCV64_SLEEF_DIR", raising=False)
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl_fn,
                                     "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, (
        f"rv64gcv {tl_fn.__name__} must not dispatch to SLEEF when unavailable")


def test_baseline_math_uses_libm(monkeypatch, tmp_path):
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl.sin, None)
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, "rv64gc baseline must use libm, not SLEEF"


def test_invalid_sleef_library_falls_back_to_libm(monkeypatch, tmp_path):
    fake_dir = tmp_path / "fake-sleef"
    fake_dir.mkdir()
    (fake_dir / "libsleef.a").write_text("not a real archive")
    monkeypatch.setenv("TRITON_CPU_RISCV64_SLEEF_DIR", str(fake_dir))
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl.sin,
                                     "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, (
        "Invalid libsleef.a must not produce SLEEF symbols; must fall back to libm")


def test_wrong_arch_sleef_library_falls_back_to_libm(monkeypatch, tmp_path):
    import subprocess as _sp
    fake_dir = tmp_path / "x86-sleef"
    fake_dir.mkdir()
    obj = fake_dir / "dummy.o"
    src = fake_dir / "dummy.c"
    src.write_text(
        "void Sleef_sinfx_u10rvvm1(void){}\n"
        "void Sleef_cosfx_u10rvvm1(void){}\n"
        "void Sleef_expfx_u10rvvm1(void){}\n"
        "void Sleef_logfx_u10rvvm1(void){}\n")
    _sp.run(["gcc", "-c", str(src), "-o", str(obj)], check=True,
           capture_output=True, text=True)
    _sp.run(["ar", "rcs", str(fake_dir / "libsleef.a"), str(obj)],
           check=True, capture_output=True, text=True)
    monkeypatch.setenv("TRITON_CPU_RISCV64_SLEEF_DIR", str(fake_dir))
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl.sin,
                                     "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, (
        "x86 libsleef.a must be rejected; must fall back to libm")


def test_mixed_arch_sleef_library_falls_back_to_libm(monkeypatch, tmp_path):
    import subprocess as _sp
    mixed_dir = tmp_path / "mixed-sleef"
    mixed_dir.mkdir()
    x86_src = mixed_dir / "x86.c"
    x86_src.write_text(
        "void Sleef_sinfx_u10rvvm1(void){}\n"
        "void Sleef_cosfx_u10rvvm1(void){}\n"
        "void Sleef_expfx_u10rvvm1(void){}\n"
        "void Sleef_logfx_u10rvvm1(void){}\n")
    _sp.run(["gcc", "-c", str(x86_src), "-o", str(mixed_dir / "x86.o")],
           check=True, capture_output=True, text=True)
    rv_src = mixed_dir / "rv.c"
    rv_src.write_text("int rv_dummy(void) { return 0; }\n")
    _sp.run(["riscv64-linux-gnu-gcc", "-c", str(rv_src), "-o", str(mixed_dir / "rv.o")],
           check=True, capture_output=True, text=True)
    _sp.run(["ar", "rcs", str(mixed_dir / "libsleef.a"),
            str(mixed_dir / "x86.o"), str(mixed_dir / "rv.o")],
           check=True, capture_output=True, text=True)
    monkeypatch.setenv("TRITON_CPU_RISCV64_SLEEF_DIR", str(mixed_dir))
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl.sin,
                                     "+m,+a,+f,+d,+c,+v")
    asm = compiled.asm.get("asm", "")
    assert "Sleef_" not in asm, (
        "Mixed x86/riscv64 archive must be rejected; must fall back to libm")


def test_rv64gc_no_v_does_not_link_sleef(monkeypatch, tmp_path):
    import subprocess as _sp
    from unittest.mock import patch
    fake_dir = tmp_path / "rv-sleef"
    fake_dir.mkdir()
    rv_src = fake_dir / "stubs.c"
    rv_src.write_text(
        "void Sleef_sinfx_u10rvvm1(void){}\n"
        "void Sleef_cosfx_u10rvvm1(void){}\n"
        "void Sleef_expfx_u10rvvm1(void){}\n"
        "void Sleef_logfx_u10rvvm1(void){}\n")
    _sp.run(["riscv64-linux-gnu-gcc", "-c", str(rv_src), "-o",
            str(fake_dir / "stubs.o"), "-march=rv64gcv", "-mabi=lp64d"],
           check=True, capture_output=True, text=True)
    _sp.run(["ar", "rcs", str(fake_dir / "libsleef.a"), str(fake_dir / "stubs.o")],
           check=True, capture_output=True, text=True)
    monkeypatch.setenv("TRITON_CPU_RISCV64_SLEEF_DIR", str(fake_dir))
    from triton.backends.cpu import compiler as cpu_compiler
    base = dict(target_arch="riscv64", target_triple="riscv64-unknown-linux-gnu",
                target_cpu="generic-rv64", target_abi="lp64d")
    opts_no_v = cpu_compiler.CPUOptions(target_features="+m,+a,+f,+d,+c", **base)
    opts_with_v = cpu_compiler.CPUOptions(target_features="+m,+a,+f,+d,+c,+v", **base)
    assert not cpu_compiler._riscv_sleef_available(opts_no_v), "no-+v must return False"
    assert cpu_compiler._riscv_sleef_available(opts_with_v), "+v must return True"

    asm_src = tmp_path / "kernel.s"
    asm_src.write_text(".text\n.globl kernel\nkernel:\nret\n")
    captured_cmds = []
    real_run = _sp.run
    def _capture_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and any("gcc" in str(c) for c in cmd[:1]):
            captured_cmds.append(cmd)
            return _sp.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return real_run(cmd, *args, **kwargs)
    with patch.object(cpu_compiler.subprocess, "run", side_effect=_capture_run):
        with patch.object(cpu_compiler, "_validate_elf_machine"):
            try:
                cpu_compiler._cross_build("k", str(asm_src), str(tmp_path), opts_no_v)
            except Exception:
                pass
            cmd_no_v = captured_cmds[-1] if captured_cmds else []
            captured_cmds.clear()
            try:
                cpu_compiler._cross_build("k", str(asm_src), str(tmp_path), opts_with_v)
            except Exception:
                pass
            cmd_with_v = captured_cmds[-1] if captured_cmds else []
    assert "-lsleef" not in cmd_no_v, f"rv64gc must not link SLEEF: {cmd_no_v}"
    assert "-lsleef" in cmd_with_v, f"rv64gcv must link SLEEF: {cmd_with_v}"


def _run_math_qemu_positive(monkeypatch, tmp_path, tl_fn, np_fn, features):
    compiled = _compile_math_kernel(monkeypatch, tmp_path, tl_fn, features)
    lo, hi = (0.1, 5.0) if tl_fn is tl.log else (-2.0, 2.0)
    feat_str = features or "+m,+a,+f,+d,+c"
    runner = QemuRunner(target_features=feat_str)
    rng = np.random.default_rng(42)
    x = rng.uniform(lo, hi, 128).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = os.path.join(tmpdir, "kernel.so")
        Path(so_path).write_bytes(compiled.asm["so"])
        driver_bin = runner._compile_driver(_UNARY_MATH_DRIVER, tmpdir)
        inp = os.path.join(tmpdir, "in.bin")
        outp = os.path.join(tmpdir, "out.bin")
        with open(inp, "wb") as f:
            f.write(x.tobytes())
        runner._run_qemu(driver_bin,
                         [so_path, compiled.metadata.name, inp, outp, "128", "32"],
                         tmpdir)
        result = np.fromfile(outp, dtype=np.float32)
    np.testing.assert_allclose(result, np_fn(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tl_fn,np_fn,sleef_sym", _MATH_OPS,
                         ids=["sin", "cos", "exp", "log"])
def test_rvv_math_qemu_correctness(monkeypatch, tmp_path, tl_fn, np_fn, sleef_sym):
    _run_math_qemu_positive(monkeypatch, tmp_path, tl_fn, np_fn, "+m,+a,+f,+d,+c,+v")

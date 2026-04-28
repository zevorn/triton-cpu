"""
qemu-riscv64 execution utility for cross-compiled Triton CPU kernels.

Generates a minimal C test driver, cross-compiles it for riscv64,
and executes it under qemu-riscv64 user-mode emulation.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _find_cross_compiler(target_arch="riscv64"):
    env_var = f"TRITON_CPU_{target_arch.upper()}_CC"
    cc = os.environ.get(env_var)
    if cc:
        return cc
    for c in [f"{target_arch}-linux-gnu-gcc", f"{target_arch}-unknown-linux-gnu-gcc"]:
        if shutil.which(c):
            return c
    raise RuntimeError(f"No cross compiler for {target_arch}. Set {env_var}.")


def _find_qemu(target_arch="riscv64"):
    env_var = f"TRITON_CPU_{target_arch.upper()}_QEMU"
    qemu = os.environ.get(env_var)
    if qemu:
        return qemu
    qemu = shutil.which(f"qemu-{target_arch}")
    if qemu:
        return qemu
    raise RuntimeError(f"qemu-{target_arch} not found. Set {env_var}.")


_VECTOR_ADD_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <kernel.so> <kernel_name> <input_file> <output_file> <n> <block_size> <base_offset_bytes>\n", argv[0]);
        return 1;
    }
    const char *so_path = argv[1];
    const char *kernel_name = argv[2];
    const char *input_file = argv[3];
    const char *output_file = argv[4];
    int n = atoi(argv[5]);
    int block_size = atoi(argv[6]);
    int base_offset_bytes = atoi(argv[7]);
    if (n < 0 || block_size <= 0 || base_offset_bytes < 0) {
        fprintf(stderr, "invalid n/block_size/base_offset_bytes\n");
        return 1;
    }

    void *lib = dlopen(so_path, RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    /* Kernel signature: void kernel(float *x, float *y, float *out,
                                     uint32_t pid0, uint32_t pid1, uint32_t pid2,
                                     uint32_t gridX, uint32_t gridY, uint32_t gridZ) */
    typedef void (*kernel_fn_t)(float*, float*, float*, int,
                                unsigned, unsigned, unsigned,
                                unsigned, unsigned, unsigned);
    kernel_fn_t kernel = (kernel_fn_t)dlsym(lib, kernel_name);
    if (!kernel) {
        fprintf(stderr, "dlsym(%s) failed: %s\n", kernel_name, dlerror());
        dlclose(lib);
        return 1;
    }

    FILE *fin = fopen(input_file, "rb");
    if (!fin) { perror("fopen input"); return 1; }

    size_t elems = (size_t)n;
    size_t bytes = elems * sizeof(float);
    size_t alloc_bytes = bytes + (size_t)base_offset_bytes + 16;
    if (alloc_bytes == 0) alloc_bytes = 1;
    unsigned char *x_raw = (unsigned char*)malloc(alloc_bytes);
    unsigned char *y_raw = (unsigned char*)malloc(alloc_bytes);
    unsigned char *out_raw = (unsigned char*)calloc(alloc_bytes, 1);
    if (!x_raw || !y_raw || !out_raw) {
        fprintf(stderr, "allocation failed\n");
        fclose(fin);
        dlclose(lib);
        free(x_raw); free(y_raw); free(out_raw);
        return 1;
    }
    float *x = (float*)(x_raw + base_offset_bytes);
    float *y = (float*)(y_raw + base_offset_bytes);
    float *out = (float*)(out_raw + base_offset_bytes);
    if (fread(x, sizeof(float), elems, fin) != elems) {
        fprintf(stderr, "short read for x\n");
        fclose(fin);
        dlclose(lib);
        free(x_raw); free(y_raw); free(out_raw);
        return 1;
    }
    if (fread(y, sizeof(float), elems, fin) != elems) {
        fprintf(stderr, "short read for y\n");
        fclose(fin);
        dlclose(lib);
        free(x_raw); free(y_raw); free(out_raw);
        return 1;
    }
    fclose(fin);

    unsigned gridX = (unsigned)((n + block_size - 1) / block_size);
    for (unsigned pid = 0; pid < gridX; pid++) {
        kernel(x, y, out, n, pid, 0, 0, gridX, 1, 1);
    }

    FILE *fout = fopen(output_file, "wb");
    if (!fout) { perror("fopen output"); return 1; }
    if (fwrite(out, sizeof(float), elems, fout) != elems) {
        fprintf(stderr, "short write for output\n");
        fclose(fout);
        dlclose(lib);
        free(x_raw); free(y_raw); free(out_raw);
        return 1;
    }
    fclose(fout);

    free(x_raw); free(y_raw); free(out_raw);
    dlclose(lib);
    return 0;
}
"""


_VECTOR_ADD_OMP_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>
#include <omp.h>

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <kernel.so> <name> <in> <out> <n> <bs> [threads]\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[5]);
    int bs = atoi(argv[6]);
    int num_threads = (argc > 7) ? atoi(argv[7]) : 4;

    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }

    typedef void (*fn_t)(float*, float*, float*, int,
                         unsigned, unsigned, unsigned,
                         unsigned, unsigned, unsigned);
    fn_t kernel = (fn_t)dlsym(lib, argv[2]);
    if (!kernel) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    FILE *fin = fopen(argv[3], "rb");
    float *x = (float*)malloc(n * sizeof(float));
    float *y = (float*)malloc(n * sizeof(float));
    float *out = (float*)calloc(n, sizeof(float));
    fread(x, sizeof(float), n, fin);
    fread(y, sizeof(float), n, fin);
    fclose(fin);

    unsigned gridX = (unsigned)((n + bs - 1) / bs);
    omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(static)
    for (unsigned pid = 0; pid < gridX; pid++) {
        kernel(x, y, out, n, pid, 0, 0, gridX, 1, 1);
    }

    fprintf(stderr, "omp_threads=%d gridX=%u\n", num_threads, gridX);

    FILE *fout = fopen(argv[4], "wb");
    fwrite(out, sizeof(float), n, fout);
    fclose(fout);
    free(x); free(y); free(out); dlclose(lib);
    return 0;
}
"""


class QemuRunner:

    def __init__(self, target_arch="riscv64", target_abi="lp64d",
                 target_features="+m,+a,+f,+d,+c"):
        self.target_arch = target_arch
        self.target_abi = target_abi
        self.target_features = target_features
        self.cc = _find_cross_compiler(target_arch)
        self.qemu = _find_qemu(target_arch)
        self.sysroot = os.environ.get(
            f"TRITON_CPU_{target_arch.upper()}_SYSROOT", "")

    def _derive_march(self):
        from triton.backends.cpu.compiler import _riscv_features_to_march
        return _riscv_features_to_march(self.target_features)

    def _needs_cpu_max(self):
        from triton.backends.cpu.compiler import _target_feature_set
        feature_set = _target_feature_set(self.target_features)
        return "v" in feature_set

    def _compile_driver(self, driver_src, tmpdir, extra_flags=None):
        src_path = os.path.join(tmpdir, "driver.c")
        bin_path = os.path.join(tmpdir, "driver")
        Path(src_path).write_text(driver_src)
        march = self._derive_march()
        cmd = [self.cc, src_path, "-o", bin_path,
               f"-march={march}", f"-mabi={self.target_abi}",
               "-ldl", "-lm", "-O2"]
        if extra_flags:
            cmd.extend(extra_flags)
        if self.sysroot:
            cmd.append(f"--sysroot={self.sysroot}")
        ret = subprocess.run(cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            raise RuntimeError(f"Driver compilation failed:\n{ret.stderr}")
        return bin_path

    def _run_qemu(self, binary, args, tmpdir):
        qemu_cmd = [self.qemu]
        if self._needs_cpu_max():
            qemu_cmd += ["-cpu", "max"]
        lib_paths = []
        if self.sysroot:
            lib_paths.append(os.path.join(self.sysroot, "lib"))
            lib_paths.append(os.path.join(self.sysroot, "usr", "lib"))
        lib_paths.append(tmpdir)
        runtime_dir = os.environ.get(
            f"TRITON_CPU_{self.target_arch.upper()}_RUNTIME_DIR", "")
        if runtime_dir:
            lib_paths.append(runtime_dir)
        if lib_paths:
            qemu_cmd += ["-L", self.sysroot or "/usr/riscv64-linux-gnu"]
            qemu_cmd += ["-E", f"LD_LIBRARY_PATH={':'.join(lib_paths)}"]
        qemu_cmd += [binary] + args
        ret = subprocess.run(qemu_cmd, capture_output=True, text=True,
                             timeout=60)
        if ret.returncode != 0:
            raise RuntimeError(
                f"qemu execution failed (exit {ret.returncode}):\n"
                f"cmd: {' '.join(qemu_cmd)}\n"
                f"stderr: {ret.stderr}")
        return ret

    def run_vector_add(self, kernel_so_bytes, kernel_name, n=1024,
                       block_size=1024, base_offset_bytes=0):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)

            driver_bin = self._compile_driver(_VECTOR_ADD_DRIVER, tmpdir)

            rng = np.random.default_rng(0)
            x = rng.standard_normal(n).astype(np.float32)
            y = rng.standard_normal(n).astype(np.float32)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(x.tobytes())
                f.write(y.tobytes())

            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(n), str(block_size), str(base_offset_bytes)],
                           tmpdir)

            with open(output_path, "rb") as f:
                out = np.frombuffer(f.read(), dtype=np.float32)

            expected = x + y
            return out, expected

    def run_vector_add_omp(self, kernel_so_bytes, kernel_name, n=4096,
                           block_size=32, num_threads=4):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)

            driver_bin = self._compile_driver(
                _VECTOR_ADD_OMP_DRIVER, tmpdir, extra_flags=["-fopenmp"])

            rng = np.random.default_rng(42)
            x = rng.standard_normal(n).astype(np.float32)
            y = rng.standard_normal(n).astype(np.float32)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(x.tobytes())
                f.write(y.tobytes())

            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(n), str(block_size), str(num_threads)],
                           tmpdir)

            with open(output_path, "rb") as f:
                out = np.frombuffer(f.read(), dtype=np.float32)

            expected = x + y
            return out, expected

    def run_typed_vector_add(self, kernel_so_bytes, kernel_name, dtype,
                              n=128, block_size=32):
        import numpy as np
        import struct as _struct

        _BF16_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 7) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(void*, void*, void*, int, int, int, int, int, int, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    int n = atoi(argv[5]); int block_size = atoi(argv[6]);
    FILE *fin = fopen(argv[3], "rb");
    uint16_t *x = (uint16_t*)malloc(n*2), *y = (uint16_t*)malloc(n*2), *out = (uint16_t*)calloc(n,2);
    fread(x, 2, n, fin); fread(y, 2, n, fin); fclose(fin);
    int gridX = (n + block_size - 1) / block_size;
    for (int pid = 0; pid < gridX; pid++) fn(x, y, out, n, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb"); fwrite(out, 2, n, fout); fclose(fout);
    free(x); free(y); free(out); dlclose(lib); return 0;
}
"""
        _FP16_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 7) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(void*, void*, void*, int, int, int, int, int, int, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    int n = atoi(argv[5]); int block_size = atoi(argv[6]);
    FILE *fin = fopen(argv[3], "rb");
    _Float16 *x = (_Float16*)malloc(n*2), *y = (_Float16*)malloc(n*2), *out = (_Float16*)calloc(n,2);
    fread(x, 2, n, fin); fread(y, 2, n, fin); fclose(fin);
    int gridX = (n + block_size - 1) / block_size;
    for (int pid = 0; pid < gridX; pid++) fn(x, y, out, n, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb"); fwrite(out, 2, n, fout); fclose(fout);
    free(x); free(y); free(out); dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)

            driver_c = _BF16_DRIVER if dtype == "bf16" else _FP16_DRIVER
            driver_bin = self._compile_driver(driver_c, tmpdir)

            rng = np.random.default_rng(42)
            if dtype == "bf16":
                x_f32 = rng.standard_normal(n).astype(np.float32)
                y_f32 = rng.standard_normal(n).astype(np.float32)
                u32_x = x_f32.view(np.uint32)
                u32_y = y_f32.view(np.uint32)
                x_bits = ((u32_x + np.uint32(0x7FFF) + ((u32_x >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
                y_bits = ((u32_y + np.uint32(0x7FFF) + ((u32_y >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
                input_data = x_bits.tobytes() + y_bits.tobytes()
                out_dtype = np.uint16
            else:
                x = rng.standard_normal(n).astype(np.float16)
                y = rng.standard_normal(n).astype(np.float16)
                input_data = x.tobytes() + y.tobytes()
                out_dtype = np.float16

            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(input_data)

            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(n), str(block_size)], tmpdir)

            result = np.fromfile(output_path, dtype=out_dtype)

            if dtype == "bf16":
                result_f32 = (result.astype(np.uint32) << 16).view(np.float32)
                x_f32_r = (x_bits.astype(np.uint32) << 16).view(np.float32)
                y_f32_r = (y_bits.astype(np.uint32) << 16).view(np.float32)
                expected = x_f32_r + y_f32_r
                return result_f32, expected
            else:
                expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
                return result, expected

    def run_matmul(self, kernel_so_bytes, kernel_name, M, N, K,
                    block_m=16, block_n=16):
        import numpy as np
        import struct as _struct

        _MATMUL_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, float*, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    int header[3]; fread(header, sizeof(int), 3, fin);
    int M = header[0], N = header[1], K = header[2];
    float *a = (float*)malloc(M*K*sizeof(float));
    float *b = (float*)malloc(K*N*sizeof(float));
    float *c = (float*)calloc(M*N, sizeof(float));
    fread(a, sizeof(float), M*K, fin); fread(b, sizeof(float), K*N, fin); fclose(fin);
    int BLOCK_M = 16, BLOCK_N = 16;
    int gridX = (M+BLOCK_M-1)/BLOCK_M, gridY = (N+BLOCK_N-1)/BLOCK_N;
    for (int pn = 0; pn < gridY; pn++)
        for (int pm = 0; pm < gridX; pm++)
            fn(a, b, c, M, N, K, K, 1, N, 1, N, 1, pm, pn, 0, gridX, gridY, 1);
    FILE *fout = fopen(argv[4], "wb"); fwrite(c, sizeof(float), M*N, fout); fclose(fout);
    free(a); free(b); free(c); dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)

            driver_bin = self._compile_driver(_MATMUL_DRIVER, tmpdir)

            rng = np.random.default_rng(42)
            a = rng.standard_normal((M, K)).astype(np.float32)
            b = rng.standard_normal((K, N)).astype(np.float32)

            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(_struct.pack("iii", M, N, K))
                f.write(a.tobytes())
                f.write(b.tobytes())

            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path],
                           tmpdir)

            result = np.fromfile(output_path, dtype=np.float32).reshape(M, N)
            expected = a @ b
            return result, expected

    @staticmethod
    def _prepare_softmax_input(input_data, n_rows, n_cols):
        import numpy as np
        if input_data is not None:
            x = np.asarray(input_data, dtype=np.float32)
            assert x.shape == (n_rows, n_cols)
        else:
            rng = np.random.default_rng(42)
            x = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
        return x

    @staticmethod
    def _compute_expected_softmax(x, n_cols):
        import numpy as np
        from scipy.special import softmax as scipy_softmax
        all_neg_inf_rows = np.all(np.isneginf(x), axis=1)
        expected = np.empty_like(x, dtype=np.float32)
        normal_rows = ~all_neg_inf_rows
        if np.any(normal_rows):
            expected[normal_rows] = scipy_softmax(x[normal_rows], axis=1)
        if np.any(all_neg_inf_rows):
            expected[all_neg_inf_rows] = 1.0 / n_cols
        return expected

    @staticmethod
    def _compute_expected_layernorm(x, w, b, eps):
        import numpy as np
        M = x.shape[0]
        exp_mean = x.mean(axis=1).astype(np.float32)
        exp_var = x.var(axis=1).astype(np.float32)
        exp_rstd = (1.0 / np.sqrt(exp_var + eps)).astype(np.float32)
        exp_y = ((x - exp_mean[:, None]) * exp_rstd[:, None] * w + b).astype(np.float32)
        return exp_y, exp_mean, exp_rstd

    @staticmethod
    def _unpack_layernorm_output(data, M, N):
        out_y = data[:M * N].reshape(M, N)
        out_mean = data[M * N:M * N + M]
        out_rstd = data[M * N + M:M * N + 2 * M]
        return out_y, out_mean, out_rstd

    def run_softmax(self, kernel_so_bytes, kernel_name, n_rows=4,
                    n_cols=128, block_size=128, input_data=None):
        import numpy as np
        _SOFTMAX_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "Usage: %s <so> <name> <in> <out> <rows> <cols>\n", argv[0]); return 1; }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, int, int, int,
                         unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym(%s): %s\n", argv[2], dlerror()); return 1; }
    int n_rows = atoi(argv[5]), n_cols = atoi(argv[6]);
    if (n_rows <= 0 || n_cols <= 0) { fprintf(stderr, "invalid dims: %d x %d\n", n_rows, n_cols); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    if (!fin) { perror("fopen input"); return 1; }
    float *input = (float*)malloc(n_rows * n_cols * sizeof(float));
    float *output = (float*)calloc(n_rows * n_cols, sizeof(float));
    if (!input || !output) { fprintf(stderr, "malloc failed\n"); return 1; }
    fread(input, sizeof(float), n_rows * n_cols, fin); fclose(fin);
    unsigned gridX = (unsigned)n_rows;
    for (unsigned pid = 0; pid < gridX; pid++)
        fn(output, input, n_cols, n_cols, n_cols, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb");
    if (!fout) { perror("fopen output"); return 1; }
    fwrite(output, sizeof(float), n_rows * n_cols, fout); fclose(fout);
    free(input); free(output); dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)
            driver_bin = self._compile_driver(_SOFTMAX_DRIVER, tmpdir)
            x = self._prepare_softmax_input(input_data, n_rows, n_cols)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            x.tofile(input_path)
            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(n_rows), str(n_cols)],
                           tmpdir)
            out = np.fromfile(output_path, dtype=np.float32).reshape(n_rows, n_cols)
            return out, self._compute_expected_softmax(x, n_cols)

    def run_softmax_omp(self, kernel_so_bytes, kernel_name, n_rows=64,
                        n_cols=128, block_size=128, num_threads=4,
                        input_data=None):
        import numpy as np
        _SOFTMAX_OMP_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <omp.h>
int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "Usage: %s <so> <name> <in> <out> <rows> <cols> <threads>\n", argv[0]); return 1; }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, int, int, int,
                         unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym(%s): %s\n", argv[2], dlerror()); return 1; }
    int n_rows = atoi(argv[5]), n_cols = atoi(argv[6]);
    int num_threads = atoi(argv[7]);
    if (n_rows <= 0 || n_cols <= 0 || num_threads <= 0) { fprintf(stderr, "invalid args\n"); return 1; }
    float *input = (float*)malloc(n_rows * n_cols * sizeof(float));
    float *output = (float*)calloc(n_rows * n_cols, sizeof(float));
    if (!input || !output) { fprintf(stderr, "malloc failed\n"); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    if (!fin) { perror("fopen input"); return 1; }
    fread(input, sizeof(float), n_rows * n_cols, fin); fclose(fin);
    unsigned gridX = (unsigned)n_rows;
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (unsigned pid = 0; pid < gridX; pid++)
        fn(output, input, n_cols, n_cols, n_cols, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb");
    if (!fout) { perror("fopen output"); return 1; }
    fwrite(output, sizeof(float), n_rows * n_cols, fout); fclose(fout);
    free(input); free(output); dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)
            driver_bin = self._compile_driver(
                _SOFTMAX_OMP_DRIVER, tmpdir, extra_flags=["-fopenmp"])
            x = self._prepare_softmax_input(input_data, n_rows, n_cols)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            x.tofile(input_path)
            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(n_rows), str(n_cols), str(num_threads)],
                           tmpdir)
            out = np.fromfile(output_path, dtype=np.float32).reshape(n_rows, n_cols)
            return out, self._compute_expected_softmax(x, n_cols)

    def run_layernorm_fwd(self, kernel_so_bytes, kernel_name, M=4,
                          N=128, eps=1e-5, block_size=128):
        import numpy as np
        _LAYERNORM_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "Usage: %s <so> <name> <in> <out> <M> <N>\n", argv[0]); return 1; }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, float*, float*, float*, float*,
                         int, int,
                         unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym(%s): %s\n", argv[2], dlerror()); return 1; }
    int M = atoi(argv[5]), N = atoi(argv[6]);
    if (M <= 0 || N <= 0) { fprintf(stderr, "invalid dims: M=%d N=%d\n", M, N); return 1; }
    float *X = (float*)malloc(M*N*sizeof(float));
    float *Y = (float*)calloc(M*N, sizeof(float));
    float *W = (float*)malloc(N*sizeof(float));
    float *B = (float*)malloc(N*sizeof(float));
    float *Mean = (float*)calloc(M, sizeof(float));
    float *Rstd = (float*)calloc(M, sizeof(float));
    if (!X||!Y||!W||!B||!Mean||!Rstd) { fprintf(stderr, "malloc failed\n"); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    if (!fin) { perror("fopen input"); return 1; }
    if (fread(X, sizeof(float), M*N, fin) != (size_t)(M*N)) { fprintf(stderr, "short read X\n"); fclose(fin); return 1; }
    if (fread(W, sizeof(float), N, fin) != (size_t)N) { fprintf(stderr, "short read W\n"); fclose(fin); return 1; }
    if (fread(B, sizeof(float), N, fin) != (size_t)N) { fprintf(stderr, "short read B\n"); fclose(fin); return 1; }
    fclose(fin);
    unsigned gridX = (unsigned)M;
    for (unsigned pid = 0; pid < gridX; pid++)
        fn(X, Y, W, B, Mean, Rstd, N, N, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb");
    if (!fout) { perror("fopen output"); return 1; }
    if (fwrite(Y, sizeof(float), M*N, fout) != (size_t)(M*N)) { fprintf(stderr, "short write Y\n"); fclose(fout); return 1; }
    if (fwrite(Mean, sizeof(float), M, fout) != (size_t)M) { fprintf(stderr, "short write Mean\n"); fclose(fout); return 1; }
    if (fwrite(Rstd, sizeof(float), M, fout) != (size_t)M) { fprintf(stderr, "short write Rstd\n"); fclose(fout); return 1; }
    fclose(fout);
    free(X); free(Y); free(W); free(B); free(Mean); free(Rstd);
    dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)
            driver_bin = self._compile_driver(_LAYERNORM_DRIVER, tmpdir)
            rng = np.random.default_rng(42)
            x = rng.standard_normal((M, N)).astype(np.float32)
            w = rng.standard_normal(N).astype(np.float32)
            b = rng.standard_normal(N).astype(np.float32)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(x.tobytes())
                f.write(w.tobytes())
                f.write(b.tobytes())
            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(M), str(N)],
                           tmpdir)
            data = np.fromfile(output_path, dtype=np.float32)
            out_y, out_mean, out_rstd = self._unpack_layernorm_output(data, M, N)
            exp_y, exp_mean, exp_rstd = self._compute_expected_layernorm(x, w, b, eps)
            return out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd

    def run_layernorm_fwd_omp(self, kernel_so_bytes, kernel_name, M=32,
                               N=128, eps=1e-5, block_size=128, num_threads=4):
        import numpy as np
        _LAYERNORM_OMP_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <omp.h>
int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "Usage: %s <so> <name> <in> <out> <M> <N> <threads>\n", argv[0]); return 1; }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    typedef void (*fn_t)(float*, float*, float*, float*, float*, float*,
                         int, int,
                         unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    fn_t fn = (fn_t)dlsym(lib, argv[2]);
    if (!fn) { fprintf(stderr, "dlsym(%s): %s\n", argv[2], dlerror()); return 1; }
    int M = atoi(argv[5]), N = atoi(argv[6]);
    int num_threads = atoi(argv[7]);
    if (M <= 0 || N <= 0 || num_threads <= 0) { fprintf(stderr, "invalid args\n"); return 1; }
    float *X = (float*)malloc(M*N*sizeof(float));
    float *Y = (float*)calloc(M*N, sizeof(float));
    float *W = (float*)malloc(N*sizeof(float));
    float *B = (float*)malloc(N*sizeof(float));
    float *Mean = (float*)calloc(M, sizeof(float));
    float *Rstd = (float*)calloc(M, sizeof(float));
    if (!X||!Y||!W||!B||!Mean||!Rstd) { fprintf(stderr, "malloc failed\n"); return 1; }
    FILE *fin = fopen(argv[3], "rb");
    if (!fin) { perror("fopen input"); return 1; }
    fread(X, sizeof(float), M*N, fin);
    fread(W, sizeof(float), N, fin);
    fread(B, sizeof(float), N, fin);
    fclose(fin);
    unsigned gridX = (unsigned)M;
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)
    for (unsigned pid = 0; pid < gridX; pid++)
        fn(X, Y, W, B, Mean, Rstd, N, N, pid, 0, 0, gridX, 1, 1);
    FILE *fout = fopen(argv[4], "wb");
    if (!fout) { perror("fopen output"); return 1; }
    fwrite(Y, sizeof(float), M*N, fout);
    fwrite(Mean, sizeof(float), M, fout);
    fwrite(Rstd, sizeof(float), M, fout);
    fclose(fout);
    free(X); free(Y); free(W); free(B); free(Mean); free(Rstd);
    dlclose(lib); return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(so_path).write_bytes(kernel_so_bytes)
            driver_bin = self._compile_driver(
                _LAYERNORM_OMP_DRIVER, tmpdir, extra_flags=["-fopenmp"])
            rng = np.random.default_rng(42)
            x = rng.standard_normal((M, N)).astype(np.float32)
            w = rng.standard_normal(N).astype(np.float32)
            b = rng.standard_normal(N).astype(np.float32)
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(x.tobytes())
                f.write(w.tobytes())
                f.write(b.tobytes())
            self._run_qemu(driver_bin,
                           [so_path, kernel_name, input_path, output_path,
                            str(M), str(N), str(num_threads)],
                           tmpdir)
            data = np.fromfile(output_path, dtype=np.float32)
            out_y, out_mean, out_rstd = self._unpack_layernorm_output(data, M, N)
            exp_y, exp_mean, exp_rstd = self._compute_expected_layernorm(x, w, b, eps)
            return out_y, out_mean, out_rstd, exp_y, exp_mean, exp_rstd

    def run_mlp(self, matmul1_so_bytes, matmul1_name,
                gelu_so_bytes, gelu_name,
                matmul2_so_bytes, matmul2_name,
                M=16, K=64, H=128, N=64, block_m=16, block_n=16, block_k=16,
                gelu_block=128,
                x_shape=None, w1_shape=None, w2_shape=None):
        import numpy as np
        _MLP_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <dlfcn.h>
int main(int argc, char **argv) {
    if (argc < 17) { fprintf(stderr, "Usage: %s mm1.so mm1_name gelu.so gelu_name mm2.so mm2_name in out M K H N BM BN BK GB\n", argv[0]); return 1; }
    int M = atoi(argv[9]), K = atoi(argv[10]), H = atoi(argv[11]), N = atoi(argv[12]);
    int BM = atoi(argv[13]), BN = atoi(argv[14]), BK = atoi(argv[15]);
    int GB = atoi(argv[16]);
    if (M<=0||K<=0||H<=0||N<=0||BM<=0||BN<=0||BK<=0||GB<=0) { fprintf(stderr, "invalid dims\n"); return 1; }

    int rc = 1;
    void *mm1_lib = NULL, *gelu_lib = NULL, *mm2_lib = NULL;
    FILE *fin = NULL, *fout = NULL;
    float *X = NULL, *W1 = NULL, *W2 = NULL;
    float *hidden = NULL, *activated = NULL, *output = NULL;

    typedef void (*mm_fn_t)(float*, float*, float*, int, int, int, int, int, int, int, int, int,
                            unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    typedef void (*gelu_fn_t)(float*, float*, int,
                              unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);
    mm_fn_t mm1_fn = NULL, mm2_fn = NULL;
    gelu_fn_t gelu_fn = NULL;

    mm1_lib = dlopen(argv[1], RTLD_NOW);
    if (!mm1_lib) { fprintf(stderr, "dlopen mm1: %s\n", dlerror()); goto cleanup; }
    mm1_fn = (mm_fn_t)dlsym(mm1_lib, argv[2]);
    if (!mm1_fn) { fprintf(stderr, "dlsym mm1(%s): %s\n", argv[2], dlerror()); goto cleanup; }

    gelu_lib = dlopen(argv[3], RTLD_NOW);
    if (!gelu_lib) { fprintf(stderr, "dlopen gelu: %s\n", dlerror()); goto cleanup; }
    gelu_fn = (gelu_fn_t)dlsym(gelu_lib, argv[4]);
    if (!gelu_fn) { fprintf(stderr, "dlsym gelu(%s): %s\n", argv[4], dlerror()); goto cleanup; }

    mm2_lib = dlopen(argv[5], RTLD_NOW);
    if (!mm2_lib) { fprintf(stderr, "dlopen mm2: %s\n", dlerror()); goto cleanup; }
    mm2_fn = (mm_fn_t)dlsym(mm2_lib, argv[6]);
    if (!mm2_fn) { fprintf(stderr, "dlsym mm2(%s): %s\n", argv[6], dlerror()); goto cleanup; }

    fin = fopen(argv[7], "rb");
    if (!fin) { perror("fopen input"); goto cleanup; }
    int hdr[6];
    if (fread(hdr, sizeof(int), 6, fin) != 6) { fprintf(stderr, "short read header\n"); goto cleanup; }
    int xm=hdr[0], xk=hdr[1], w1k=hdr[2], w1h=hdr[3], w2h=hdr[4], w2n=hdr[5];
    if (xm!=M||xk!=K||w1k!=K||w1h!=H||w2h!=H||w2n!=N) {
        fprintf(stderr, "dimension mismatch: header (%d,%d,%d,%d,%d,%d) vs args (%d,%d,%d,%d)\n",
                xm,xk,w1k,w1h,w2h,w2n, M,K,H,N); goto cleanup;
    }
    if (xk!=w1k||w1h!=w2h) {
        fprintf(stderr, "dimension mismatch: chain x_k=%d!=w1_k=%d or w1_h=%d!=w2_h=%d\n",
                xk,w1k,w1h,w2h); goto cleanup;
    }
    X = (float*)malloc(M*K*4); W1 = (float*)malloc(K*H*4); W2 = (float*)malloc(H*N*4);
    if (!X||!W1||!W2) { fprintf(stderr, "malloc failed\n"); goto cleanup; }
    if (fread(X,4,M*K,fin)!=(size_t)(M*K)) { fprintf(stderr, "short read X\n"); goto cleanup; }
    if (fread(W1,4,K*H,fin)!=(size_t)(K*H)) { fprintf(stderr, "short read W1\n"); goto cleanup; }
    if (fread(W2,4,H*N,fin)!=(size_t)(H*N)) { fprintf(stderr, "short read W2\n"); goto cleanup; }
    fclose(fin); fin = NULL;

    hidden = (float*)calloc(M*H, 4);
    activated = (float*)calloc(M*H, 4);
    output = (float*)calloc(M*N, 4);
    if (!hidden||!activated||!output) { fprintf(stderr, "calloc failed\n"); goto cleanup; }

    { int gX1 = (M+BM-1)/BM, gY1 = (H+BN-1)/BN;
    for (int pn = 0; pn < gY1; pn++)
        for (int pm = 0; pm < gX1; pm++)
            mm1_fn(X, W1, hidden, M, H, K, K, 1, H, 1, H, 1, pm, pn, 0, gX1, gY1, 1); }

    { int total = M * H;
    int gelu_grid = (total + GB - 1) / GB;
    for (int pid = 0; pid < gelu_grid; pid++)
        gelu_fn(hidden, activated, total, pid, 0, 0, gelu_grid, 1, 1); }

    { int gX2 = (M+BM-1)/BM, gY2 = (N+BN-1)/BN;
    for (int pn = 0; pn < gY2; pn++)
        for (int pm = 0; pm < gX2; pm++)
            mm2_fn(activated, W2, output, M, N, H, H, 1, N, 1, N, 1, pm, pn, 0, gX2, gY2, 1); }

    fout = fopen(argv[8], "wb");
    if (!fout) { perror("fopen output"); goto cleanup; }
    if (fwrite(output,4,M*N,fout)!=(size_t)(M*N)) { fprintf(stderr, "short write output\n"); goto cleanup; }
    rc = 0;

cleanup:
    if (fin) fclose(fin);
    if (fout) fclose(fout);
    free(X); free(W1); free(W2);
    free(hidden); free(activated); free(output);
    if (mm1_lib) dlclose(mm1_lib);
    if (gelu_lib) dlclose(gelu_lib);
    if (mm2_lib) dlclose(mm2_lib);
    return rc;
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mm1_so = os.path.join(tmpdir, "matmul1.so")
            gelu_so = os.path.join(tmpdir, "gelu.so")
            mm2_so = os.path.join(tmpdir, "matmul2.so")
            Path(mm1_so).write_bytes(matmul1_so_bytes)
            Path(gelu_so).write_bytes(gelu_so_bytes)
            Path(mm2_so).write_bytes(matmul2_so_bytes)
            driver_bin = self._compile_driver(_MLP_DRIVER, tmpdir)
            rng = np.random.default_rng(42)
            xs = x_shape or (M, K)
            w1s = w1_shape or (K, H)
            w2s = w2_shape or (H, N)
            x = rng.standard_normal(xs).astype(np.float32) * 0.1
            w1 = rng.standard_normal(w1s).astype(np.float32) * 0.1
            w2 = rng.standard_normal(w2s).astype(np.float32) * 0.1
            import struct
            hdr = struct.pack("6i", xs[0], xs[1], w1s[0], w1s[1], w2s[0], w2s[1])
            input_path = os.path.join(tmpdir, "input.bin")
            output_path = os.path.join(tmpdir, "output.bin")
            with open(input_path, "wb") as f:
                f.write(hdr)
                f.write(x.tobytes())
                f.write(w1.tobytes())
                f.write(w2.tobytes())
            self._run_qemu(driver_bin,
                           [mm1_so, matmul1_name, gelu_so, gelu_name,
                            mm2_so, matmul2_name,
                            input_path, output_path,
                            str(M), str(K), str(H), str(N),
                            str(block_m), str(block_n), str(block_k),
                            str(gelu_block)],
                           tmpdir)
            out = np.fromfile(output_path, dtype=np.float32).reshape(M, N)
            def numpy_gelu(x):
                return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
            hidden = x @ w1
            activated = numpy_gelu(hidden)
            expected = activated @ w2
            return out, expected

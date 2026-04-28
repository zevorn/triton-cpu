# RISC-V Target Features to GCC -march Mapping

## Overview

`_riscv_features_to_march()` in `compiler.py` converts a Triton target feature
string (e.g., `+m,+a,+f,+d,+c,+v`) into a GCC `-march` string (e.g., `rv64gcv`).

## Single-Letter Extension Folding

The baseline `+m,+a,+f,+d,+c` maps to `rv64gc` ("G" shorthand plus "C" compressed
instructions). When `+v` is present, it is directly appended:

| Features | -march |
|------|--------|
| `+m,+a,+f,+d,+c` | `rv64gc` |
| `+m,+a,+f,+d,+c,+v` | `rv64gcv` |

Only these single-letter extensions are processed. All baseline features
(`m`, `a`, `f`, `d`, `c`) are required; missing any one of them will cause
a hard error.

## Multi-Letter Extension Ordering

Multi-letter extensions are appended after the base architecture separated by
underscores, sorted in the fixed canonical order defined by
`_RISCV_GCC_EXTENSION_ORDER`:

```
("zfh", "zfbfmin", "zvfh", "zvfhmin")
```

Examples:

| Features | -march |
|------|--------|
| `+m,+a,+f,+d,+c,+zfbfmin` | `rv64gc_zfbfmin` |
| `+m,+a,+f,+d,+c,+zfh` | `rv64gc_zfh` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin` | `rv64gcv_zfh_zfbfmin` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin,+zvfh,+zvfhmin` | `rv64gcv_zfh_zfbfmin_zvfh_zvfhmin` |

The ordering follows the RISC-V ISA specification convention where extensions
are sorted alphabetically within their category.

## Extension Dependencies

`_RISCV_EXTENSION_DEPS` enforces required dependencies:

| Extension | Dependencies |
|------|------|
| `zvfh` | `v`, `zfh` |
| `zvfhmin` | `v` |

Requesting `+zvfh` without `+v` or `+zfh` triggers a hard error.

## Unknown Feature Fallback

When the target features contain unrecognized extensions (e.g., `+zzzz`):

1. `_validate_riscv_features()` emits a Python warning listing the unknown features.
2. `_riscv_features_to_march()` returns `rv64gc` (baseline).
3. `_sanitized_riscv_features()` strips all extension features, returning only the
   baseline set `{m, a, f, d, c}`.
4. Downstream gates (ConvertDotToRVV, BF16/FP16 strategies) consistently see the
   baseline feature set, preventing RVV activation while GCC falls back to rv64gc.

This ensures the GCC march and the Triton pass pipeline always remain consistent
on a valid feature set.

## GCC Validation (AC-2.1)

`TestGccMarchValidation` in `test_qemu_extensions.py` compiles an empty C file
with each supported `-march` string to verify GCC acceptance:

- `rv64gc`, `rv64gcv`, `rv64gc_zfh`, `rv64gc_zfbfmin`
- `rv64gcv_zfh_zfbfmin`, `rv64gcv_zvfh`, `rv64gcv_zvfhmin`

## Supported Extensions

| Feature | Purpose | Scalar/Vector |
|------|------|-----------|
| `v` | RISC-V Vector Extension (RVV 1.0) | Vector |
| `zfh` | Scalar FP16 operations | Scalar |
| `zfbfmin` | Scalar BF16 conversions | Scalar |
| `zvfh` | Vector FP16 operations | Vector (requires `v` + `zfh`) |
| `zvfhmin` | Vector FP16 widening only | Vector (requires `v`) |

## Implementation

- `_target_feature_set(features)`: Parses `+m,+a,...` string into a lowercase set
- `_validate_riscv_features(features)`: Checks baseline, warns on unknown extensions, validates dependencies
- `_sanitized_riscv_features(features)`: Returns baseline-only set when unknown features are present
- `_riscv_features_to_march(features)`: Builds march string from validated features
- `_target_features_to_march(options)`: Dispatches by target_arch

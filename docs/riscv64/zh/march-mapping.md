# RISC-V 目标特征到 GCC -march 的映射

## 概述

`compiler.py` 中的 `_riscv_features_to_march()` 将 Triton 目标特征字符串
（如 `+m,+a,+f,+d,+c,+v`）转换为 GCC `-march` 字符串（如 `rv64gcv`）。

## 单字母扩展折叠

基线 `+m,+a,+f,+d,+c` 映射为 `rv64gc`（"G" 简写加 "C" 压缩指令）。
当存在 `+v` 时，直接追加：

| 特征 | -march |
|------|--------|
| `+m,+a,+f,+d,+c` | `rv64gc` |
| `+m,+a,+f,+d,+c,+v` | `rv64gcv` |

仅处理这些单字母扩展。所有基线特征（`m`、`a`、`f`、`d`、`c`）均为必需；
缺少任何一个将导致硬错误。

## 多字母扩展排序

多字母扩展以下划线分隔追加在基础架构之后，按 `_RISCV_GCC_EXTENSION_ORDER`
定义的固定规范顺序排列：

```
("zfh", "zfbfmin", "zvfh", "zvfhmin")
```

示例：

| 特征 | -march |
|------|--------|
| `+m,+a,+f,+d,+c,+zfbfmin` | `rv64gc_zfbfmin` |
| `+m,+a,+f,+d,+c,+zfh` | `rv64gc_zfh` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin` | `rv64gcv_zfh_zfbfmin` |
| `+m,+a,+f,+d,+c,+v,+zfh,+zfbfmin,+zvfh,+zvfhmin` | `rv64gcv_zfh_zfbfmin_zvfh_zvfhmin` |

排序遵循 RISC-V ISA 规范约定，即扩展在其类别内按字母顺序排列。

## 扩展依赖

`_RISCV_EXTENSION_DEPS` 强制执行必需的依赖关系：

| 扩展 | 依赖 |
|------|------|
| `zvfh` | `v`、`zfh` |
| `zvfhmin` | `v` |

请求 `+zvfh` 但缺少 `+v` 或 `+zfh` 会触发硬错误。

## 未知特征回退

当目标特征包含无法识别的扩展（如 `+zzzz`）时：

1. `_validate_riscv_features()` 发出 Python 警告，列出未知特征。
2. `_riscv_features_to_march()` 返回 `rv64gc`（基线）。
3. `_sanitized_riscv_features()` 剥离所有扩展特征，仅返回基线集合
   `{m, a, f, d, c}`。
4. 下游门控（ConvertDotToRVV、BF16/FP16 策略）一致看到基线特征集，
   防止 RVV 激活，同时 GCC 回退到 rv64gc。

这确保 GCC march 和 Triton pass 管线始终在有效特征集上保持一致。

## GCC 验证（AC-2.1）

`test_qemu_extensions.py` 中的 `TestGccMarchValidation` 使用每个支持的
`-march` 字符串编译空 C 文件以验证 GCC 接受：

- `rv64gc`、`rv64gcv`、`rv64gc_zfh`、`rv64gc_zfbfmin`
- `rv64gcv_zfh_zfbfmin`、`rv64gcv_zvfh`、`rv64gcv_zvfhmin`

## 支持的扩展

| 特征 | 用途 | 标量/向量 |
|------|------|-----------|
| `v` | RISC-V 向量扩展（RVV 1.0） | 向量 |
| `zfh` | 标量 FP16 运算 | 标量 |
| `zfbfmin` | 标量 BF16 转换 | 标量 |
| `zvfh` | 向量 FP16 运算 | 向量（需要 `v` + `zfh`） |
| `zvfhmin` | 仅向量 FP16 加宽 | 向量（需要 `v`） |

## 实现

- `_target_feature_set(features)`：将 `+m,+a,...` 字符串解析为小写集合
- `_validate_riscv_features(features)`：检查基线、警告未知扩展、验证依赖
- `_sanitized_riscv_features(features)`：存在未知特征时返回仅基线集合
- `_riscv_features_to_march(features)`：从已验证的特征构建 march 字符串
- `_target_features_to_march(options)`：按 target_arch 分派

import unicodedata

import numpy as np


def _display_width(text) -> int:
    """计算字符串在终端中的显示宽度，中文按 2 列计算。"""
    width = 0
    for ch in str(text):
        width += 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
    return width


def _pad(text, width: int, align: str = "left") -> str:
    """按终端显示宽度补空格，避免中英文混排错位。"""
    text = str(text)
    padding = max(0, width - _display_width(text))
    if align == "right":
        return " " * padding + text
    return text + " " * padding


def print_predictions(predictions: dict, target_names) -> None:
    """没有真实值时，只打印预测结果。"""
    target_names = list(target_names)
    name_width = max(20, max(_display_width(name) for name in target_names))
    print("\nPredictions")
    print("-" * (name_width + 16))
    print(
        "  "
        + _pad("Target", name_width)
        + "  "
        + _pad("Pred", 12, align="right")
    )
    print("-" * (name_width + 16))
    for name in target_names:
        print(
            "  "
            + _pad(name, name_width)
            + "  "
            + _pad(f"{predictions[name]:.4f}", 12, align="right")
        )
    print("-" * (name_width + 16))


def print_comparison(
    predictions: dict, true_values: dict, target_names
) -> None:
    """打印真实值、预测值、绝对误差和误差百分比。"""
    target_names = list(target_names)
    name_width = max(20, max(_display_width(name) for name in target_names))
    print("\nTrue vs Pred")
    print("Error = Pred - True")
    print("Error% = (Pred - True) / True * 100")
    print("-" * (name_width + 58))
    print(
        "  "
        + _pad("Target", name_width)
        + "  "
        + _pad("True", 12, align="right")
        + "  "
        + _pad("Pred", 12, align="right")
        + "  "
        + _pad("Error", 12, align="right")
        + "  "
        + _pad("Error%", 12, align="right")
    )
    print("-" * (name_width + 58))
    for name in target_names:
        true_value = true_values[name]
        pred_value = predictions[name]
        if abs(true_value) < 1e-12:
            error_pct = "N/A"
        else:
            error_pct = f"{(pred_value - true_value) / true_value * 100:+.2f}%"
        print(
            "  "
            + _pad(name, name_width)
            + "  "
            + _pad(f"{true_value:.4f}", 12, align="right")
            + "  "
            + _pad(f"{pred_value:.4f}", 12, align="right")
            + "  "
            + _pad(f"{pred_value - true_value:+.4f}", 12, align="right")
            + "  "
            + _pad(error_pct, 12, align="right")
        )
    print("-" * (name_width + 58))


def print_spectrum(spectrum: np.ndarray) -> None:
    """打印输入光谱的原始值，便于和预测结果对照。"""
    print("\n" + "-" * 70)
    print(
        f"输入光谱原始值 | 长度={len(spectrum)} | "
        f"min={float(np.min(spectrum)):.6g} | "
        f"max={float(np.max(spectrum)):.6g} | "
        f"mean={float(np.mean(spectrum)):.6g}"
    )
    for start in range(0, len(spectrum), 10):
        end = min(start + 10, len(spectrum))
        values = " ".join(f"{float(v):.6g}" for v in spectrum[start:end])
        print(f"  [{start:4d}:{end:4d}] {values}")
    print("-" * 70)

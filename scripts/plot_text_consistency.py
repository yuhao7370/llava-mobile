"""Reproduce the report figure from archived, real layer-03 experiments."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main():
    data = json.loads((ROOT / "docs/experiments/2026-09-30-text-components.json").read_text(encoding="utf-8"))
    records = {row["run_id"]: row for row in data["records"]}
    before = records["20260930T005856533635Z-export-text-6032d5"]["comparison"]
    after = records["20260930T010511250981Z-export-text-954793"]["comparison"]
    indexes = [0, 1, 2, 5]
    left = [before[i]["sqnr_db"] for i in indexes]
    right = [after[i]["sqnr_db"] for i in indexes]
    assert all(value is not None for value in left + right)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=font_path) if font_path.is_file() else FontProperties()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    x = list(range(4))
    ax.bar([v - 0.19 for v in x], left, width=0.36, color="#9babb7", label="参考 scale FP32 / 导出 BF16")
    ax.bar([v + 0.19 for v in x], right, width=0.36, color="#227b80", label="参考与导出均为 BF16 scale")
    ax.axhline(60, linestyle="--", color="#b36b19", linewidth=1.4)
    ax.text(3.55, 62, "验收线 60 dB", fontproperties=font, ha="right", color="#995513",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
    ax.set_xticks(x, ["预填充 4 token", "解码位置 4", "解码位置 5", "预填充 32 token"], fontproperties=font)
    ax.set_ylabel("原生相对量化参考的 SQNR（dB）", fontproperties=font)
    ax.set_ylim(0, 180)
    ax.set_title("LLaVA 第 4 个解码层：缩放系数精度对齐", fontproperties=font, fontsize=16, pad=16)
    ax.legend(prop=font, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)
    for i, (a, b) in enumerate(zip(left, right)):
        ax.text(i - 0.19, a + 2, f"{a:.1f}", ha="center", fontsize=10)
        ax.text(i + 0.19, b + 2, f"{b:.1f}", ha="center", fontsize=10)
    fig.supxlabel("同一 checkpoint、探针输入与上下文；衡量后端一致性，不代表对原始 FP32 模型的量化质量。",
                  fontproperties=font, fontsize=9)
    destination = ROOT / "docs/figures"
    destination.mkdir(exist_ok=True)
    fig.savefig(destination / "text-scale-consistency.png", dpi=180)
    fig.savefig(destination / "text-scale-consistency.svg")
    print(destination / "text-scale-consistency.png")


if __name__ == "__main__":
    main()

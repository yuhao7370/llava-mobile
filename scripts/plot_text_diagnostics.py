"""Reproduce the layer-21 rounding diagnosis and precision trade-off figure."""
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
    evidence = json.loads((ROOT / "docs/experiments/2026-09-30-text-diagnostics.json").read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in evidence["runs"]}
    traced = runs["20260930T020710581753Z-export-text-e15e3b"]["result"]["diagnostic"][0]
    stages = ["norm1", "q", "sdpa", "attention", "product", "down", "output"]
    labels = ["归一化", "Query", "注意力", "输出投影", "FFN 乘积", "下投影", "层输出"]
    errors = [traced[k]["relative_l2"] for k in stages]
    before = runs["20260930T015727946005Z-export-text-6618db"]["comparisons"]["layer-21.comparison.json"]
    down = runs["20260930T015812908976Z-export-text-17619c"]["comparisons"]["layer-21.comparison.json"]
    final = runs["20260930T020931632480Z-export-text-7d8f94"]["result"]["max_relative_l2"]
    peaks = [max(r["relative_l2"] for r in before), max(r["relative_l2"] for r in down), final]
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=font_path) if font_path.is_file() else FontProperties()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.7), layout="constrained")
    left.plot(range(len(errors)), errors, marker="o", color="#447b83", linewidth=2)
    left.set_yscale("log")
    left.set_ylim(1e-7, 5e-2)
    left.set_xticks(range(len(labels)), labels, fontproperties=font, rotation=25)
    left.set_ylabel("相对 L2 误差（对数量级）", fontproperties=font)
    left.set_title("4-token 探针：误差在整层内传播", fontproperties=font, fontsize=13)
    left.grid(axis="y", alpha=.18)
    left.text(.03, .94, "各 Linear 使用相同输入时误差约 1e-7\n图中各阶段已包含上游误差", transform=left.transAxes,
              va="top", fontproperties=font, fontsize=9,
              bbox={"facecolor":"white","edgecolor":"none","alpha":.9})
    bars = right.bar(range(3), peaks, width=.6, color=["#9babb7", "#bc9768", "#227b80"])
    right.axhline(.001, color="#ad5a2d", linestyle="--", linewidth=1.3)
    right.text(2.48, .00105, "验收线 0.001", fontproperties=font, ha="right", va="bottom", color="#995513")
    right.set_xticks(range(3), ["基础量化", "下投影 FP32", "再加注意力\n输出投影 FP32"], fontproperties=font)
    right.set_ylim(0, .0052)
    right.set_ylabel("所有预填充／解码探针中的最大相对 L2", fontproperties=font)
    right.set_title("局部混合精度：保持同一验收门槛", fontproperties=font, fontsize=13)
    for bar, value in zip(bars, peaks):
        right.text(bar.get_x()+bar.get_width()/2, value+.00012, f"{value:.6f}", ha="center", fontsize=10)
    right.grid(axis="y", alpha=.16)
    right.set_axisbelow(True)
    fig.suptitle("LLaVA layer-21：动态量化舍入的诊断与修复", fontproperties=font, fontsize=17)
    fig.supxlabel("固定随机隐状态；比较原生运行时与各自量化参考，不是原始 FP32 质量评分或图文准确率。",
                  fontproperties=font, fontsize=9)
    directory = ROOT / "docs/figures"
    fig.savefig(directory / "text-rounding-diagnosis.png", dpi=180)
    fig.savefig(directory / "text-rounding-diagnosis.svg")
    print(directory / "text-rounding-diagnosis.png")


if __name__ == "__main__":
    main()

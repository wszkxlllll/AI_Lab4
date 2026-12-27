"""用实验记录绘制训练曲线、分组比较和注意力图。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"gru": "GRU", "attention": "GRU + Attention", "bigru": "BiGRU + Attention",
         "post": "Transformer (Post-LN)", "pre": "Transformer (Pre-LN)"}
COLORS = {"gru": "#a34927", "attention": "#bd8328", "bigru": "#007d6c",
          "post": "#285587", "pre": "#774781"}


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    chinese = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    fonts = [f for f in chinese if f in available]
    if not fonts:
        raise RuntimeError("绘图需要安装中文字体，如 Noto Sans CJK SC")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", *fonts], "font.size": 9.5,
        "axes.unicode_minus": False, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#708193", "axes.labelcolor": "#273b4b",
        "xtick.color": "#273b4b", "ytick.color": "#273b4b",
        "axes.axisbelow": True, "pdf.fonttype": 42,
    })


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(fig, folder, name, extension):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight", pad_inches=.04, dpi=200)
    plt.close(fig)


def axis_labels(ax, x, y):
    ax.set(xlabel=x, ylabel=y)
    ax.grid(axis="y", color="#dce3e9", lw=.55)
    ax.tick_params(length=3)


def curves(runs):
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.46), layout="constrained")
    for name in ("gru", "bigru", "post", "pre"):
        row = runs[name]
        epochs = np.arange(1, len(row["train"]) + 1)
        color = COLORS[name]
        axes[0].plot(epochs, row["train"], ls="--", lw=1.15, color=color)
        axes[0].plot(epochs, row["val"], lw=1.6, color=color)
        points = list(row["bleu"].items())
        axes[1].plot([int(e) for e, _ in points], [v for _, v in points],
                     marker="o", ms=3, lw=1.5, label=NAMES[name], color=color)
        axes[2].plot(epochs, row["grad95"], lw=1.45, color=color)
    for axis, y in zip(axes, ("每个子词的交叉熵", "验证集 BLEU-4", "梯度范数的第 95 百分位")):
        axis_labels(axis, "训练轮次", y)
        axis.set_xticks([1, 6, 12, 18, 24])
    axes[2].axhline(1, color="#72808c", linestyle=":", lw=1.1)
    axes[2].set_yscale("log")
    axes[2].set_yticks([.3, .5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    fig.legend(loc="outside upper center", ncol=4, fontsize=8.5, frameon=False, columnspacing=1.2)
    return fig


def length_and_gradient(analysis):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), layout="constrained")
    for name in ("gru", "attention", "bigru", "post"):
        row = analysis["models"][name]
        axes[0].plot(np.arange(4), [v["bleu"] for v in row["length"]], marker="o", ms=4,
                     lw=1.6, label=NAMES[name], color=COLORS[name])
        axes[1].plot(np.arange(5, 100, 10), row["gradient"]["bins"],
                     color=COLORS[name], marker="o", ms=3, lw=1.4)
    axes[0].set_xticks(np.arange(4), ["1–8\n237 句", "9–12\n437 句", "13–16\n247 句", "17+\n93 句"])
    axes[1].axhline(1., ls=":", lw=1, color="#84909f")
    axes[1].set_xticks([5, 25, 45, 65, 85, 95])
    axis_labels(axes[0], "德语原句词数", "验证集 BLEU-4")
    axis_labels(axes[1], "源子词的相对位置（%）", "梯度范数 / 句内均值")
    fig.legend(loc="outside upper center", ncol=4, fontsize=8.5, frameon=False)
    return fig


def attention_map(case):
    maps = case["maps"]
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 3.12), layout="constrained", sharey=True)
    scale = LinearSegmentedColormap.from_list("attention", ["#f6f8fa", "#9bccd7", "#277b94", "#153858"])
    for i, (name, title) in enumerate(zip(("attention", "bigru", "post"),
                                          ("GRU + Attention", "BiGRU + Attention", "Transformer (Post-LN)"))):
        item = maps[name]
        matrix = np.asarray(item["head_mean"])
        ax = axes[i]
        im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=scale, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(range(len(item["source"])), item["source"], rotation=47, ha="right")
        ax.set_yticks(range(len(item["target"])), item["target"])
        ax.tick_params(length=0, labelsize=8.3, pad=3)
        ax.set_frame_on(False)
        for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            if label.get_text() in ("red", "rotes"):
                label.set_color("#ad431c")
                label.set_weight("bold")
    fig.colorbar(im, ax=axes, shrink=.87, aspect=25, ticks=[0, .25, .5, .75, 1], pad=.025)
    return fig


def beam_plot(trials):
    fig, axes = plt.subplots(1, len(trials), figsize=(7.5, 2.05), layout="constrained",
                             squeeze=False, sharey=True)
    levels = (0., .4, .6, .8, 1.)
    for ax, (category, rows) in zip(axes[0], trials.items()):
        winner = max(rows, key=lambda p: p["bleu"])
        rows = [r for r in rows if r["name"] == winner["name"] and r["weights"] == winner["weights"]]
        best = next(p for p in rows if p["beam"] == 1)
        grid = np.array([[next(p["bleu"] for p in rows if p["alpha"] == a and p["beam"] == b)
                          for a in levels] for b in (2, 4, 6, 8)])
        delta = grid - best["bleu"]
        ax.imshow(delta, cmap="RdBu", vmin=-2.1, vmax=2.1, aspect="auto")
        for (i, j), value in np.ndenumerate(delta):
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) >= 1.27 else "#142e44")
        if winner["beam"] > 1:
            row, col = np.unravel_index(delta.argmax(), delta.shape)
            ax.add_patch(Rectangle((col-.47, row-.47), .94, .94, fill=False,
                                   edgecolor="#142e44", linewidth=1.3))
        ax.set_xticks(range(5), ["0", "0.4", "0.6", "0.8", "1"])
        ax.set_yticks(range(4), ["2", "4", "6", "8"])
        ax.set_title(f"{category}   {winner['bleu']:.2f}", fontsize=9.5)
        ax.set_xlabel("长度惩罚系数")
        ax.tick_params(length=0)
    axes[0, 0].set_ylabel("搜索宽度")
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    parser.add_argument("--format", choices=("pdf", "png"), default="pdf")
    args = parser.parse_args()
    style()
    root = args.source
    export(curves(read(root / "trials.json")["runs"]), args.output, "learning", args.format)
    export(length_and_gradient(read(root / "analysis.json")), args.output, "length", args.format)
    # 汇总结果不含逐句译文，完整复现实验后再绘制单句对齐图。
    if (root / "maps.json").exists():
        export(attention_map(read(root / "maps.json")), args.output, "alignment", args.format)
    if (root / "decode-transformer.json").exists():
        trials = {"双向 GRU": read(root / "decode-rnn.json"),
                  "Transformer": read(root / "decode-transformer.json")}
        if (root / "decode-extra.json").exists():
            extra = read(root / "decode-extra.json")
            name = max(extra, key=lambda r: r["bleu"])["name"]
            if name.startswith("opus-transformer-"):
                title = "蒸馏 Transformer"
            elif name.startswith(("opus-", "distill-", "soft-")):
                title = "蒸馏双向 GRU"
            else:
                title = "分词对照"
            trials[title] = extra
        export(beam_plot(trials), args.output, "beam", args.format)


if __name__ == "__main__":
    main()

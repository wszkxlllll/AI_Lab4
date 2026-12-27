# Multi30k 德英翻译实验

我在相近的参数量下比较了循环网络和手写 Transformer，随后分别考察分词、注意力、蒸馏和解码策略的影响。训练、验证和测试沿用 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 的官方划分，分别有 29,000、1,014 和 1,000 个德英句对。

## 测试结果

用验证集 BLEU-4 选择权重和生成参数，固定后再评估测试集。下表前三组由本实验训练，最后一行是使用外部预训练权重的教师。

| 模型 | 参数量 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双向 GRU | 7.62 M | 71.86 | 59.47 | 41.89 | 0.6961 | 0.8719 |
| Transformer | 7.62 M | 72.47 | 60.50 | 43.14 | 0.7043 | 0.8755 |
| 混合蒸馏双向 GRU | 7.62 M | 73.60 | 61.66 | **44.14** | 0.7142 | 0.8833 |
| 微调后的 OPUS-MT 教师 | 74.41 M | 77.15 | 65.85 | 48.61 | 0.7474 | 0.9185 |

只用人工译文时，调优后的 Transformer 比双向 GRU 高 1.25 分。改用相同的双向 GRU 和贪心解码比较训练译文，纯自建教师译文比人工译文高 0.19 分，纯 OPUS-MT 译文高 2.16 分。最终模型在每轮训练时为每个句子等概率选用人工译文或 OPUS-MT 译文。它的测试 BLEU-4 在贪心解码时为 43.99，使用束搜索后为 44.14。

[测试指标与配对区间](results/scores.json) · [验证集选择](results/selection.json) · [评测配置与权重校验值](results/frozen.json) · [训练记录](results/trials.json)

## 查看实验曲线

只看汇总结果时，在仓库根目录执行下面两条命令即可重新绘图。绘图需要中文字体，如 Microsoft YaHei 或 Noto Sans CJK SC。

```bash
python -m pip install numpy==1.26.4 matplotlib==3.9.2
python code/figures.py --source results --output figures --format png
```

左图虚线表示训练交叉熵，实线表示验证交叉熵。中图用模型自己生成的句子计算验证集 BLEU-4。右图记录每轮裁剪前的梯度范数。

![基础模型的损失、验证得分和梯度](results/learning.png)

GRU 加入注意力后，最短句组的验证 BLEU-4 提高 7.49 分，最长句组提高 13.30 分。右图中的梯度以各句输入子词的平均梯度范数为参照。

![句长分组与输入梯度](results/length.png)

下图标题给出各组最佳验证 BLEU-4。每个格子表示相对同一权重贪心解码的分差，方框标出选中的组合。

![不同搜索宽度与长度惩罚系数的验证集表现](results/beam.png)

## 完整复现

实测环境为 Ubuntu 22.04、Python 3.12、PyTorch 2.5.1 + CUDA 12.4，单张 RTX A6000。请在独立环境中从仓库根目录运行。首次执行需要访问 Hugging Face。模型和逐句结果保存在 `work/`，仓库中的 `results/` 只存本次实验的汇总。

```bash
python -m pip install -r requirements.txt
python code/data.py
python code/experiments.py base
python code/experiments.py architecture search strategy tokenizer
python code/experiments.py repeat distill refine
python code/teacher.py
python code/experiments.py soft repeat-distill transfer
python code/analysis.py --students
python code/analysis.py --score-lengths
python code/selection.py
python code/evaluate.py
python code/summarize.py
python code/figures.py
```

1. `data.py` 核对数据文件，只用训练集拟合分词器。`base` 训练 7 个基础模型，并分析句长、颜色词替换、前缀变化和注意力。
2. `architecture` 分别检验 RMSNorm、RoPE 和 SwiGLU。`search` 为双向 GRU、Post-LN 和 Pre-LN 各比较 12 组超参数，以第 6 轮的验证分数筛选。`strategy` 和 `tokenizer` 比较学习率调度、标签平滑及不同分词方式。
3. `repeat` 在种子 66 的基础上增加 88、99。`distill` 用自建教师重译德语训练句。`refine` 比较学习率、前缀替换和训练轮数。
4. `teacher.py` 先评估 [OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-de-en)，再微调 4 轮。验证得分超过原学生与自建教师后，用它的译文训练双向 GRU。`soft` 在相同词表下比较逐词蒸馏的两个温度。`repeat-distill` 复查不同随机种子，`transfer` 改用 Transformer 作学生。
5. `analysis.py` 让各组学生翻译同一批颜色替换句，并按长度比较译文。`selection.py` 固定种子 66，从循环网络、Transformer、分词变体中各取验证集前三名，再加入全部 8 个蒸馏学生。每个候选比较最佳单轮权重和最后三个评估轮次的权重平均，再对选中的权重比较四种搜索宽度与五种长度惩罚系数。
6. `evaluate.py` 在读入测试集前保存所选权重的 SHA-256 和解码参数。SacreBLEU 保留大小写，采用 13a 分词。ROUGE-L 和 BERTScore 均取逐句 F1 的均值，后者采用 [DeBERTa-large-MNLI](https://huggingface.co/microsoft/deberta-large-mnli) 的默认层数。`intervals` 中 `A/B` 表示 B 减 A，在同一批测试句对上有放回抽样 2,000 次，取 2.5% 和 97.5% 分位数。
7. `summarize.py` 汇总训练曲线。完整运行后，`figures.py` 还会从本地生成的 `work/maps.json` 绘制单句注意力图。

### 本次选择的配置

| 训练记录 | 总轮数 | 取用轮次 | Dropout | 搜索宽度 | 长度惩罚系数 | 验证 BLEU-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `long-rnn-drop25` | 36 | 27 | 0.25 | 6 | 0.8 | 42.95 |
| `long-transformer-drop25` | 36 | 30 | 0.25 | 6 | 1.0 | 44.72 |
| `opus-0.5` | 24 | 24 | 0.20 | 4 | 0.6 | 45.19 |

本次共记录 97 组自建模型训练，其中 73 组完成全部轮次，另 24 组在第 6 轮完成筛选。每次运行的设置和曲线见 `work/runs/<实验名>/history.json`。用相同参数重复训练命令可从已保存的轮次接续。更改训练设置后请换用新实验名，重新选定最终模型时请使用独立的工作目录。

程序使用第一张可见 GPU。可用 `CUDA_VISIBLE_DEVICES` 选择设备，`LAB4_GPU_FRACTION` 设置进程可分配的显存比例，`LAB4_FREE_GIB` 设置队列启动下一组训练前所需的空闲显存，默认值为 6 GiB。

## 文件结构

| 文件 | 用途 |
| --- | --- |
| `code/data.py` | 数据校验、词表和批次 |
| `code/recurrent.py`、`code/transformer.py` | 循环网络、注意力和 Transformer 各组件 |
| `code/train.py`、`code/experiments.py` | 训练、续训、参数筛选和对照实验 |
| `code/decode.py`、`code/selection.py` | 增量解码、束搜索与权重选择 |
| `code/teacher.py` | 德英预训练教师的微调与整句蒸馏 |
| `code/analysis.py` | 句长、梯度、前缀和颜色词实验 |
| `code/evaluate.py`、`code/metrics.py` | 测试、耗时与配对区间 |
| `code/summarize.py`、`code/figures.py` | 统计与绘图 |
| `results/` | 训练记录、验证集搜索、测试集汇总指标及曲线 |

数据、模型权重和单句译文需在本地生成。

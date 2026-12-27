"""在还原后的英文句子上计算翻译质量及配对区间。"""

import hashlib

import numpy as np
from huggingface_hub import hf_hub_download
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU
import torch

from data import WORK
from decode import bleu


def length_ratio(candidates, references):
    return sum(len(s.split()) for s in candidates) / sum(len(s.split()) for s in references)


def repetition(sentences):
    repeated = 0
    for sent in sentences:
        words = sent.lower().split()
        triples = list(zip(words, words[1:], words[2:]))
        repeated += len(set(triples)) < len(triples)
    return repeated / len(sentences)


def prepare_deberta():
    # 离线复用指定模型，转换前核对权重文件。
    folder = WORK / "bert" / "microsoft" / "deberta-large-mnli"
    binary = folder / "pytorch_model.bin"
    target = folder / "model.safetensors"
    for name in ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if not (folder / name).exists():
            hf_hub_download("microsoft/deberta-large-mnli", name, local_dir=folder)
    if not target.exists():
        from safetensors.torch import save_file

        if not binary.exists():
            hf_hub_download("microsoft/deberta-large-mnli", binary.name, local_dir=folder)
        with binary.open("rb") as src:
            sha = hashlib.file_digest(src, "sha256").hexdigest()
        if sha != "3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87":
            raise ValueError("指定模型权重下载不完整或版本不同")
        state = torch.load(binary, map_location="cpu", weights_only=True)
        state.pop("config", None)
        temporary = target.with_suffix(".tmp")
        save_file(state, str(temporary), metadata={"format": "pt"})
        temporary.replace(target)
    return str(folder.resolve())


def make_scorer(device):
    from bert_score import BERTScorer
    from bert_score.utils import model2layers

    name = "microsoft/deberta-large-mnli"
    return BERTScorer(model_type=prepare_deberta(), num_layers=model2layers[name],
                      lang="en", device=str(device))


def evaluate(pred, ref, scorer):
    if len(pred) != len(ref) or not pred:
        raise ValueError("译文与参考译文需要一一对应")
    metrics = {f"bleu{i}": bleu(pred, ref, i) for i in (1, 2, 4)}
    rouge = RougeScorer(["rougeL"], use_stemmer=False)
    lcs = [rouge.score(r, p)["rougeL"].fmeasure for p, r in zip(pred, ref)]
    _, _, f1 = scorer.score(pred, ref)
    metrics.update(rougeL=float(np.mean(lcs)), bert=float(f1.mean()), count=len(ref),
                   length_ratio=length_ratio(pred, ref), repetition=repetition(pred))
    return metrics, dict(rougeL=lcs, bert=f1.tolist())


def counts(predictions, references):
    # 每句只做一次分词和计数，重采样时直接相加。
    metric = BLEU(tokenize="13a")
    stats = []
    for pred, ref in zip(predictions, references):
        value = metric.corpus_score([pred], [[ref]])
        stats.append([value.sys_len, value.ref_len, *value.counts, *value.totals])
    return np.array(stats, dtype=np.int64)


def corpus_scores(stats):
    hyp, ref = stats[:, 0], stats[:, 1]
    correct, total = stats[:, 2:6], stats[:, 6:]
    smooth = 2. ** np.cumsum(correct == 0, axis=1)
    effective = np.where(correct == 0, 1 / smooth, correct)
    precision = effective / np.maximum(1, total)
    penalty = np.exp(np.minimum(0., 1. - ref / np.maximum(hyp, 1)))
    values = 100 * penalty * np.exp(np.log(precision).mean(1))
    return np.where((total == 0).any(1) | (correct.sum(1) == 0), 0., values)


def paired_bleu(first, second, refs, seed=99):
    rng = np.random.default_rng(seed)
    a, b = counts(first, refs), counts(second, refs)
    for sentences, stats in ((first, a), (second, b)):
        score = corpus_scores(stats.sum(0, keepdims=True))[0]
        if not np.isclose(score, bleu(sentences, refs)):
            raise ValueError("配对统计与语料级 BLEU 不符")
    samples = []
    for _ in range(20):
        index = rng.integers(0, len(refs), size=(100, len(refs)))
        samples.extend(corpus_scores(b[index].sum(1)) - corpus_scores(a[index].sum(1)))
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(delta=bleu(second, refs) - bleu(first, refs), low=float(lo), high=float(hi))

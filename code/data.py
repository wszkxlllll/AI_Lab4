"""读取德英句对，分词器只使用训练集。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import requests
import sentencepiece as spm
import torch

WORK = Path("work")
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPLITS = {
    "train": (29000, "de8a1bb324fcf14c44b17b2baee60304c9aba9e5f5889da8a955ffffebc71abb"),
    "val": (1014, "f23e04140ebb001299365cd1d041da54c6cdd970b6eba64b7124242580f05e52"),
    "test": (1000, "0b997c04e05614fdca57c7997bb42822db69b4177d6dc96d80a5a6af8a758588"),
}


def save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def corpus(split):
    count, digest = SPLITS[split]
    file = WORK / "data" / f"{split}.jsonl"
    if not file.exists():
        file.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/{split}.jsonl"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"{split} 下载内容与实验版本不一致")
        file.write_bytes(response.content)
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"请检查 {file} 的内容")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(rows) != count:
        raise ValueError(f"{split} 句对数不符")
    return rows


class Codec:
    def __init__(self, method, size, lang, rows):
        self.method = method
        self.size = size
        folder = WORK / "vocab" / f"{method}-{size}"
        folder.mkdir(exist_ok=True, parents=True)
        prefix = folder / lang
        path = prefix.with_suffix(".model")
        if not path.exists():
            sentences = (self.clean(r[lang]) for r in rows)
            spm.SentencePieceTrainer.train(
                sentence_iterator=sentences, model_prefix=str(prefix), model_type=method,
                vocab_size=size, character_coverage=1.0, pad_id=PAD, unk_id=UNK,
                bos_id=BOS, eos_id=EOS, shuffle_input_sentence=False, num_threads=1,
                minloglevel=2, hard_vocab_limit=True,
            )
        self.sp = spm.SentencePieceProcessor(model_file=str(path))

    def clean(self, text):
        if self.method == "word":
            return re.sub(r"([.,!?;:])", r" \1 ", text)
        return text

    def encode(self, text):
        return [BOS, *self.sp.encode(self.clean(text)), EOS]

    def decode(self, ids):
        if EOS in ids:
            ids = ids[:ids.index(EOS)]
        sentence = self.sp.decode([n for n in ids if n not in (PAD, BOS)])
        if self.method == "word":
            sentence = re.sub(r"\s+([.,!?;:])", r"\1", sentence)
        return sentence.strip()

    def pieces(self, ids):
        return [self.sp.id_to_piece(t).replace("▁", "") or "·" for t in ids]


def codecs(method, size):
    rows = corpus("train")
    return Codec(method, size, "de", rows), Codec(method, size, "en", rows)


def padded(sequences, device):
    lengths = np.array([len(s) for s in sequences])
    array = np.full((len(sequences), max(lengths)), PAD, dtype=np.int64)
    for i, seq in enumerate(sequences):
        array[i, :len(seq)] = seq
    return torch.as_tensor(array, device=device), lengths


class Pairs:
    def __init__(self, rows, vocab, device, targets=None):
        self.rows = rows
        self.src, self.tgt = vocab
        self.device = device
        self.refs = [r["en"] for r in rows]
        self.x, self.lx = padded([self.src.encode(r["de"]) for r in rows], device)
        self.y, self.ly = padded([self.tgt.encode(s) for s in self.refs], device)
        self.alternative = None
        if targets is not None:
            if len(targets) != len(rows):
                raise ValueError("教师译文与训练集长度不一致")
            self.alternative, self.la = padded([self.tgt.encode(s) for s in targets], device)

    def batches(self, batch, seed=None, mixture=0):
        # 先打乱，再在相近长度的句子间分批，减少填充。
        rng = np.random.default_rng(seed)
        order = np.arange(len(self.rows))
        if seed is not None:
            rng.shuffle(order)
        order = order[np.argsort(self.lx[order], kind="stable")]
        groups = [order[i:i + batch] for i in range(0, len(order), batch)]
        if seed is not None:
            rng.shuffle(groups)
        for ids in groups:
            ids = ids[::-1].copy()
            lengths = self.lx[ids]
            idx = torch.as_tensor(ids, device=self.device)
            x = self.x[idx, :lengths[0]]
            max_len = self.ly[ids].max()
            y = self.y[idx, :max_len]
            if mixture:
                pick = torch.as_tensor(rng.random(len(ids)) < mixture, device=self.device)
                width = max(max_len, self.la[ids].max())
                a = torch.nn.functional.pad(y, (0, width - y.size(1)))
                b = self.alternative[idx, :width]
                b = torch.nn.functional.pad(b, (0, width - b.size(1)))
                y = torch.where(pick[:, None], b, a)
            yield ids, x, y, lengths


def describe():
    train, valid = corpus("train"), corpus("val")
    rows = []
    for method, size in (("word", 4096), ("bpe", 4096), ("bpe", 8192),
                         ("bpe", 16384), ("unigram", 4096)):
        for lang, codec in zip(("de", "en"), codecs(method, size)):
            ids = [codec.encode(r[lang])[1:-1] for r in valid]
            freq = Counter(w for r in train for w in r[lang].lower().split())
            row = dict(method=method, vocab=size, lang=lang, words=len(freq),
                       rare=sum(f <= 2 for f in freq.values()), mean=float(np.mean([len(s) for s in ids])),
                       unk=sum(s.count(UNK) for s in ids) / sum(map(len, ids)))
            print(row)
            rows.append(row)
    save_json(WORK / "vocabulary.json", rows)


if __name__ == "__main__":
    for split in SPLITS:
        print(split, len(corpus(split)))
    describe()

"""验证集上的句长、颜色、梯度与生成过程分析。"""

import argparse
from collections import Counter
import re

import numpy as np
import torch
from torch.nn import functional as F

from data import BOS, EOS, PAD, WORK, Pairs, codecs, corpus, read_json, save_json
from decode import bleu, translate
from metrics import make_scorer, paired_bleu, repetition, length_ratio
from train import device_setup, load_model

GERMAN = ("rot", "blau", "grün", "gelb", "schwarz", "weiß", "braun", "grau")
ENGLISH = ("red", "blue", "green", "yellow", "black", "white", "brown", "gray")
CHANGE = (1, 0, 3, 2, 5, 4, 7, 6)
DE_WORD = re.compile(r"\b(" + "|".join(GERMAN) + r")(e|er|es|en|em)?\b", re.I)
EN_WORD = re.compile(r"\b(" + "|".join(ENGLISH) + r"|grey)\b", re.I)
CORE = ("gru", "lstm", "attention", "bigru", "additive", "post", "pre")
BINS = ((1, 8), (9, 12), (13, 16), (17, 999))


def english_colors(text):
    return [m.lower().replace("grey", "gray") for m in EN_WORD.findall(text)]


def color_pairs(rows):
    # 只替换颜色词干，保留德语词尾及其余词。
    out = []
    for i, row in enumerate(rows):
        matches = list(DE_WORD.finditer(row["de"]))
        if len(matches) != 1:
            continue
        match = matches[0]
        key = GERMAN.index(match.group(1).lower())
        if english_colors(row["en"]) != [ENGLISH[key]]:
            continue
        new_key = CHANGE[key]
        root = GERMAN[new_key]
        if match.group(1)[0].isupper():
            root = root.capitalize()
        new_de = row["de"][:match.start(1)] + root + row["de"][match.end(1):]
        out.append(dict(index=i, de=new_de, en=row["en"], old=ENGLISH[key], new=ENGLISH[new_key]))
    return out


def count_colors(changed, orig, new):
    old_ok = [english_colors(orig[r["index"]]) == [r["old"]] for r in changed]
    new_ok = [english_colors(s) == [r["new"]] for r, s in zip(changed, new)]
    both = [a and b for a, b in zip(old_ok, new_ok)]
    def clean(s):
        return EN_WORD.sub("#", s.lower()).strip()
    stable = sum(ok and clean(orig[r["index"]]) == clean(p)
                 for r, p, ok in zip(changed, new, both))
    return dict(n=len(both), old=sum(old_ok), new=sum(new_ok), both=sum(both),
                stable=stable, both_ids=[r["index"] for r, ok in zip(changed, both) if ok])


def length_scores(rows, pred, bert=None):
    out = []
    for lo, hi in BINS:
        ids = [i for i, r in enumerate(rows) if lo <= len(r["de"].split()) <= hi]
        y = [pred[i] for i in ids]
        ref = [rows[i]["en"] for i in ids]
        item = dict(min_len=lo, n=len(ids), bleu=bleu(y, ref), length_ratio=length_ratio(y, ref))
        if bert is not None:
            item["bert"] = float(np.mean([bert[i] for i in ids]))
        out.append(item)
    return out


def position_gradient(model, pairs):
    # 每个源词的梯度范数除以该句词均值，再按相对位置分组。
    values = [[] for _ in range(10)]
    per_layer = []
    model.eval()
    for _, src, tgt, lengths in pairs.batches(48):
        probe = {}
        with torch.backends.cudnn.flags(enabled=False):
            logits = model(src, tgt[:, :-1], lengths, probe)
            loss = F.cross_entropy(logits.flatten(0, 1), tgt[:, 1:].reshape(-1),
                                   ignore_index=PAD, reduction="sum")
            params = list(model.encoder.parameters())
            gradients = torch.autograd.grad(loss, [probe["embedding"], *params], allow_unused=True)
        norms = gradients[0].float().norm(dim=-1).detach().cpu().numpy()
        layer_norms = torch.stack([g.float().norm() for g in gradients[1:] if g is not None])
        per_layer.append(float(layer_norms.norm()) / int(tgt[:, 1:].ne(PAD).sum()))
        for sample, length in zip(norms, lengths):
            segment = sample[1:length-1]
            relative = segment / max(1e-12, segment.mean())
            for k, value in enumerate(relative):
                values[int((k+.5)*10 / len(segment))].append(value)
    return dict(bins=[float(np.mean(group)) for group in values], encoder=float(np.mean(per_layer)))


@torch.inference_mode()
def prefix_diagnostic(model, pairs):
    # 每次只纠正首个偏离参考译文的子词，之后继续自由生成。
    outputs, repaired = [""]*len(pairs.rows), [""]*len(pairs.rows)
    sums = Counter()
    for indices, src, y, lengths in pairs.batches(192):
        gold = y[:, 1:]
        state = model.encode(src, lengths)
        best = model.decode(y[:, :-1], state).argmax(-1)
        valid = gold.ne(PAD)
        sums["teacher_right"] += int(((gold == best) & valid).sum())
        sums["total"] += int(valid.sum())
        limit = min(96, max(32, 2 * src.size(1) + 6, gold.size(1)))
        for correct_once, texts in ((False, outputs), (True, repaired)):
            state = model.encode(src, lengths)
            current = src.new_full((len(src), 1), BOS)
            done = torch.zeros(len(src), dtype=torch.bool, device=src.device)
            changed = done.clone()
            seq = []
            for pos in range(limit):
                logits = model.decode(current, state, step=pos)[:, -1]
                logits[:, [PAD, BOS]] = -torch.inf
                choice = logits.argmax(-1)
                if pos < gold.size(1):
                    ref = gold[:, pos]
                    diff = ~changed & ~done & ref.ne(PAD) & choice.ne(ref)
                    if correct_once:
                        choice = torch.where(diff, ref, choice)
                    changed |= diff
                choice = torch.where(done, EOS, choice)
                seq.append(choice)
                done |= choice.eq(EOS)
                current = choice[:, None]
                if pos >= gold.size(1) and pos % 8 == 7 and done.all():
                    break
            tokens = torch.stack(seq, 1)
            if not correct_once:
                sums["free_right"] += int(((gold == tokens[:, :gold.size(1)]) & valid).sum())
                sums["different"] += int(changed.sum())
            for index, sentence in zip(indices, tokens.tolist()):
                texts[index] = pairs.tgt.decode(sentence)
    return dict(teacher_accuracy=sums["teacher_right"]/sums["total"],
                free_accuracy=sums["free_right"]/sums["total"],
                changed=sums["different"], base_bleu=bleu(outputs, pairs.refs),
                repaired_bleu=bleu(repaired, pairs.refs))


@torch.inference_mode()
def attention_example(model, vocab, row, device):
    src, tgt = vocab
    x, y = src.encode(row["de"]), tgt.encode(row["en"])
    probe = {}
    model(torch.tensor([x], device=device), torch.tensor([y[:-1]], device=device),
          np.array([len(x)]), probe)
    weights = probe["cross"][0, :, :-1, 1:-1].float()
    return dict(source=src.pieces(x[1:-1]), target=tgt.pieces(y[1:-1]),
                heads=weights.cpu().tolist(), head_mean=weights.mean(0).cpu().tolist())


def score_lengths(device):
    rows = corpus("val")
    refs = [r["en"] for r in rows]
    scorer = make_scorer(device)
    report = {}
    for name in ("gru", "attention", "bigru", "post", "pre"):
        pred = read_json(WORK / "runs" / name / "val.json")
        _, _, f1 = scorer.score(pred, refs)
        report[name] = length_scores(rows, pred, f1.tolist())
        print(name, float(f1.mean()), flush=True)
        save_json(WORK / "lengths.json", report)


def analyze(names, device):
    rows = corpus("val")
    changed = color_pairs(rows)
    ref = [r["en"] for r in rows]
    # 用同一批中等以上长度的句子比较源词梯度。
    subset = [r for r in rows if len(r["de"].split()) >= 12]
    probe_indices = np.random.default_rng(66).choice(len(subset), 192, replace=False)
    small = [subset[i] for i in probe_indices]
    findings = {}
    predictions = {}
    color_outputs = {}
    for name in names:
        path = WORK / "runs" / name
        cached = path / "analysis.json"
        predictions[name] = read_json(path / "val.json")
        if cached.exists():
            findings[name] = read_json(cached)
            color_outputs[name] = read_json(path / "color.json")
            continue
        print("分析", name, flush=True)
        model, cfg = load_model(path / "best.pt", device)
        vocab = codecs(cfg.method, cfg.vocab)
        new = translate(model, Pairs(changed, vocab, device))
        color_outputs[name] = new
        pred = predictions[name]
        summary = dict(length=length_scores(rows, pred), color=count_colors(changed, pred, new),
                       repetition=repetition(pred), ratio=length_ratio(pred, ref),
                       gradient=position_gradient(model, Pairs(small, vocab, device)))
        if name in ("gru", "bigru", "post", "pre"):
            summary["prefix"] = prefix_diagnostic(model, Pairs(rows, vocab, device))
        save_json(path / "color.json", new)
        save_json(cached, summary)
        findings[name] = summary
    cases = []
    for j, r in enumerate(changed):
        i = r["index"]
        cases.append(dict(index=i, src=rows[i]["de"], ref=ref[i], edit=r["de"],
                          old=r["old"], new=r["new"],
                          outputs={n: [predictions[n][i], color_outputs[n][j]] for n in names}))
    save_json(WORK / "colors.json", cases)
    success = {n: set(findings[n]["color"].pop("both_ids")) for n in names}
    candidates = [r for r in cases if r["old"] in ("red", "blue")
                  and r["index"] in success["bigru"] and r["index"] not in success["gru"]
                  and len(r["src"].split()) <= 12]
    example = (candidates or cases)[0]
    maps = {}
    for name in ("attention", "bigru", "post"):
        model, cfg = load_model(WORK / "runs" / name / "best.pt", device)
        maps[name] = attention_example(model, codecs(cfg.method, cfg.vocab), rows[example["index"]], device)
    save_json(WORK / "maps.json", dict(example=example, maps=maps))
    pairs = (("gru", "attention"), ("attention", "bigru"), ("bigru", "post"), ("post", "pre"))
    intervals = {f"{a}/{b}": paired_bleu(predictions[a], predictions[b], ref) for a, b in pairs}
    save_json(WORK / "analysis.json", dict(models=findings, intervals=intervals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(CORE))
    parser.add_argument("--score-lengths", action="store_true")
    parser.add_argument("--students", action="store_true")
    args = parser.parse_args()
    if args.score_lengths:
        score_lengths(device_setup())
    else:
        if args.students:
            # 让蒸馏前后的学生翻译同一批颜色替换句。
            setup = read_json(WORK / "distillation.json")
            names = [setup["student"], setup["teacher"], "distill-1", "distill-0.5",
                     "opus-1", "opus-0.5", "opus-transformer-1", "opus-transformer-0.5"]
            args.models = list(dict.fromkeys([*CORE, *args.models, *names]))
        analyze(args.models, device_setup())

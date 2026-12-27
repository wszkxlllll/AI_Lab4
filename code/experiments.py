"""分阶段比较模型、分词、学习率与蒸馏，所有筛选只读取验证集。"""

import argparse
from dataclasses import replace
from itertools import product
import os
import time

import torch

from data import WORK, Pairs, codecs, corpus, read_json, save_json
from decode import translate
from train import Config, device_setup, load_model, train

RECURRENT = ("gru", "lstm", "attention", "bigru", "additive")
BASE = ("bigru", "post", "gru", "attention", "pre", "lstm", "additive")
VARIANTS = ("pre-rms", "pre-rope", "pre-swiglu", "pre-rms-rope-swiglu")
STAGES = ("base", "architecture", "search", "tokenizer", "strategy", "repeat", "distill",
          "refine", "repeat-distill", "soft", "transfer")


def config(arch):
    return Config(arch, arch, lr=.002 if arch in RECURRENT else .0015)


def log(name):
    return read_json(WORK / "runs" / name / "history.json")


def winner(names):
    records = [log(n) for n in names]
    best = max(records, key=lambda r: r["best_bleu"])
    return Config(**best["config"])


def execute(cfg, device, limit=None):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        available, total = torch.cuda.mem_get_info()
        free = available + torch.cuda.memory_reserved()
        threshold = float(os.getenv("LAB4_FREE_GIB", "6")) * 2**30
        while free < min(threshold, total * .75):
            print("等待可用显存", free // 2**20, flush=True)
            time.sleep(30)
            free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
    return train(cfg, device, limit)


def architecture(device):
    for name in VARIANTS:
        execute(config(name), device)
    # 每个组件先单独与 Pre-LN 比较，再组合其中表现较好的组件。
    reference = log("pre")["best_bleu"]
    chosen = ["pre"] + [n.split("-")[1] for n in VARIANTS[:3] if log(n)["best_bleu"] > reference]
    combined = "-".join(chosen)
    execute(config(combined), device)
    save_json(WORK / "architecture.json", {"combined": combined, "models": list(dict.fromkeys(
        ["post", "pre", *VARIANTS, combined]))})


def grid(arch):
    base = config(arch)
    rates = (.001, .002, .003) if arch == "bigru" else (.0007, .0015, .0025)
    for number, (lr, drop, wd) in enumerate(product(rates, (.1, .2), (.0, .01))):
        candidate = replace(base, lr=lr, drop=drop, wd=wd)
        if candidate != base:
            candidate = replace(candidate, name=f"{arch}-grid-{number:02d}")
        yield candidate


def search(device):
    for arch in ("bigru", "post", "pre"):
        candidates = list(grid(arch))
        scores = {}
        for cfg in candidates:
            result = execute(cfg, device, 6)
            scores[cfg.name] = result["history"][5]["bleu"]
        shortlist = sorted(scores, key=scores.get, reverse=True)[:3]
        for cfg in candidates:
            if cfg.name in shortlist:
                execute(cfg, device)
        best = winner(list(dict.fromkeys([arch] + shortlist)))
        save_json(WORK / f"search-{arch}.json",
                  dict(validation_epoch=6, scores=scores, shortlist=shortlist, selected=best.name))


def tokenizer(device):
    for arch in ("bigru", "pre"):
        for method, size in (("word", 4096), ("bpe", 8192), ("bpe", 16384), ("unigram", 4096)):
            cfg = replace(config(arch), name=f"{arch}-{method}-{size}", method=method, vocab=size)
            execute(cfg, device)


def strategy(device):
    for arch in ("bigru", "pre"):
        base = config(arch)
        for schedule in ("fixed", "inverse"):
            execute(replace(base, name=f"{arch}-{schedule}", schedule=schedule), device)
        for eps in (0., .05):
            execute(replace(base, name=f"{arch}-smooth-{eps:g}", smooth=eps), device)


def repeat(device):
    selected = winner(read_json(WORK / "architecture.json")["models"])
    names = list(dict.fromkeys(["gru", "attention", "bigru", "post", "pre", selected.name]))
    for seed in (88, 99):
        for name in names:
            execute(replace(config(name), name=f"{name}-s{seed}", seed=seed), device)
    save_json(WORK / "repeats.json", names)


def distill(device):
    names = read_json(WORK / "architecture.json")["models"]
    names += [read_json(WORK / f"search-{a}.json")["selected"] for a in ("post", "pre")]
    teacher = winner(names)
    student = winner(["bigru", read_json(WORK / "search-bigru.json")["selected"]])
    generated = f"teacher-{teacher.name}.json"
    if not (WORK / generated).exists():
        model, cfg = load_model(WORK / "runs" / teacher.name / "best.pt", device)
        pairs = Pairs(corpus("train"), codecs(cfg.method, cfg.vocab), device)
        save_json(WORK / generated, translate(model, pairs, beam=4))
        del model
    for ratio in (1., .5):
        cfg = replace(student, name=f"distill-{ratio:g}", teacher=generated, mixture=ratio)
        execute(cfg, device)
    save_json(WORK / "distillation.json", dict(teacher=teacher.name, student=student.name))


def refine(device):
    # 固定一次对照的学习率，再单独检查训练轮数和前缀替换。
    execute(replace(config("bigru"), name="bigru-lr15", lr=.0015), device)
    for seed in (88, 99):
        execute(replace(config("pre-rope"), name=f"pre-rope-s{seed}", seed=seed), device)
    chosen = winner(read_json(WORK / "architecture.json")["models"])
    execute(replace(chosen, name="prefix-sampling", sampling=.15), device)
    execute(replace(chosen, name="combined-drop10", drop=.1), device)
    for arch, label in ((chosen, "transformer"), (config("bigru"), "rnn")):
        execute(replace(arch, name=f"long-{label}", epochs=36), device)
        execute(replace(arch, name=f"long-{label}-drop25", epochs=36, drop=.25), device)
    save_json(WORK / "refine.json", dict(reference=chosen.name))


def repeat_distill(device):
    # 三组共用同一份教师译文，只改变学生的随机种子。
    student = read_json(WORK / "distillation.json")["student"]
    groups = [student, "distill-1", "distill-0.5"]
    if (WORK / "runs" / "opus-0.5" / "history.json").exists():
        groups.extend(["opus-1", "opus-0.5"])
    for seed in (88, 99):
        for name in groups:
            cfg = Config(**log(name)["config"])
            execute(replace(cfg, name=f"{name}-s{seed}", seed=seed), device)


def soft_distill(device):
    selection = read_json(WORK / "distillation.json")
    student = Config(**log(selection["student"])["config"])
    for temperature in (1, 2):
        execute(replace(student, name=f"soft-t{temperature}", soft_teacher=selection["teacher"],
                        temperature=temperature), device)


def transfer(device):
    # 用相同的教师译文，观察换成 Transformer 学生后的变化。
    if not (WORK / "teacher-opus.json").exists():
        raise FileNotFoundError("请先运行 teacher.py 生成训练集译文")
    name = read_json(WORK / "distillation.json")["teacher"]
    student = Config(**log(name)["config"])
    for ratio in (1., .5):
        execute(replace(student, name=f"opus-transformer-{ratio:g}",
                        teacher="teacher-opus.json", mixture=ratio), device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", choices=STAGES, nargs="+")
    args = parser.parse_args()
    device = device_setup()
    functions = dict(architecture=architecture, search=search, tokenizer=tokenizer,
                     strategy=strategy, repeat=repeat, distill=distill, refine=refine,
                     transfer=transfer)
    functions["repeat-distill"] = repeat_distill
    functions["soft"] = soft_distill
    for stage in args.stages:
        print("开始", stage, flush=True)
        if stage == "base":
            for arch in BASE:
                execute(config(arch), device)
            from analysis import analyze

            analyze(BASE, device)
        else:
            functions[stage](device)
        print("完成", stage, flush=True)


if __name__ == "__main__":
    main()

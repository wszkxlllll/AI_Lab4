"""额外比较预训练的德英专用教师。用其生成的英文句子训练同一个学生。"""

import argparse
from dataclasses import replace
import hashlib
import math

from huggingface_hub import hf_hub_download
import numpy as np
import torch
from transformers import GenerationConfig, MarianConfig, MarianMTModel, MarianTokenizer

from data import WORK, corpus, read_json, save_json
from decode import bleu
from experiments import execute, log
from train import Config, device_setup

FOLDER = WORK / "opus"
REPO = "Helsinki-NLP/opus-mt-de-en"
REV = "1a922f3b32a8e809e17a47d4b32142d8105924e5"


def load_teacher(device):
    files = ("config.json", "generation_config.json", "source.spm", "target.spm",
             "tokenizer_config.json", "vocab.json", "pytorch_model.bin")
    for name in files:
        if not (FOLDER / name).exists():
            hf_hub_download(REPO, name, revision=REV, local_dir=FOLDER)
    path = FOLDER / "pytorch_model.bin"
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != "e743c3070f61f477cb62fe95ef2c9be2e77f3e488cb6b8030ff8a19e8295c87d":
        raise ValueError("德英教师权重不完整")
    model = MarianMTModel(MarianConfig.from_pretrained(FOLDER))
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.setdefault("lm_head.weight", state["model.shared.weight"])
    model.load_state_dict(state)
    model.generation_config = GenerationConfig.from_pretrained(FOLDER)
    return model.to(device), MarianTokenizer.from_pretrained(FOLDER)


@torch.inference_mode()
def generate(model, tokenizer, rows, device, width):
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["de"]))
    output = [""] * len(rows)
    for start in range(0, len(rows), 64):
        ids = order[start:start + 64]
        batch = tokenizer([rows[i]["de"] for i in ids], padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            predicted = model.generate(**batch, max_new_tokens=80, num_beams=width)
        for i, text in zip(ids, tokenizer.batch_decode(predicted, skip_special_tokens=True)):
            output[i] = text.strip()
        if len(rows) > 2000 and start % 3200 == 0:
            print("教师翻译进度", start, len(rows), flush=True)
    return output


def adapt(model, tokenizer, training, validation, device):
    # 先在德英训练句上微调，只按验证集生成质量选轮次。
    src = tokenizer([r["de"] for r in training])["input_ids"]
    tgt = tokenizer(text_target=[r["en"] for r in training])["input_ids"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=device.type == "cuda")
    batches = math.ceil(len(src) / 64)
    refs = [r["en"] for r in validation]
    scores = []
    for epoch in range(4):
        rng = np.random.default_rng(66 + epoch)
        order = rng.permutation(len(src))
        order = sorted(order, key=lambda i: len(src[i]))
        groups = [order[i:i+64] for i in range(0, len(order), 64)]
        rng.shuffle(groups)
        model.train()
        for j, group in enumerate(groups):
            step = epoch * batches + j + 1
            factor = min(step / 100, (4*batches-step+1) / (4*batches-100))
            optimizer.param_groups[0]["lr"] = 3e-5 * factor
            batch = tokenizer.pad({"input_ids": [src[i] for i in group]},
                                  padding=True, return_tensors="pt").to(device)
            width = max(len(tgt[i]) for i in group)
            labels = torch.tensor([tgt[i] + [-100]*(width-len(tgt[i])) for i in group], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**batch, labels=labels, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        pred = generate(model, tokenizer, validation, device, 1)
        score = bleu(pred, refs)
        print("微调轮次", epoch+1, "验证集 BLEU-4", score, flush=True)
        if not scores or score > max(scores):
            torch.save(model.state_dict(), FOLDER / "adapted.pt")
            save_json(FOLDER / "adapted-val.json", pred)
        scores.append(score)
    return scores


def prepare(device, initial_only=False):
    torch.manual_seed(66)
    model, tokenizer = load_teacher(device)
    valid = corpus("val")
    refs = [row["en"] for row in valid]
    original = FOLDER / ("direct-val.json" if initial_only else "base-val.json")
    if not original.exists():
        save_json(original, generate(model, tokenizer, valid, device, 1))
    zero = bleu(read_json(original), refs)
    print("预训练教师验证 BLEU-4", zero, flush=True)
    if initial_only:
        return
    training = corpus("train")
    history = FOLDER / "adaptation.json"
    if not history.exists():
        save_json(history, adapt(model, tokenizer, training, valid, device))
    scores = read_json(history)
    if max(scores) > zero:
        model.load_state_dict(torch.load(FOLDER / "adapted.pt", map_location="cpu", weights_only=True))
    beam = generate(model, tokenizer, valid, device, 4)
    beam_score = bleu(beam, refs)
    width = 4 if beam_score > max(zero, *scores) else 1
    best = max(zero, beam_score, *scores)
    student = read_json(WORK / "distillation.json")["student"]
    reference = log(student)["best_bleu"]
    save_json(WORK / "teacher.json", dict(direct=zero, adapted=scores, width=width, beam4=beam_score,
              best=best, params=sum(p.numel() for p in model.parameters()), student=student))
    print("教师验证 BLEU-4", best, "原学生", reference, flush=True)
    path = WORK / "teacher-opus.json"
    if best > max(reference, log(read_json(WORK / "distillation.json")["teacher"])["best_bleu"]) and not path.exists():
        save_json(path, generate(model, tokenizer, training, device, width))


def students(device):
    settings = read_json(WORK / "teacher.json")
    cfg = Config(**log(settings["student"])["config"])
    if not (WORK / "teacher-opus.json").exists():
        return
    for ratio in (1., .5):
        execute(replace(cfg, name=f"opus-{ratio:g}", teacher="teacher-opus.json", mixture=ratio), device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    device = device_setup()
    prepare(device, args.initial)
    if not args.initial:
        students(device)

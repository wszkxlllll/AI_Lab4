"""训练一个翻译模型，按验证集整句翻译的 BLEU-4 选权重。"""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import PAD, WORK, Pairs, codecs, corpus, read_json, save_json
from decode import bleu, translate
from recurrent import Recurrent
from transformer import Transformer


@dataclass(frozen=True)
class Config:
    name: str
    arch: str
    method: str = "bpe"
    vocab: int = 4096
    seed: int = 66
    epochs: int = 24
    batch: int = 256
    lr: float = 0.0015
    drop: float = 0.2
    wd: float = 0.01
    smooth: float = 0.1
    schedule: str = "cosine"
    warmup: float = 0.08
    clip: float = 1.
    mixture: float = 0.
    teacher: str = ""
    interval: int = 3
    sampling: float = 0.
    soft_teacher: str = ""
    temperature: float = 2.
    soft_weight: float = .5


def device_setup():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    capacity = torch.cuda.get_device_properties(0).total_memory
    default_limit = min(.9, 9.5 * 2**30 / capacity)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv("LAB4_GPU_FRACTION", default_limit)), 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda:0")


def make_model(cfg):
    if cfg.arch in ("gru", "lstm", "attention", "bigru", "additive"):
        return Recurrent(cfg.arch, cfg.vocab, cfg.drop)
    return Transformer(cfg.vocab, cfg.drop, cfg.arch)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**ckpt["config"])
    model = make_model(cfg)
    model.load_state_dict(ckpt["weights"])
    return model.to(device).eval(), cfg


def lr_at(cfg, step, steps):
    if cfg.schedule == "fixed":
        return cfg.lr
    warm = max(1, round(steps * cfg.warmup))
    if step <= warm:
        return cfg.lr * step / warm
    if cfg.schedule == "inverse":
        return cfg.lr * math.sqrt(warm / step)
    progress = (step - warm) / (steps - warm)
    return cfg.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)


def checkpoint(path, cfg, model, epoch, **extra):
    tmp = path.with_suffix(".partial")
    torch.save(dict(config=asdict(cfg), weights=model.state_dict(), epoch=epoch, **extra), tmp)
    tmp.replace(path)


@lru_cache(maxsize=2)
def training_data(method, vocab, device, teacher):
    tokens = codecs(method, vocab)
    texts = read_json(WORK / teacher) if teacher else None
    return (Pairs(corpus("train"), tokens, device, targets=texts),
            Pairs(corpus("val"), tokens, device))


def run_epoch(model, pairs, cfg, epoch, optimizer=None, teacher=None):
    training = optimizer is not None
    model.train(training)
    device = pairs.device
    nbatches = math.ceil(len(pairs.rows) / cfg.batch)
    counts = torch.zeros(3, device=device)
    norms = []
    seed = cfg.seed * 1000 + epoch if training else None
    with torch.set_grad_enabled(training):
        for i, (_, src, y, lengths) in enumerate(pairs.batches(cfg.batch, seed, cfg.mixture if training else 0)):
            if training:
                optimizer.zero_grad(set_to_none=True)
                lr = lr_at(cfg, (epoch - 1) * nbatches + i + 1, cfg.epochs * nbatches)
                for group in optimizer.param_groups:
                    group["lr"] = lr
            labels = y[:, 1:].reshape(-1)
            prefix = y[:, :-1]
            if training and cfg.sampling and epoch > 4:
                # 单独退出混合精度作用域，避免训练沿用预测时的无梯度权重。
                rate = cfg.sampling * (epoch - 4) / (cfg.epochs - 4)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                    enabled=src.is_cuda, cache_enabled=False):
                    predicted = model(src, prefix, lengths)[:, :-1].argmax(-1)
                    use = torch.rand_like(predicted, dtype=torch.float32) < rate
                    prefix = prefix.clone()
                    prefix[:, 1:] = torch.where(use & prefix[:, 1:].ne(PAD),
                                                predicted, prefix[:, 1:])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=src.is_cuda):
                logits = model(src, prefix, lengths).flatten(0, 1)
                logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
                nll = F.nll_loss(logp, labels, ignore_index=PAD, reduction="sum")
                mask = labels.ne(PAD)
                count = mask.sum()
                loss = nll / count
                if training and cfg.smooth:
                    soft = -(logp.mean(-1) * mask).sum() / count
                    loss = loss * (1 - cfg.smooth) + cfg.smooth * soft
                if training and teacher is not None:
                    # 两个模型在相同英文前缀下预测下一词，填充位置不参与蒸馏。
                    t = cfg.temperature
                    with torch.no_grad():
                        scores = teacher(src, prefix, lengths).flatten(0, 1)
                        distribution = F.softmax(scores.float() / t, dim=-1)
                    student = F.log_softmax(logits.float() / t, dim=-1)
                    distance = F.kl_div(student, distribution, reduction="none").sum(-1)
                    kd = t * t * (distance * mask).sum() / count
                    loss = loss * (1 - cfg.soft_weight) + cfg.soft_weight * kd
            if training:
                loss.backward()
                if cfg.sampling and i == 0 and any(p.grad is None for p in model.parameters()):
                    raise RuntimeError("前缀替换后存在未收到梯度的参数")
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                norms.append(norm.detach())
                optimizer.step()
            counts[0] += nll.detach()
            counts[1] += count
            counts[2] += loss.detach() * count
    total, n, objective = counts.tolist()
    if not math.isfinite(total + objective):
        raise FloatingPointError(f"{cfg.name} 第 {epoch} 轮损失异常")
    row = dict(nll=total/n, tokens=int(n), objective=objective/n)
    if training:
        g = torch.stack(norms).cpu().numpy()
        if not np.isfinite(g).all():
            raise FloatingPointError("梯度异常")
        row.update(lr=lr, gradient=float(np.median(g)), clip_rate=float((g > cfg.clip).mean()),
                   gradient_p95=float(np.quantile(g, .95)))
    return row


def train(cfg, device, stop=None):
    work = WORK / "runs" / cfg.name
    work.mkdir(parents=True, exist_ok=True)
    progress = work / "history.json"
    stop = cfg.epochs if stop is None else min(stop, cfg.epochs)
    if progress.exists():
        record = read_json(progress)
        if Config(**record["config"]) != cfg:
            raise ValueError(f"{cfg.name} 已用于另一组参数")
        if len(record["history"]) >= stop:
            return record
    training, valid = training_data(cfg.method, cfg.vocab, device, cfg.teacher)
    teacher = None
    if cfg.soft_teacher:
        teacher, teacher_cfg = load_model(WORK / "runs" / cfg.soft_teacher / "best.pt", device)
        if (teacher_cfg.method, teacher_cfg.vocab) != (cfg.method, cfg.vocab):
            raise ValueError("逐词蒸馏要求相同的分词器和词表")
        teacher.requires_grad_(False)
    torch.manual_seed(cfg.seed)
    model = make_model(cfg).to(device)
    groups = [dict(params=[p for p in model.parameters() if (p.ndim > 1) == decay],
                   weight_decay=cfg.wd if decay else 0.) for decay in (True, False)]
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr, betas=(.9, .98), fused=device.type == "cuda")
    params = sum(p.numel() for p in model.parameters())
    record = dict(config=asdict(cfg), params=params, history=[], best_bleu=-1., best_epoch=0)
    last = work / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if Config(**state["config"]) != cfg:
            raise ValueError(cfg.name)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        record = state["record"]
        del state
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(cfg.name, params, "parameters", flush=True)
    for epoch in range(len(record["history"]) + 1, stop + 1):
        torch.manual_seed(cfg.seed + 10000 * epoch)
        start = time.perf_counter()
        training_stats = run_epoch(model, training, cfg, epoch, optimizer, teacher)
        seconds = time.perf_counter() - start
        val = run_epoch(model, valid, cfg, epoch)
        row = dict(epoch=epoch, train=training_stats, val=val, seconds=seconds,
                   tokens_sec=training_stats["tokens"]/seconds)
        if epoch % cfg.interval == 0 or epoch == cfg.epochs or epoch == stop:
            pred = translate(model, valid)
            score = bleu(pred, valid.refs)
            row["bleu"] = score
            if score > record["best_bleu"]:
                record.update(best_epoch=epoch, best_bleu=score)
                checkpoint(work / "best.pt", cfg, model, epoch)
                save_json(work / "val.json", pred)
            if epoch >= cfg.epochs - 2*cfg.interval and epoch % cfg.interval == 0:
                checkpoint(work / f"epoch-{epoch}.pt", cfg, model, epoch)
        record["history"].append(row)
        if device.type == "cuda":
            record["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
        checkpoint(last, cfg, model, epoch, optimizer=optimizer.state_dict(), record=record)
        save_json(progress, record)
        metric = f"BLEU {row['bleu']:.2f}" if "bleu" in row else ""
        print(f"{cfg.name} {epoch:2d}/{cfg.epochs} {training_stats['nll']:.3f} / "
              f"{val['nll']:.3f} {metric} {seconds:.2f}s "
              f"{record.get('peak_mib', 0)} MiB", flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按给定配置训练一个翻译模型")
    parser.add_argument("config", type=Path)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    train(Config(**read_json(args.config)), device_setup(), args.stop)

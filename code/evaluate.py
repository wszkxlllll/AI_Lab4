"""固定验证集选择，按同一套指标计算测试成绩。"""

import hashlib
import time

import numpy as np
import torch
from sacrebleu.metrics import BLEU

from analysis import CORE, length_scores
from data import BOS, EOS, WORK, Pairs, codecs, corpus, read_json, save_json
from decode import translate
from metrics import evaluate, make_scorer, paired_bleu
from train import device_setup, load_model


def freeze():
    choice = read_json(WORK / "selection.json")
    distillation = read_json(WORK / "distillation.json")
    records = {}
    names = list(dict.fromkeys([*CORE, *read_json(WORK / "architecture.json")["models"],
                                 distillation["student"], distillation["teacher"],
                                 "distill-1", "distill-0.5"]))
    for name in ("soft-t1", "soft-t2", "opus-1", "opus-0.5",
                 "opus-transformer-1", "opus-transformer-0.5"):
        if (WORK / "runs" / name / "history.json").is_file():
            names.append(name)
    for name in names:
        history = read_json(WORK / "runs" / name / "history.json")
        records[name] = dict(name=name, weights="best", beam=1, alpha=0., bleu=history["best_bleu"])
    for family, entry in choice.items():
        records[f"selected-{family}"] = {k: entry[k] for k in ("name", "weights", "beam", "alpha", "bleu")}
    for item in records.values():
        path = WORK / "runs" / item["name"] / (item["weights"] + ".pt")
        with path.open("rb") as stream:
            item["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    path = WORK / "frozen.json"
    selection = dict(models=records, primary=max(choice, key=lambda k: choice[k]["bleu"]))
    if (WORK / "teacher.json").exists():
        teacher = read_json(WORK / "teacher.json")
        adapted = max(teacher["adapted"]) > teacher["direct"]
        file = WORK / "opus" / ("adapted.pt" if adapted else "pytorch_model.bin")
        with file.open("rb") as stream:
            teacher["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        selection["external"] = teacher
    if path.exists() and read_json(path) != selection:
        raise ValueError("已有评估记录与本次选择不同，请检查配置和权重")
    save_json(path, selection)
    return records


@torch.inference_mode()
def speed(model, data):
    # 对相同的输入固定生成 16 步，排除译文长度差异。
    results = {}
    fixed = np.flatnonzero(data.lx >= 16)[:64]
    xfull = data.x[torch.as_tensor(fixed, device=data.device), :16]
    for batch in (1, 64):
        x = xfull[:batch, :16].clone()
        x[:, -1] = EOS
        lengths = np.full(batch, 16)
        def generate():
            state = model.encode(x, lengths)
            word = x.new_full((batch, 1), BOS)
            for step in range(16):
                word = model.decode(word, state, step=step).argmax(-1)
        def sync():
            if x.is_cuda:
                torch.cuda.synchronize()

        trials = []
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            for _ in range(3):
                generate()
            for _ in range(9):
                sync()
                start = time.perf_counter()
                generate()
                sync()
                trials.append(1000 * (time.perf_counter() - start))
        results[str(batch)] = dict(median_ms=float(np.median(trials)), times=trials)
    return results


def chosen_examples(rows, pred, f1):
    metric = BLEU(effective_order=True)
    scores = np.array([metric.sentence_score(p, [r["en"]]).score for p, r in zip(pred, rows)])
    mask = [i for i, r in enumerate(rows) if len(r["en"].split()) >= 8]
    high_semantic = sorted(mask, key=lambda i: (scores[i] - 100*f1[i], i))
    return [dict(index=i, source=rows[i]["de"], reference=rows[i]["en"], output=pred[i],
                 sentence_bleu=scores[i], bert=f1[i]) for i in high_semantic[:5]]


def main():
    device = device_setup()
    frozen = freeze()
    rows = corpus("test")
    folder = WORK / "test"
    folder.mkdir(exist_ok=True)
    predictions = {}
    refs = [r["en"] for r in rows]
    times = {}
    for role, entry in frozen.items():
        name, weights = entry["name"], entry["weights"]
        path = folder / f"{role}.json"
        if path.exists():
            run = read_json(path)
        else:
            model, cfg = load_model(WORK / "runs" / name / f"{weights}.pt", device)
            pairs = Pairs(rows, codecs(cfg.method, cfg.vocab), device)
            start = time.perf_counter()
            preds = translate(model, pairs, entry["beam"], entry["alpha"])
            run = dict(output=preds, elapsed=time.perf_counter()-start,
                       params=sum(p.numel() for p in model.parameters()))
            if role in ("gru", "bigru", "post", "pre"):
                run["speed"] = speed(model, pairs)
            save_json(path, run)
            del model
        predictions[role] = run["output"]
        times[role] = {k: v for k, v in run.items() if k != "output"}
        print("已生成", role, flush=True)

    selection = read_json(WORK / "frozen.json")
    if "external" in selection:
        from teacher import generate, load_teacher

        entry = selection["external"]
        path = folder / "opus-teacher.json"
        if not path.exists():
            model, tokenizer = load_teacher(device)
            if max(entry["adapted"]) > entry["direct"]:
                model.load_state_dict(torch.load(WORK / "opus" / "adapted.pt",
                                                 map_location="cpu", weights_only=True))
            start = time.perf_counter()
            preds = generate(model, tokenizer, rows, device, entry["width"])
            save_json(path, dict(output=preds, elapsed=time.perf_counter() - start))
            del model
        run = read_json(path)
        predictions["opus-teacher"] = run["output"]
        times["opus-teacher"] = dict(elapsed=run["elapsed"], params=entry["params"])
        if device.type == "cuda":
            torch.cuda.empty_cache()

    scorer = make_scorer(device)
    scores = {}
    for role, pred in predictions.items():
        score_path = folder / f"{role}-metrics.json"
        if not score_path.exists():
            metrics, each = evaluate(pred, refs, scorer)
            save_json(score_path, dict(metrics=metrics, each=each))
        record = read_json(score_path)
        scores[role] = dict(**record["metrics"], **times[role])
        f1 = record["each"]["bert"]
        scores[role]["length"] = length_scores(rows, pred, f1)
        if role in CORE or role.startswith("selected-"):
            scores[role]["examples"] = chosen_examples(rows, pred, f1)
        print(role, record["metrics"], flush=True)

    distillation = read_json(WORK / "distillation.json")
    student = distillation["student"]
    pairs = [("gru", "attention"), ("attention", "bigru"), ("bigru", "post"),
             ("post", "pre"), ("selected-rnn", "selected-transformer"),
             (student, "distill-1"), (student, "distill-0.5")]
    pairs.extend((student, name) for name in ("soft-t1", "soft-t2", "opus-1", "opus-0.5")
                 if name in predictions)
    pairs.extend((distillation["teacher"], name)
                 for name in ("opus-transformer-1", "opus-transformer-0.5")
                 if name in predictions)
    # 固定学生和训练方式，直接比较两个教师。
    pairs.extend((f"distill-{ratio}", f"opus-{ratio}") for ratio in ("1", "0.5")
                 if f"opus-{ratio}" in predictions)
    intervals = {f"{a}/{b}": paired_bleu(predictions[a], predictions[b], refs) for a, b in pairs}
    save_json(WORK / "scores.json", dict(scores=scores, intervals=intervals))


if __name__ == "__main__":
    main()

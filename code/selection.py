"""比较验证集上的权重平均、搜索宽度和长度惩罚。"""

import time

import torch

from data import WORK, Pairs, codecs, corpus, read_json, save_json
from decode import translate_grid, bleu
from experiments import RECURRENT
from metrics import length_ratio, repetition
from train import device_setup, load_model


def average_weights(folder):
    paths = sorted(folder.glob("epoch-*.pt"))
    if not paths:
        raise ValueError(f"{folder} 缺少可平均的权重")
    ckpt = torch.load(paths[0], map_location="cpu", weights_only=True)
    state = ckpt["weights"]
    for path in paths[1:]:
        extra = torch.load(path, map_location="cpu", weights_only=True)
        for key, tensor in state.items():
            tensor.add_(extra["weights"][key])
    for tensor in state.values():
        tensor.div_(len(paths))
    ckpt["epoch"] = [int(p.stem.split("-")[1]) for p in paths]
    tmp = folder / "average.tmp"
    torch.save(ckpt, tmp)
    tmp.replace(folder / "average.pt")


def candidates():
    pool = {"rnn": [], "transformer": [], "extra": [], "students": []}
    for file in sorted((WORK / "runs").glob("*/history.json")):
        record = read_json(file)
        cfg = record["config"]
        if len(record["history"]) != cfg["epochs"] or cfg["seed"] != 66:
            continue
        category = "rnn" if cfg["arch"] in RECURRENT else "transformer"
        if cfg["mixture"] or cfg.get("soft_teacher"):
            category = "students"
        elif cfg["vocab"] != 4096 or cfg["method"] != "bpe":
            category = "extra"
        pool[category].append((record["best_bleu"], cfg["name"]))
    # 学生在贪心解码和束搜索下的排名有变化，逐一比较所有蒸馏方式。
    students = pool.pop("students")
    chosen = {group: [name for _, name in sorted(items, reverse=True)[:3]]
              for group, items in pool.items()}
    chosen["extra"].extend(name for _, name in sorted(students, reverse=True))
    return {group: names for group, names in chosen.items() if names}


def measure(model, data, name, weights, beam, penalties):
    start = time.perf_counter()
    outputs = translate_grid(model, data, beam, penalties)
    elapsed = time.perf_counter() - start
    for alpha, output in outputs.items():
        item = dict(name=name, weights=weights, beam=beam, alpha=alpha,
                    bleu=bleu(output, data.refs), grid_seconds=elapsed, repetition=repetition(output),
                    ratio=length_ratio(output, data.refs))
        print(name, weights, beam, alpha, round(item["bleu"], 3), flush=True)
        yield item


def search(group, names, device):
    path = WORK / f"decode-{group}.json"
    results = [r for r in read_json(path) if r["name"] in names] if path.exists() else []
    tested = {(r["name"], r["weights"], r["beam"], r["alpha"]) for r in results}
    for name in names:
        folder = WORK / "runs" / name
        average_weights(folder)
        for weights in ("best", "average"):
            if (name, weights, 1, 0.) in tested:
                continue
            model, cfg = load_model(folder / f"{weights}.pt", device)
            data = Pairs(corpus("val"), codecs(cfg.method, cfg.vocab), device)
            results.extend(measure(model, data, name, weights, 1, [0.]))
            save_json(path, results)
    # 各候选都选出自己的权重，再比较搜索参数。
    for name in names:
        single = [r for r in results if r["name"] == name and r["beam"] == 1]
        weights = max(single, key=lambda r: r["bleu"])["weights"]
        model, cfg = load_model(WORK / "runs" / name / f"{weights}.pt", device)
        data = Pairs(corpus("val"), codecs(cfg.method, cfg.vocab), device)
        for beam in (2, 4, 6, 8):
            penalties = [a for a in (0., .4, .6, .8, 1.) if (name, weights, beam, a) not in tested]
            if penalties:
                results.extend(measure(model, data, name, weights, beam, penalties))
                save_json(path, results)
    save_json(path, results)
    return max(results, key=lambda r: r["bleu"])


def main():
    device = device_setup()
    choice = {category: search(category, names, device) for category, names in candidates().items()}
    save_json(WORK / "selection.json", choice)


if __name__ == "__main__":
    main()

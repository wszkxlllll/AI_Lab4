"""汇总各次实验的设置、验证曲线和运行开销。"""

import platform
import re
import numpy as np
import torch

from data import WORK, corpus, read_json, save_json


def vocabulary(sentences):
    words = [w for text in sentences for w in re.findall(r"[a-z]+", text.lower())]
    return dict(types=len(set(words)), words=len(words), average=len(words)/len(sentences))


def summarize():
    trials = {}
    for file in sorted((WORK / "runs").glob("*/history.json")):
        run = read_json(file)
        history = run["history"]
        config = run["config"]
        row = dict(config=config, params=run["params"], best=run["best_bleu"],
                   epoch=run["best_epoch"], n=len(history), peak_mib=run.get("peak_mib"),
                   time=sum(e["seconds"] for e in history),
                   throughput=sum(e["train"]["tokens"] for e in history) / sum(e["seconds"] for e in history),
                   clip=np.mean([e["train"]["clip_rate"] for e in history]).item(),
                   train=[e["train"]["nll"] for e in history],
                   val=[e["val"]["nll"] for e in history],
                   gradients=[e["train"]["gradient"] for e in history],
                   grad95=[e["train"]["gradient_p95"] for e in history],
                   bleu={e["epoch"]: e["bleu"] for e in history if "bleu" in e})
        trials[config["name"]] = row

    environment = dict(python=platform.python_version(), pytorch=str(torch.__version__),
                       cuda=torch.version.cuda, os=platform.freedesktop_os_release()["PRETTY_NAME"])
    report = dict(runs=trials, environment=environment)
    if (WORK / "distillation.json").exists():
        teacher = read_json(WORK / "distillation.json")["teacher"]
        generated = read_json(WORK / f"teacher-{teacher}.json")
        gold = [row["en"] for row in corpus("train")]
        report["distill_text"] = dict(human=vocabulary(gold), teacher=vocabulary(generated),
                                      identical=sum(a == b for a, b in zip(gold, generated)))
        if (WORK / "teacher-opus.json").exists():
            report["distill_text"]["opus"] = vocabulary(read_json(WORK / "teacher-opus.json"))
    save_json(WORK / "trials.json", report)
    print(len(trials), "次实验，完成全部轮数", sum(r["n"] == r["config"]["epochs"] for r in trials.values()))


if __name__ == "__main__":
    summarize()

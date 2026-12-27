"""按同一解码规则生成译文，保留句子在原数据集中的顺序。"""

import torch
from torch.nn import functional as F
from sacrebleu.metrics import BLEU

from data import PAD, BOS, EOS


def bleu(hyp, ref, order=4):
    return BLEU(max_ngram_order=order, tokenize="13a").corpus_score(hyp, [ref]).score


def reorder(state, idx):
    if isinstance(state, dict):
        return {k: reorder(v, idx) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(reorder(x, idx) for x in state)
    return state.index_select(0, idx)


def greedy(model, src, lengths, limit):
    state = model.encode(src, lengths)
    token = src.new_full((len(src), 1), BOS)
    result = []
    done = torch.zeros_like(token, dtype=torch.bool)
    for pos in range(limit):
        scores = model.decode(token, state, step=pos)[:, -1]
        scores[:, [PAD, BOS]] = -torch.inf
        token = scores.argmax(-1, keepdim=True)
        result.append(token)
        done |= token.eq(EOS)
        if pos % 8 == 7 and done.all():
            break
    return torch.cat(result, 1)


def beam_search(model, src, lengths, limit, beam, penalties):
    # 结束的译文单独保留，未结束的候选继续扩展。
    state = model.encode(src, lengths)
    batch = len(src)
    seq = src.new_full((batch, 1), BOS)
    total = torch.zeros(batch, 1, device=src.device)
    alpha = torch.tensor(penalties, device=src.device)
    finished = torch.full((batch, len(penalties)), -torch.inf, device=src.device)
    result = src.new_full((batch, len(penalties), limit), EOS)
    for pos in range(limit):
        preds = model.decode(seq[:, -1:], state, step=pos)[:, -1].float()
        logp = F.log_softmax(preds, dim=-1).view(batch, -1, preds.size(-1))
        score = total.unsqueeze(-1) + logp
        width = score.shape[1]
        # 同一步候选长度相同，只有比较不同结束时间才需要长度惩罚。
        score[:, :, [PAD, BOS]] = -torch.inf
        ends, choice = score[:, :, EOS].max(1)
        if pos + 1 < limit:
            cutoff = score.flatten(1).topk(beam, dim=-1).values[:, -1]
            ends = ends.masked_fill(ends < cutoff, -torch.inf)
        best = ends[:, None] / (((6 + pos) / 6) ** alpha)
        improved = best > finished
        finished = torch.maximum(finished, best)
        if pos:
            selected = choice + torch.arange(batch, device=src.device) * width
            result[:, :, :pos] = torch.where(improved[:, :, None], seq[selected, None, 1:],
                                              result[:, :, :pos])
        if pos + 1 == limit:
            break
        score[:, :, EOS] = -torch.inf
        total, index = score.flatten(1).topk(beam, dim=1)
        parent = index // preds.size(-1) + torch.arange(batch, device=src.device)[:, None] * width
        idx = parent.flatten()
        state = reorder(state, idx)
        seq = torch.cat((seq[idx], index.reshape(-1, 1) % preds.size(-1)), dim=1)
        if pos % 4 == 3 and (finished >= total[:, :1] / (((5 + limit) / 6) ** alpha)).all():
            break
    return result


@torch.inference_mode()
def translate_grid(model, pairs, beam, penalties, batch=256):
    model.eval()
    output = {a: [""] * len(pairs.rows) for a in penalties}
    for ids, src, _, lengths in pairs.batches(min(batch, max(16, 512 // beam))):
        limit = min(96, max(32, 2 * src.size(1) + 6))
        with torch.autocast(src.device.type, dtype=torch.bfloat16, enabled=src.is_cuda):
            if beam == 1:
                tokens = greedy(model, src, lengths, limit)[:, None, :]
            else:
                tokens = beam_search(model, src, lengths, limit, beam, penalties)
        for idx, sequences in zip(ids, tokens.tolist()):
            for a, ids_out in zip(penalties, sequences):
                output[a][idx] = pairs.tgt.decode(ids_out)
    return output


def translate(model, pairs, beam=1, alpha=0.6, batch=256):
    return translate_grid(model, pairs, beam, [alpha], batch)[alpha]

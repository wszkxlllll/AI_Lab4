"""德英翻译的编码器和解码器。位置表示、归一化和前馈层可独立替换。"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from data import PAD


def angles(dim, limit=512):
    rate = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
    return torch.arange(limit)[:, None] * rate


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout, rotary=False):
        super().__init__()
        self.heads = heads
        self.width = dim // heads
        self.rotary = rotary
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout
        if rotary:
            phase = angles(self.width)
            self.register_buffer("cos", phase.cos(), persistent=False)
            self.register_buffer("sin", phase.sin(), persistent=False)

    def rotate(self, x, pos):
        c = self.cos[pos:pos+x.size(2)].to(x.dtype)
        s = self.sin[pos:pos+x.size(2)].to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.width)).transpose(1, 2)

    def forward(self, x, source=None, valid=None, causal=False, cache=None, pos=0, probe=None):
        q = self.split(self.q(x))
        if source is not None and cache is not None and "kv" in cache:
            k, v = cache["kv"]
        else:
            context = x if source is None else source
            k = self.split(self.k(context))
            v = self.split(self.v(context))
            if self.rotary:
                q, k = self.rotate(q, pos), self.rotate(k, pos)
            if cache is not None:
                if "kv" in cache:
                    old_k, old_v = cache["kv"]
                    k = torch.cat((old_k, k), dim=2)
                    v = torch.cat((old_v, v), dim=2)
                cache["kv"] = (k, v)
        # 训练使用融合算子。提取热图时显式计算注意力权重。
        if probe is None:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=valid, dropout_p=self.dropout if self.training else 0.,
                is_causal=causal,
            )
        else:
            score = q @ k.transpose(-1, -2) / math.sqrt(self.width)
            if valid is not None:
                score = score.masked_fill(~valid, -torch.inf)
            if causal:
                past = torch.ones(score.shape[-2:], dtype=torch.bool, device=x.device).tril()
                score = score.masked_fill(~past, -torch.inf)
            weight = score.softmax(-1)
            probe["cross" if source is not None else "self"] = weight
            attended = F.dropout(weight, self.dropout, self.training) @ v
        return self.out(attended.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim, gated, drop):
        super().__init__()
        width = 680 if gated else 1024
        self.up = nn.Linear(dim, width)
        self.gate = nn.Linear(dim, width) if gated else None
        self.dropout = nn.Dropout(drop)
        self.down = nn.Linear(width, dim)

    def forward(self, x):
        value = self.up(x)
        y = F.relu(value) if self.gate is None else value * F.silu(self.gate(x))
        return self.down(self.dropout(y))


class Block(nn.Module):
    def __init__(self, dim, heads, dropout, decoder, pre, norm, rotary, gated):
        super().__init__()
        self.pre = pre
        self.self_attn = Attention(dim, heads, dropout, rotary)
        self.cross = Attention(dim, heads, dropout) if decoder else None
        self.ff = FeedForward(dim, gated, dropout)
        self.norms = nn.ModuleList(norm(dim, eps=1e-5) for _ in range(3 if decoder else 2))
        self.residual_drop = nn.Dropout(dropout)

    def residual(self, x, layer, norm, **kwargs):
        change = layer(norm(x) if self.pre else x, **kwargs)
        y = x + self.residual_drop(change)
        return y if self.pre else norm(y)

    def forward(self, x, valid, memory=None, cache=None, pos=0, probe=None):
        # 增量生成时缓存里只有当前及更早的词，整句训练时需要因果掩码。
        decode = self.cross is not None
        x = self.residual(x, self.self_attn, self.norms[0],
                          valid=None if decode else valid, causal=decode and cache is None,
                          cache=None if cache is None else cache["self"], pos=pos, probe=probe)
        if decode:
            x = self.residual(x, self.cross, self.norms[1], source=memory,
                              valid=valid, cache=None if cache is None else cache["cross"], probe=probe)
        return self.residual(x, self.ff, self.norms[-1])


class Transformer(nn.Module):
    def __init__(self, vocab, dropout, variant="post"):
        super().__init__()
        flags = variant.split("-")
        self.dim = 256
        pre = "post" not in flags
        rotary = "rope" in flags
        norm = nn.RMSNorm if "rms" in flags else nn.LayerNorm
        self.source = nn.Embedding(vocab, self.dim, padding_idx=PAD)
        self.target = nn.Embedding(vocab, self.dim, padding_idx=PAD)
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.drop = nn.Dropout(dropout)
        phase = angles(self.dim)
        position = torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
        self.register_buffer("pe", None if rotary else position, persistent=False)

        def stack(decoder):
            return nn.ModuleList(Block(self.dim, 4, dropout, decoder, pre, norm, rotary,
                                       "swiglu" in flags) for _ in range(3))

        self.encoder, self.decoder = stack(False), stack(True)
        self.enc_norm = norm(self.dim, eps=1e-5) if pre else nn.Identity()
        self.dec_norm = norm(self.dim, eps=1e-5) if pre else nn.Identity()
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for embed in (self.source, self.target):
            nn.init.normal_(embed.weight, std=self.dim ** -0.5)
            with torch.no_grad():
                embed.weight[PAD].zero_()

    def embed(self, layer, ids, start=0):
        x = layer(ids) * math.sqrt(self.dim)
        if self.pe is not None:
            x = x + self.pe[start:start+ids.size(1)]
        return self.drop(x)

    def encode(self, src, lengths, probe=None):
        x = self.embed(self.source, src)
        if probe is not None:
            probe["embedding"] = x
        valid = src.ne(PAD)[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, valid)
        return {"memory": self.enc_norm(x), "valid": valid}

    def decode(self, tgt, state, probe=None, step=None):
        x = self.embed(self.target, tgt, step or 0)
        for i, layer in enumerate(self.decoder):
            cache = None
            if step is not None:
                cache = state.setdefault(i, {"self": {}, "cross": {}})
            x = layer(x, state["valid"], state["memory"], cache, step or 0, probe)
        return F.linear(self.dec_norm(x), self.target.weight, self.bias)

    def forward(self, src, tgt, lengths, probe=None):
        return self.decode(tgt, self.encode(src, lengths, probe), probe)

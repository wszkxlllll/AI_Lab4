"""两层循环编码器和解码器，可选双向编码和注意力。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import PAD


class Recurrent(nn.Module):
    def __init__(self, kind, vocab, dropout):
        super().__init__()
        self.kind = kind
        self.bi = kind in ("bigru", "additive")
        self.attends = kind in ("attention", "bigru", "additive")
        dim, h = 256, (440 if kind == "lstm" else 512)
        cell = nn.LSTM if kind == "lstm" else nn.GRU
        self.source = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.target = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.encoder = cell(dim, h // 2 if self.bi else h, 2, batch_first=True,
                            dropout=dropout, bidirectional=self.bi)
        self.decoder = cell(dim, h, 2, batch_first=True, dropout=dropout)
        if self.bi:
            self.bridge = nn.ModuleList([nn.Linear(h, h) for _ in range(2)])
        if kind == "additive":
            self.q = nn.Linear(h, 64, bias=False)
            self.k = nn.Linear(h, 64, bias=False)
            self.energy = nn.Linear(64, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.mix = nn.Linear(h * (2 if self.attends else 1), dim)
        self.bias = nn.Parameter(torch.zeros(vocab))
        for embed in (self.source, self.target):
            nn.init.normal_(embed.weight, std=0.12)
            with torch.no_grad():
                embed.weight[PAD].zero_()

    def encode(self, src, lengths, probe=None):
        embedded = self.drop(self.source(src))
        if probe is not None:
            probe["embedding"] = embedded
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=True)
        encoded, hidden = self.encoder(packed)
        if self.bi:
            # 将同一层两个方向的末状态合并，作为解码初始状态。
            hidden = torch.stack([layer(torch.cat([hidden[2*i], hidden[2*i+1]], -1)).tanh()
                                  for i, layer in enumerate(self.bridge)])
        if not isinstance(hidden, tuple):
            hidden = (hidden,)
        state = {"hidden": tuple(t.transpose(0, 1) for t in hidden)}
        if self.attends:
            state["memory"] = pad_packed_sequence(encoded, batch_first=True)[0]
            state["pad"] = src.eq(PAD)
        return state

    def decode(self, tgt, state, probe=None, step=None):
        hidden = tuple(t.transpose(0, 1).contiguous() for t in state["hidden"])
        decoded, h = self.decoder(self.drop(self.target(tgt)), hidden if len(hidden) == 2 else hidden[0])
        if step is not None:
            state["hidden"] = tuple(t.transpose(0, 1) for t in (h if isinstance(h, tuple) else (h,)))
        if self.attends:
            memory = state["memory"]
            if self.kind == "additive":
                # 按目标位置分块，限制长句的中间张量大小。
                key = self.k(memory).unsqueeze(1)
                scores = torch.cat([self.energy((q.unsqueeze(2) + key).tanh()).squeeze(-1)
                                    for q in self.q(decoded).split(8, dim=1)], dim=1)
            else:
                scores = torch.bmm(decoded, memory.transpose(1, 2))
            weights = scores.masked_fill(state["pad"][:, None], -torch.inf).softmax(-1)
            if probe is not None:
                probe["cross"] = weights.unsqueeze(1)
            decoded = torch.cat([decoded, torch.bmm(weights, memory)], -1)
        output = self.drop(self.mix(decoded).tanh())
        return nn.functional.linear(output, self.target.weight, self.bias)

    def forward(self, src, tgt, lengths, probe=None):
        return self.decode(tgt, self.encode(src, lengths, probe), probe)

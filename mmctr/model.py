"""Modèle CTR (Tâche 2) : Transformer sur l'historique + DCNv2.

Embeddings multimodaux de la Tâche 1 : table figée (jamais entraînée de bout en bout
avec l'extracteur), projetée par une couche linéaire apprise dans le modèle CTR.
"""
import math

import torch
import torch.nn as nn


def mlp(in_dim, hidden, dropout):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    return nn.Sequential(*layers)


class CrossNetV2(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_layers))

    def forward(self, x0):
        x = x0
        for lin in self.layers:
            x = x0 * lin(x) + x
        return x


class MMCTRModel(nn.Module):
    def __init__(self, n_items, n_tags, item_tags, mm_emb, side_vocab, seq_len,
                 emb_dim=64, tf_layers=2, heads=4, dropout=0.2,
                 cross_layers=3, dnn_hidden=(1024, 512, 256), head_hidden=(64, 32)):
        super().__init__()
        d = emb_dim
        self.item_dim = 3 * d  # id + tags + multimodal
        D2 = 2 * self.item_dim
        self.item_emb = nn.Embedding(n_items, d, padding_idx=0)
        self.tag_emb = nn.Embedding(n_tags, d, padding_idx=0)
        self.register_buffer("tags", item_tags, persistent=False)
        self.mm = nn.Embedding.from_pretrained(mm_emb, freeze=True, padding_idx=0)
        self.mm_proj = nn.Sequential(nn.Linear(mm_emb.shape[1], d), nn.LayerNorm(d))
        self.side_embs = nn.ModuleList(nn.Embedding(v, d, padding_idx=0) for v in side_vocab)

        self.pos = nn.Embedding(seq_len, D2)
        layer = nn.TransformerEncoderLayer(D2, heads, dim_feedforward=2 * D2, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)
        self.attn_q = nn.Linear(self.item_dim, D2)

        feat = self.item_dim + len(side_vocab) * d + D2
        self.cross = CrossNetV2(feat, cross_layers)
        self.dnn = mlp(feat, dnn_hidden, dropout)
        self.head = nn.Sequential(mlp(feat + dnn_hidden[-1], head_hidden, dropout),
                                  nn.Linear(head_hidden[-1], 1))

    def item_repr(self, idx):
        ide = self.item_emb(idx)
        tag_ids = self.tags[idx]                                   # [..., T]
        te = self.tag_emb(tag_ids)
        m = (tag_ids > 0).unsqueeze(-1).to(te.dtype)
        te = (te * m).sum(-2) / m.sum(-2).clamp(min=1)
        return torch.cat([ide, te, self.mm_proj(self.mm(idx))], dim=-1)

    def forward(self, seq, target, side):
        B, L = seq.shape
        hist, tgt = self.item_repr(seq), self.item_repr(target)
        x = torch.cat([hist, tgt.unsqueeze(1).expand(-1, L, -1)], dim=-1)
        x = x + self.pos(torch.arange(L, device=seq.device))
        pad = seq == 0
        empty = pad.all(1)
        pad = pad.clone()
        pad[empty, -1] = False                                     # évite les NaN si historique vide
        s = self.encoder(x, src_key_padding_mask=pad)
        score = (s * self.attn_q(tgt).unsqueeze(1)).sum(-1) / math.sqrt(s.shape[-1])
        score = score.masked_fill(pad, float("-inf"))
        w = torch.softmax(score, dim=1)
        pooled = (w.unsqueeze(-1) * s).sum(1) * (~empty).unsqueeze(-1).to(s.dtype)

        feats = [tgt] + [emb(side[:, j]) for j, emb in enumerate(self.side_embs)] + [pooled]
        f = torch.cat(feats, dim=-1)
        out = self.head(torch.cat([self.cross(f), self.dnn(f)], dim=-1))
        return out.squeeze(-1)  # logit

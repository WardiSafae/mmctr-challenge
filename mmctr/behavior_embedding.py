"""Tâche 1 — embeddings d'items alignés sur le comportement (« behavior-aligned multimodal embeddings »).

Idée : les embeddings de contenu (BERT, CLIP) disent ce qu'est une vidéo, pas comment les utilisateurs la
consomment. On apprend donc un petit réseau f(contenu) -> R^128 tel que deux vidéos regardées à la suite par un
même utilisateur (dans hist_seq) aient des embeddings proches ; les autres vidéos du lot servent de négatifs
(InfoNCE, comme item2vec mais avec le contenu comme entrée au lieu d'un identifiant).

Propriétés :
- fonctionne pour tous les items, y compris rares ou sans historique (le réseau ne lit que le contenu) ;
- entraîné uniquement sur les historiques du split train : aucun label, aucun item cible ;
- entièrement séparé du modèle CTR (cascade Tâches 1 -> 2, jamais de bout en bout).
"""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import _list_to_matrix
from .utils import get_logger

log = get_logger()


def load_histories(path, seq_col="hist_seq", max_rows=None, seed=0, exclude_users=None):
    """Historiques bruts [N, L] du split train. Même sous-ensemble aléatoire que train.py pour un même max_rows.
    exclude_users : ensemble de user_id (ceux de valid/test) dont on retire les lignes d'entraînement, pour que
    les embeddings n'apprennent jamais d'une séquence d'un utilisateur évalué (voir scripts/check_leakage.py)."""
    names = pq.ParquetFile(path).schema_arrow.names
    col = seq_col if seq_col in names else "item_seq"
    table = pq.read_table(path, columns=[col] + (["user_id"] if exclude_users is not None else []))
    if max_rows and max_rows < table.num_rows:
        idx = np.sort(np.random.default_rng(seed).choice(table.num_rows, int(max_rows), replace=False))
        table = table.take(pa.array(idx))
    hist = _list_to_matrix(table[col], None, 0)
    if exclude_users is not None:
        keep = ~np.isin(table["user_id"].to_numpy(), np.fromiter(exclude_users, dtype=np.int64))
        log.info(f"exclusion des utilisateurs de valid/test : {int((~keep).sum())} lignes retirées sur {len(keep)}")
        hist = hist[keep]
    return hist


def eval_users(data_dir, valid_file="valid.parquet", test_file="test_unlabeled.parquet"):
    users = set()
    for f in (valid_file, test_file):
        users |= set(pq.read_table(Path(data_dir) / f, columns=["user_id"])["user_id"].to_numpy().tolist())
    return users


def sample_pairs(hist, lookup, n_pairs, window, rng):
    """Paires (a, b) d'items vus à moins de `window` positions l'un de l'autre. Retourne indices de contenu (0-based)."""
    N, L = hist.shape
    A, B, R = [], [], []
    got = 0
    while got < n_pairs:
        m = max(n_pairs, 100_000)
        r = rng.integers(0, N, m)
        i = rng.integers(0, L, m)
        j = i + rng.integers(1, window + 1, m) * rng.choice([-1, 1], m)
        ok = (j >= 0) & (j < L)
        r, i, j = r[ok], i[ok], j[ok]
        a, b = hist[r, i], hist[r, j]
        ok = (a > 0) & (b > 0) & (a <= lookup.size - 1) & (b <= lookup.size - 1)
        a, b, r = lookup[a[ok]], lookup[b[ok]], r[ok]
        ok = (a > 0) & (b > 0) & (a != b)
        A.append(a[ok] - 1); B.append(b[ok] - 1); R.append(r[ok])
        got += int(ok.sum())
    return np.concatenate(A)[:n_pairs], np.concatenate(B)[:n_pairs], np.concatenate(R)[:n_pairs]


class Tower(nn.Module):
    def __init__(self, in_dim, hidden=512, out_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


@torch.no_grad()
def recall_at_k(Z, qa, qb, k=10, chunk=1024):
    """Part des paires tenues à l'écart dont le partenaire figure parmi les k plus proches voisins (hors soi-même)."""
    Z = F.normalize(torch.as_tensor(Z, dtype=torch.float32), dim=-1)
    dev = Z.device
    qa, qb = torch.as_tensor(qa, device=dev), torch.as_tensor(qb, device=dev)
    hits = 0
    for s in range(0, len(qa), chunk):
        a, b = qa[s:s + chunk], qb[s:s + chunk]
        sim = Z[a] @ Z.T
        sim[torch.arange(len(a), device=dev), a] = -float("inf")
        hits += (sim.topk(min(k, Z.shape[0] - 1), dim=1).indices == b[:, None]).any(1).sum().item()
    return hits / max(len(qa), 1)


def behavior_embeddings(content, item_ids, hist, z_ref=None, dim=128, n_pairs=4_000_000, window=3,
                        epochs=2, batch=4096, tau=0.1, lr=1e-3, seed=2025, device="cpu", out_dir=None):
    """content : [n_items, d] (standardisé), item_ids : ids triés (>0). Retourne (embeddings [n_items, dim], rapport)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lookup = np.zeros(int(max(item_ids.max(), hist.max())) + 1, dtype=np.int64)
    lookup[item_ids] = np.arange(1, len(item_ids) + 1)

    a, b, r = sample_pairs(hist, lookup, n_pairs, window, rng)
    held = (r % 20) == 0                               # ~5 % des séquences tenues à l'écart (évaluation)
    ta, tb, ea, eb = a[~held], b[~held], a[held][:20000], b[held][:20000]
    log.info(f"paires entraînement={len(ta)} | paires évaluation={len(ea)} | items={len(item_ids)}")

    X = torch.as_tensor(content, dtype=torch.float32, device=device)
    model = Tower(X.shape[1], out_dim=dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ta_t, tb_t = torch.as_tensor(ta, device=device), torch.as_tensor(tb, device=device)
    B_ = min(batch, len(ta))
    report = {"pairs_train": int(len(ta)), "pairs_eval": int(len(ea)), "window": window, "tau": tau}
    if z_ref is not None and len(ea):
        report["recall@10_content_pca"] = recall_at_k(z_ref, ea, eb)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ta_t), device=device)
        tot, n = 0.0, 0
        for s in range(0, len(perm) - B_ + 1, B_):
            idx = perm[s:s + B_]
            ia, ib = ta_t[idx], tb_t[idx]
            za, zb = model(X[ia]), model(X[ib])
            logits = za @ zb.T / tau
            dup = (ia[:, None] == ib[None, :]) & ~torch.eye(B_, dtype=torch.bool, device=device)
            logits = logits.masked_fill(dup, -1e9)   # une même vidéo n'est pas un négatif d'elle-même
            lab = torch.arange(B_, device=device)
            loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); n += 1
        model.eval()
        with torch.no_grad():
            Z = model(X)
        rec = recall_at_k(Z, ea, eb) if len(ea) else float("nan")
        log.info(f"embedding epoch {ep} | loss {tot / max(n, 1):.4f} | recall@10 (paires tenues à l'écart) {rec:.4f}")
        report["recall@10_behavior"] = rec
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        json.dump(report, open(Path(out_dir) / "embedding_report.json", "w"), indent=2)
    return Z.cpu().numpy(), report

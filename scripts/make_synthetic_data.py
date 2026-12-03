"""Mini-jeu de données au format MicroLens_1M_x2 (colonnes d'après la fiche ModelScope) pour tester le pipeline.
Particularités reproduites : ligne de padding item_id=0 dans item_info, tags array[5] complétés par 0,
hist_seq / hist_seq_ts de longueur fixe 50 complétées par 0 à gauche, colonne timestamp,
test_unlabeled.parquet sans label ni colonne ID (ID = indice de ligne, à partir de 0)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEQ, TAGS, G = 50, 5, 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n_items", type=int, default=400)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_eval", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    item_ids = np.arange(1, a.n_items + 1)
    groups = rng.integers(0, G, a.n_items + 1)
    centers = rng.normal(size=(G, 128))

    tags = np.zeros((a.n_items + 1, TAGS), dtype=np.int64)
    emb = np.zeros((a.n_items + 1, 128), dtype=np.float64)
    for i in item_ids:
        k = int(rng.integers(0, TAGS + 1))
        tags[i, TAGS - k:] = rng.integers(1, 30, size=k)
        emb[i] = centers[groups[i]] + 0.5 * rng.normal(size=128)
    pd.DataFrame({"item_id": np.arange(a.n_items + 1), "item_tags": list(tags),
                  "item_emb_d128": list(emb)}).to_parquet(out / "item_info.parquet")
    # contenu faiblement informatif (bruit élevé) : BERT 768-d et CLIP-RN50 1024-d, comme item_raw_feature.parquet
    P1, P2 = rng.normal(size=(128, 768)), rng.normal(size=(128, 1024))
    base = np.stack([centers[groups[i]] for i in item_ids])
    pd.DataFrame({"item_id": item_ids, "item_title": ["t"] * a.n_items, "item_tags": [t[t > 0] for t in tags[1:]],
                  "likes_level": 5, "views_level": 5,
                  "txt_emb_BERT": list((0.3 * base @ P1 + 3 * rng.normal(size=(a.n_items, 768))).astype(np.float32)),
                  "img_emb_CLIPRN50": list((0.3 * base @ P2 + 3 * rng.normal(size=(a.n_items, 1024))).astype(np.float32)),
                  "item_title_cn": ["t"] * a.n_items}).to_parquet(out / "item_raw_feature.parquet")
    by_group = [item_ids[groups[1:] == g] for g in range(G)]

    def split(n, labeled):
        rows = []
        for r in range(n):
            pref = rng.integers(0, G)
            L = int(rng.integers(0, SEQ))
            seq = np.zeros(SEQ, dtype=np.int64)
            if L:
                seq[SEQ - L:] = rng.choice(by_group[pref], size=L)
            pos = rng.random() < 0.5
            tgt = int(rng.choice(by_group[pref] if pos else item_ids))
            row = {"user_id": r, "item_id": tgt, "timestamp": 1660000000000 + r, "hist_seq": seq,
                   "hist_seq_ts": np.where(seq > 0, 1650000000000 + seq, 0).astype(np.int64),
                   "likes_level": int(rng.integers(1, 11)), "views_level": int(rng.integers(1, 11))}
            if labeled:
                row["label"] = int(groups[tgt] == pref)
            rows.append(row)
        return pd.DataFrame(rows)

    split(a.n_train, True).to_parquet(out / "train.parquet")
    split(a.n_eval, True).to_parquet(out / "valid.parquet")
    split(a.n_eval, False).to_parquet(out / "test_unlabeled.parquet")
    print("données synthétiques écrites dans", out)


if __name__ == "__main__":
    main()

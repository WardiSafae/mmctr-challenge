"""Remplace item_emb_d128 de item_info.parquet par les embeddings de la Tâche 1 (ligne de padding conservée),
pour les évaluer avec le modèle CTR fixe des organisateurs."""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--item_info", required=True)
ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
info, emb = pd.read_parquet(a.item_info), pd.read_parquet(a.emb)
m = emb.set_index("item_id")["item_emb_d128"]
col = next(c for c in info.columns if c.startswith("item_emb"))  # garde le nom de colonne d'origine
new = info["item_id"].map(m)
assert new.notna().all(), "items sans embedding"
info[col] = [np.asarray(x, dtype=np.float64) for x in new]
info.to_parquet(a.out)
print("écrit :", a.out)

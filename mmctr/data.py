"""Chargement des données MicroLens-1M (format MMCTR) et tables d'items."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch


def _pad_lists(col, length: int, pad: int = -1) -> np.ndarray:
    """Liste de séquences -> matrice [N, length], alignée à droite (le plus récent à la fin)."""
    out = np.full((len(col), length), pad, dtype=np.int64)
    for i, s in enumerate(col):
        s = np.asarray(s, dtype=np.int64).ravel()[-length:]
        if s.size:
            out[i, length - s.size:] = s
    return out


def _to_matrix(col, length: int, pad: int = 0) -> np.ndarray:
    """Séquences -> matrice [N, length] alignée à droite. Chemin rapide si longueur fixe (ex. array[i64, 64])."""
    try:
        arr = np.stack(col.to_numpy()).astype(np.int64)
    except ValueError:
        return _pad_lists(col, length, pad)
    if arr.ndim != 2:
        return _pad_lists(col, length, pad)
    arr = arr[:, -length:]
    if arr.shape[1] < length:
        arr = np.pad(arr, ((0, 0), (length - arr.shape[1], 0)), constant_values=pad)
    return arr


class ItemTable:
    """Réindexe les items (0 = padding), prépare tags et embeddings multimodaux figés."""

    def __init__(self, data_dir, item_info, emb_path=None, emb_col="item_emb_d128", max_tags=5):
        info = pd.read_parquet(Path(data_dir) / item_info)
        # item_id == 0 est la ligne de padding du jeu de données : elle reste l'indice 0 (vecteur nul).
        info = info[info["item_id"] != 0].reset_index(drop=True)
        ids = info["item_id"].to_numpy(np.int64)
        self.max_id = int(ids.max())
        self.lookup = np.zeros(self.max_id + 1, dtype=np.int64)  # lookup[0] = 0 (padding)
        self.lookup[ids] = np.arange(1, len(ids) + 1)
        self.n_items = len(ids) + 1

        # Les tags sont déjà complétés par 0 dans les données (tags réels >= 1) : 0 = padding.
        tags = _to_matrix(info["item_tags"], max_tags, 0)
        self.tags = torch.from_numpy(np.vstack([np.zeros((1, max_tags), np.int64), tags]))
        self.n_tags = int(self.tags.max()) + 1

        emb_df = pd.read_parquet(emb_path) if emb_path else info
        emb_df = emb_df[emb_df["item_id"] != 0]
        if emb_col not in emb_df.columns:  # le nom de colonne peut différer selon la version du jeu (x1/x2)
            cands = [c for c in emb_df.columns if c.startswith("item_emb")]
            if not cands:
                raise KeyError(f"Colonne d'embedding introuvable : {emb_col}. Colonnes : {list(emb_df.columns)}")
            emb_col = cands[0]
        e = np.stack(emb_df[emb_col].to_numpy()).astype(np.float32)
        e_ids = emb_df["item_id"].to_numpy(np.int64)
        ok = e_ids <= self.max_id
        mm = np.zeros((self.n_items, e.shape[1]), dtype=np.float32)
        mm[self.lookup[e_ids[ok]]] = e[ok]
        mu, sd = mm[1:].mean(0), mm[1:].std(0) + 1e-6  # standardisation par dimension
        mm[1:] = (mm[1:] - mu) / sd
        self.mm = torch.from_numpy(mm)

    def map_ids(self, a) -> np.ndarray:
        a = np.asarray(a)
        ok = (a >= 0) & (a <= self.max_id)
        out = np.zeros(a.shape, dtype=np.int64)
        out[ok] = self.lookup[a[ok]]
        return out


SEQ_CANDIDATES = ["hist_seq", "item_seq"]  # x2 : hist_seq ; x1 : item_seq


def _resolve_seq_col(names, wanted):
    for c in [wanted] + SEQ_CANDIDATES:
        if c and c in names:
            return c
    raise KeyError(f"Colonne d'historique introuvable ({wanted}). Colonnes : {names}")


def _list_to_matrix(chunked, length=None, pad: int = 0) -> np.ndarray:
    """Colonne Arrow list<int64> -> matrice [N, length] alignée à droite, sans boucle Python si longueur fixe."""
    arr = chunked.combine_chunks()
    n = len(arr)
    try:
        mm = pc.min_max(pc.list_value_length(arr))
        lo, hi = mm["min"].as_py(), mm["max"].as_py()
    except Exception:
        lo, hi = None, None
    if lo is not None and lo == hi and lo > 0:
        mat = arr.flatten().to_numpy(zero_copy_only=False).astype(np.int64).reshape(n, lo)
        if length is None:
            return mat
        mat = mat[:, -length:]
        if mat.shape[1] < length:
            mat = np.pad(mat, ((0, 0), (length - mat.shape[1], 0)), constant_values=pad)
        return mat
    rows = arr.to_pylist()
    return _pad_lists(rows, length or max((len(r) for r in rows), default=1), pad)


def _load_split(path, items, seq_len, side_cols, has_label, max_rows=None, seq_col="hist_seq", seed=0):
    names = pq.ParquetFile(path).schema_arrow.names
    sc = _resolve_seq_col(names, seq_col)
    cols = [sc, "item_id"] + list(side_cols) + (["label"] if has_label else []) + (["ID"] if "ID" in names else [])
    table = pq.read_table(path, columns=cols)  # on ne lit pas hist_seq_ts, timestamp, user_id
    if max_rows and max_rows < table.num_rows:
        idx = np.sort(np.random.default_rng(seed).choice(table.num_rows, int(max_rows), replace=False))
        table = table.take(pa.array(idx))
    n = table.num_rows
    d = {
        "seq": torch.from_numpy(items.map_ids(_list_to_matrix(table[sc], seq_len, 0))),
        "target": torch.from_numpy(items.map_ids(table["item_id"].to_numpy().astype(np.int64))),
    }
    if side_cols:
        side = np.stack([table[c].to_numpy().astype(np.int64) for c in side_cols], axis=1) + 1
    else:
        side = np.zeros((n, 0), dtype=np.int64)
    d["side"] = torch.from_numpy(side)
    if has_label:
        d["label"] = torch.from_numpy(table["label"].to_numpy().astype(np.float32))
    d["ids"] = table["ID"].to_numpy() if "ID" in names else np.arange(n)  # x2 : ID = indice de ligne
    return d


def build_data(cfg: dict):
    """Retourne (items, splits, side_vocab). splits = dict(train, valid, test)."""
    dc = cfg["data"]
    root = Path(dc["dir"])
    items = ItemTable(root, dc["item_info"], dc.get("item_emb_path"), dc.get("emb_col", "item_emb_d128"),
                      dc.get("max_tags", 5))
    names = pq.ParquetFile(root / dc["train"]).schema_arrow.names
    side_cols = [c for c in dc.get("side_cols", []) if c in names]
    missing = set(dc.get("side_cols", [])) - set(side_cols)
    if missing:
        warnings.warn(f"Colonnes side absentes, ignorées : {sorted(missing)}")
    sq, sl = dc.get("seq_col", "hist_seq"), dc["seq_len"]
    splits = {
        "train": _load_split(root / dc["train"], items, sl, side_cols, True, dc.get("max_train_rows"), sq),
        "valid": _load_split(root / dc["valid"], items, sl, side_cols, True, None, sq),
        "test": _load_split(root / dc["test"], items, sl, side_cols, False, None, sq),
    }
    side_vocab = []
    for j in range(len(side_cols)):
        side_vocab.append(int(max(s["side"][:, j].max() for s in splits.values())) + 1)
    return items, splits, side_vocab


def iterate(d, batch_size, shuffle, device):
    n = len(d["target"])
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield {k: v[j].to(device, non_blocking=True) for k, v in d.items() if torch.is_tensor(v)}

"""Diagnostic de fuite par les historiques d'entraînement.

Question : les historiques `hist_seq` du split train contiennent-ils des informations *postérieures* à des exemples de
validation, de sorte qu'un embedding appris sur ces historiques « connaisse » déjà la cible d'un exemple évalué ?

Mesure : pour un échantillon de lignes de validation, on regarde si l'item cible apparaît dans l'historique d'une ligne
d'entraînement du MÊME utilisateur datée APRÈS la ligne de validation (futur), séparément pour label=1 et label=0.
Si le taux « futur » est nettement plus élevé pour label=1 que pour label=0, les historiques d'entraînement révèlent le
label : n'utilisez pas ces historiques pour les utilisateurs évalués (--exclude_eval_users).

python scripts/check_leakage.py --data_dir DATA [--n_valid 20000]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmctr.data import _list_to_matrix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_valid", type=int, default=20000)
    ap.add_argument("--seq_col", default="hist_seq")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.data_dir)

    meta = {}
    for f in ("train", "valid", "test_unlabeled"):
        t = pq.read_table(root / f"{f}.parquet", columns=["user_id", "timestamp"])
        meta[f] = (t["user_id"].to_numpy(), t["timestamp"].to_numpy())
        ts = meta[f][1]
        print(f"{f:15s} lignes={len(ts):>8d}  timestamp min/médiane/max = {ts.min()} / {int(np.median(ts))} / {ts.max()}")
    tr_u = set(meta["train"][0].tolist())
    shared = {}
    for f in ("valid", "test_unlabeled"):
        shared[f] = float(np.mean([u in tr_u for u in meta[f][0]]))
        print(f"{f:15s} part des utilisateurs présents dans train : {shared[f]:.3f}")
    tmax, vmin = meta["train"][1].max(), meta["valid"][1].min()
    print("découpage temporel (train entièrement avant valid) :", bool(tmax <= vmin))
    if shared["valid"] == 0.0:
        print("\n=> Aucun utilisateur de validation n'apparaît dans train : une fuite via les historiques du MÊME utilisateur "
              "est impossible par construction (découpage disjoint par utilisateur). --exclude_eval_users est sans effet.")
        return

    rng = np.random.default_rng(a.seed)
    v = pq.read_table(root / "valid.parquet", columns=["user_id", "item_id", "timestamp", "label"])
    sel = np.sort(rng.choice(v.num_rows, min(a.n_valid, v.num_rows), replace=False))
    vu, vi, vt, vl = (v[c].to_numpy()[sel] for c in ("user_id", "item_id", "timestamp", "label"))

    tr = pq.read_table(root / "train.parquet", columns=["user_id", "timestamp", a.seq_col])
    rows = np.flatnonzero(np.isin(tr["user_id"].to_numpy(), np.unique(vu)))
    if rows.size == 0:
        print("Aucune ligne d'entraînement pour les utilisateurs échantillonnés : rien à mesurer.")
        return
    hist = _list_to_matrix(tr[a.seq_col].take(rows), None, 0)
    by_user = defaultdict(list)
    for k, r in enumerate(rows):
        by_user[tr["user_id"][int(r)].as_py()].append((tr["timestamp"][int(r)].as_py(), set(hist[k][hist[k] > 0].tolist())))

    fut, past = {0: [], 1: []}, {0: [], 1: []}
    for u, i, t, y in zip(vu, vi, vt, vl):
        recs = by_user.get(int(u), [])
        fut[int(y)].append(any(ts > t and i in h for ts, h in recs))
        past[int(y)].append(any(ts < t and i in h for ts, h in recs))
    print("\nTaux d'apparition de l'item cible dans un historique d'entraînement du même utilisateur :")
    for y in (1, 0):
        print(f"  label={y} (n={len(fut[y])}) : futur {np.mean(fut[y]):.4f} | passé {np.mean(past[y]):.4f}")
    gap = np.mean(fut[1]) - np.mean(fut[0])
    print(f"\nÉcart futur (label=1 moins label=0) : {gap:+.4f}")
    print("=> " + ("FUITE PROBABLE : les historiques du train révèlent le label. Utilisez --exclude_eval_users."
                    if gap > 0.02 else "pas d'écart notable par ce test (ne prouve pas l'absence de toute fuite)."))


if __name__ == "__main__":
    main()

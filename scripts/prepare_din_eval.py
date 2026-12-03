"""Évalue les embeddings de la Tâche 1 avec le modèle DIN FIXE des organisateurs (FuxiCTR).

Principe. Pour chaque « bras », le dépôt des organisateurs (reczoo/WWW2025_MMCTR_Challenge) est copié dans un dossier à part, avec les mêmes
fichiers de données ; SEUL `item_info.parquet` change :
  ref : embeddings des organisateurs (fichier d'origine, inchangé)            -> référence
  std : vos embeddings, standardisés par dimension (ligne 0 = padding à zéro)  -> recommandé
  raw : vos embeddings tels que produits (normalisés L2)                       -> optionnel
Chaque bras a ses propres checkpoints, journaux et fichier de résultats : il n'y a aucune collision entre bras.

    python scripts/prepare_din_eval.py prepare --data_dir DATA --emb item_emb_d128.parquet --baseline BASELINE_REPO --out_root OUT
    python scripts/prepare_din_eval.py collect --out_root OUT
"""
import argparse
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILES = ["train", "valid", "test_unlabeled", "item_raw_feature"]   # liés par lien symbolique (aucune copie)
RESULT_CSV = "DIN_microlens_mmctr_tuner_config_01.csv"
TUNER_CFG = "config/DIN_microlens_mmctr_tuner_config_01.yaml"


def emb_col(df):
    cols = [c for c in df.columns if str(c).startswith("item_emb")]
    if not cols:
        raise SystemExit(f"Aucune colonne d'embedding (préfixe item_emb) dans {list(df.columns)}")
    return cols[0]


def variant_matrix(x, ids, kind):
    """x : [n_items, 128] aligné sur item_info ; la ligne item_id = 0 (padding) reste nulle."""
    if kind == "raw":
        return x
    real = ids != 0
    z = (x - x[real].mean(0)) / (x[real].std(0) + 1e-6)
    z[~real] = 0.0
    return z


def prepare(a):
    data, baseline, out_root = Path(a.data_dir), Path(a.baseline), Path(a.out_root)
    for f in DATA_FILES + ["item_info"]:
        if not (data / f"{f}.parquet").exists():
            raise SystemExit(f"Fichier manquant : {data / (f + '.parquet')}")
    for f in ["run_param_tuner.py", "prediction.py", "config", "src"]:
        if not (baseline / f).exists():
            raise SystemExit(f"{baseline} ne ressemble pas au dépôt des organisateurs (manque {f})")

    info = pd.read_parquet(data / "item_info.parquet")
    ids = info["item_id"].to_numpy(np.int64)
    # le chargeur des organisateurs indexe item_info par POSITION (iloc[item_id]) : la ligne i doit être l'item i
    assert (ids == np.arange(len(ids))).all(), "item_info.parquet : la ligne i doit correspondre à item_id = i"
    col = emb_col(info)
    mine = None
    if any(v != "ref" for v in a.variants):
        emb = pd.read_parquet(a.emb)
        mapped = info["item_id"].map(emb.set_index("item_id")[emb_col(emb)])
        if mapped.isna().any():
            raise SystemExit(f"{int(mapped.isna().sum())} items d'item_info.parquet sans embedding dans {a.emb}")
        mine = np.stack(mapped.to_numpy()).astype(np.float64)
        if mine.shape[1] != 128:
            raise SystemExit(f"Dimension {mine.shape[1]} : le règlement impose 128")
        if np.abs(mine[ids == 0]).sum() != 0:
            raise SystemExit("La ligne de padding (item_id = 0) doit être nulle")

    out_root.mkdir(parents=True, exist_ok=True)
    for v in a.variants:
        arm = out_root / f"din_{v}"
        if arm.exists():
            if not a.force:
                raise SystemExit(f"{arm} existe déjà (--force pour le recréer)")
            shutil.rmtree(arm)
        shutil.copytree(baseline, arm, ignore=shutil.ignore_patterns(".git", "__pycache__", "checkpoints", "submission"))
        d = arm / "data" / "MicroLens_1M_x2"
        d.mkdir(parents=True, exist_ok=True)
        for f in DATA_FILES:
            os.symlink((data / f"{f}.parquet").resolve(), d / f"{f}.parquet")
        if v == "ref":
            shutil.copy(data / "item_info.parquet", d / "item_info.parquet")
        else:
            out = info.copy()
            out[col] = list(variant_matrix(mine, ids, v))
            out.to_parquet(d / "item_info.parquet", index=False)
            chk = pd.read_parquet(d / "item_info.parquet")
            assert len(chk) == len(info) and (chk["item_id"].to_numpy() == ids).all()
            assert np.stack(chk[col].to_numpy()).shape == (len(info), 128)
        if a.quick:   # une seule configuration : comparaison interne, pas une évaluation « officielle »
            p = arm / TUNER_CFG
            s = p.read_text()
            s = s.replace("embedding_dim: [32, 64]", "embedding_dim: 64").replace(
                "embedding_regularizer: [1.e-6, 1.e-7]", "embedding_regularizer: 1.e-6")
            p.write_text(s)
        print(f"[ok] bras « {v} » prêt : {arm}")
    print("\nPour chaque bras, depuis le dossier du bras :")
    print(f"   cd <bras> && python run_param_tuner.py --config {TUNER_CFG} --gpu 0")
    print("Puis : python scripts/prepare_din_eval.py collect --out_root", out_root)


def collect(a):
    rows = []
    for arm in sorted(Path(a.out_root).glob("din_*")):
        f = arm / RESULT_CSV
        if not f.exists():
            print(f"[--] {arm.name} : pas encore de résultats ({RESULT_CSV})")
            continue
        for line in f.read_text().splitlines():
            m = re.search(r"\[exp_id\]\s*([^,]+),.*\[val\]\s*(.*)$", line)
            if not m:
                continue
            auc = re.search(r"AUC:\s*([0-9.]+)", m.group(2))
            ll = re.search(r"logloss:\s*([0-9.]+)", m.group(2))
            if auc:
                rows.append({"bras": arm.name.replace("din_", ""), "exp_id": m.group(1).strip(),
                             "auc_valid": float(auc.group(1)), "logloss_valid": float(ll.group(1)) if ll else np.nan})
    if not rows:
        raise SystemExit("Aucun résultat lisible.")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    best = df.loc[df.groupby("bras")["auc_valid"].idxmax()].set_index("bras")
    print("\nMeilleure AUC de validation par bras :")
    print(best[["auc_valid", "logloss_valid", "exp_id"]].to_string())
    if "ref" in best.index:
        for b in best.index:
            if b != "ref":
                print(f"\nÉcart {b} - ref : {best.loc[b, 'auc_valid'] - best.loc['ref', 'auc_valid']:+.4f} AUC")
    df.to_csv(Path(a.out_root) / "din_summary.csv", index=False)
    print("\nPrédiction du test (depuis le dossier du bras) :")
    for b, r in best.iterrows():
        print(f"   cd {Path(a.out_root) / ('din_' + b)} && python prediction.py "
              f"--config config/DIN_microlens_mmctr_tuner_config_01 --expid {r['exp_id']} --gpu 0")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data_dir", required=True, help="dossier des cinq fichiers Parquet de MicroLens_1M_x2")
    p.add_argument("--emb", help="item_emb_d128.parquet de la Tâche 1 (item_id, item_emb_d128 ; ligne 0 = zéros)")
    p.add_argument("--baseline", required=True, help="clone de reczoo/WWW2025_MMCTR_Challenge")
    p.add_argument("--out_root", required=True)
    p.add_argument("--variants", nargs="+", default=["ref", "std"], choices=["ref", "std", "raw"])
    p.add_argument("--quick", action="store_true", help="une seule configuration (embedding_dim 64, regularizer 1e-6)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=prepare)
    c = sub.add_parser("collect")
    c.add_argument("--out_root", required=True)
    c.set_defaults(fn=collect)
    a = ap.parse_args()
    if a.cmd == "prepare" and any(v != "ref" for v in a.variants) and not a.emb:
        ap.error("--emb est requis pour les variantes std et raw")
    a.fn(a)


if __name__ == "__main__":
    main()

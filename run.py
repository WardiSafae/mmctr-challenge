"""Point d'entrée unique : Tâche 1, Tâche 2 ou cascade Tâches 1 & 2 (50 % du train par défaut).

python run.py --task 2     --data_dir DATA --out_dir OUT   # CTR avec les embeddings des organisateurs
python run.py --task 1     --data_dir DATA --out_dir OUT   # embeddings alignés sur le comportement (+ item_info prêt pour le modèle fixe des organisateurs)
python run.py --task 1and2 --data_dir DATA --out_dir OUT   # cascade : embeddings puis CTR
python run.py --task compare --data_dir DATA --out_dir OUT # ablation : organisateurs vs PCA(BERT+CLIP) vs comportement

Le test est toujours prédit en entier ; seule la partie entraînement utilise --rows lignes du train
(le même sous-ensemble aléatoire pour les embeddings et le modèle CTR).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable


def sh(*args):
    args = [str(x) for x in args]
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["1", "2", "1&2", "1and2", "compare"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--rows", type=int, default=3077770, help="lignes train utilisées (0 = toutes) ; 50 %% par défaut")
    ap.add_argument("--epochs", type=int, help="époques du modèle CTR")
    ap.add_argument("--pairs", type=int, default=4_000_000, help="paires d'items pour les embeddings comportementaux")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, help="graine (CTR et embeddings) ; défaut : 2025 (configs/default.yaml)")
    ap.add_argument("--exclude_eval_users", action="store_true",
                    help="embeddings comportementaux sans les historiques des utilisateurs de valid/test (anti-fuite)")
    a = ap.parse_args()
    a.task = "1&2" if a.task == "1and2" else a.task   # "1and2" évite l'échappement du & dans le shell
    out = Path(a.out_dir)
    data = Path(a.data_dir)
    extra_train = (["--epochs", a.epochs] if a.epochs else []) + (["--device", a.device] if a.device else []) + (["--seed", a.seed] if a.seed is not None else [])
    extra_emb = (["--device", a.device] if a.device else []) + (["--seed", a.seed] if a.seed is not None else []) \
        + (["--exclude_eval_users"] if a.exclude_eval_users else [])
    rows_train = ["--max_train_rows", a.rows] if a.rows else []

    def embeddings(kind):
        d = out / f"emb_{kind}"
        src = "behavior" if kind == "behavior" else "provided"
        sh("extract_embeddings.py", "--data_dir", data, "--source", src, "--out_dir", d,
           "--max_rows", a.rows, "--pairs", a.pairs, *extra_emb)
        return d / "item_emb_d128.parquet"

    def train(name, emb=None):
        sh("train.py", "--config", a.config, "--data_dir", data, "--out_dir", out / name,
           *(["--item_emb", emb] if emb else []), *rows_train, *extra_train)

    if a.task == "2":
        train("task2")
    elif a.task == "1":
        emb = embeddings("behavior")
        info = out / "task1" / "item_info.parquet"
        info.parent.mkdir(parents=True, exist_ok=True)
        sh("scripts/merge_embeddings.py", "--item_info", data / "item_info.parquet", "--emb", emb, "--out", info)
        print(f"\nTâche 1 : utilisez {info} à la place de item_info.parquet avec le modèle DIN fixe des organisateurs "
              "(github.com/reczoo/WWW2025_MMCTR_Challenge), sans autre modification.")
    elif a.task == "1&2":
        train("task1and2", embeddings("behavior"))
    else:
        train("compare_organizers")
        train("compare_pca", embeddings("pca"))
        train("compare_behavior", embeddings("behavior"))
        rep = out / "emb_behavior" / "embedding_report.json"
        if rep.exists():
            print("rapport embeddings :", json.dumps(json.load(open(rep)), indent=1))


if __name__ == "__main__":
    main()

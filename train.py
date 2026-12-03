"""Entraîne le modèle CTR (Tâche 2) puis écrit la soumission.

python train.py --config configs/default.yaml [--item_emb outputs/emb/item_emb_d128.parquet]
"""
import argparse

import torch

from mmctr.data import build_data
from mmctr.engine import build_model, fit, predict_proba, write_submission
from mmctr.utils import get_logger, load_config, set_seed

log = get_logger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data_dir")
    ap.add_argument("--item_emb", help="parquet d'embeddings de la Tâche 1 (item_id, item_emb_d128)")
    ap.add_argument("--out_dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max_train_rows", type=int, help="sous-ensemble du train (économie de RAM/temps)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["dir"] = a.data_dir
    if a.item_emb:
        cfg["data"]["item_emb_path"] = a.item_emb
    if a.out_dir:
        cfg["output"]["dir"] = a.out_dir
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.max_train_rows:
        cfg["data"]["max_train_rows"] = a.max_train_rows
    if a.seed is not None:
        cfg["train"]["seed"] = a.seed
    if a.batch_size:
        cfg["train"]["batch_size"] = a.batch_size

    set_seed(cfg["train"]["seed"])
    device = torch.device(a.device)
    items, splits, side_vocab = build_data(cfg)
    log.info(f"items={items.n_items - 1} | train={len(splits['train']['target'])} | "
             f"valid={len(splits['valid']['target'])} | test={len(splits['test']['target'])}")
    model = build_model(cfg, items, side_vocab)
    best = fit(cfg, model, splits, device, cfg["output"]["dir"])
    log.info(f"meilleur AUC validation : {best:.4f}")
    probs = predict_proba(model, splits["test"], cfg["train"]["batch_size"], device)
    z = write_submission(cfg, splits["test"]["ids"], probs, cfg["output"]["dir"])
    log.info(f"soumission écrite : {z}")


if __name__ == "__main__":
    main()

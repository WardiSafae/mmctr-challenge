"""Régénère la soumission à partir d'un checkpoint (best.pt)."""
import argparse

import torch

from mmctr.data import build_data
from mmctr.engine import build_model, predict_proba, write_submission
from mmctr.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir")
    ap.add_argument("--item_emb")
    ap.add_argument("--out_dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["dir"] = a.data_dir
    if a.item_emb:
        cfg["data"]["item_emb_path"] = a.item_emb
    out_dir = a.out_dir or cfg["output"]["dir"]
    device = torch.device(a.device)
    items, splits, side_vocab = build_data(cfg)
    model = build_model(cfg, items, side_vocab)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.to(device)
    probs = predict_proba(model, splits["test"], cfg["train"]["batch_size"], device)
    print(write_submission(cfg, splits["test"]["ids"], probs, out_dir))


if __name__ == "__main__":
    main()

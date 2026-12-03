"""Entraînement, évaluation et prédiction du modèle CTR."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from .data import iterate
from .model import MMCTRModel
from .utils import get_logger

log = get_logger()


def build_model(cfg, items, side_vocab):
    m = cfg["model"]
    return MMCTRModel(items.n_items, items.n_tags, items.tags, items.mm, side_vocab, cfg["data"]["seq_len"],
                      emb_dim=m["emb_dim"], tf_layers=m["tf_layers"], heads=m["heads"], dropout=m["dropout"],
                      cross_layers=m["cross_layers"], dnn_hidden=tuple(m["dnn_hidden"]),
                      head_hidden=tuple(m["head_hidden"]))


@torch.no_grad()
def predict_proba(model, d, batch_size, device):
    model.eval()
    out = []
    for b in iterate(d, batch_size, False, device):
        out.append(torch.sigmoid(model(b["seq"], b["target"], b["side"]).float()).cpu())
    return torch.cat(out).numpy()


def evaluate(model, d, batch_size, device):
    p = predict_proba(model, d, batch_size, device)
    y = d["label"].numpy()
    return roc_auc_score(y, p), log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))


def fit(cfg, model, splits, device, out_dir):
    t = cfg["train"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    # Planificateur optionnel (train.scheduler: cosine) : le taux d'apprentissage décroît par époque jusqu'à min_lr.
    sched = None
    if t.get("scheduler") == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"], eta_min=t.get("min_lr", 1e-6))
    use_amp = bool(t.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(1, t["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for b in iterate(splits["train"], t["batch_size"], True, device):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logit = model(b["seq"], b["target"], b["side"])
            loss = F.binary_cross_entropy_with_logits(logit.float(), b["label"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(b["label"])
            n += len(b["label"])
        auc, ll = evaluate(model, splits["valid"], t["batch_size"], device)
        if sched is not None:
            sched.step()
        log.info(f"epoch {ep} | train_loss {tot / n:.4f} | valid AUC {auc:.4f} | valid logloss {ll:.4f}")
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= t["patience"]:
                log.info("early stopping")
                break
    model.load_state_dict(best_state)
    return best_auc


def write_submission(cfg, ids, probs, out_dir):
    """Format Codabench (leaderboard unifié) : colonnes ID et Task1&2."""
    import zipfile
    out_dir = Path(out_dir)
    oc = cfg["output"]
    df = pd.DataFrame({oc["id_col"]: ids})
    for c in oc["pred_columns"]:
        df[c] = probs
    csv_name = oc.get("csv_name", "prediction.csv")
    csv = out_dir / csv_name
    df.to_csv(csv, index=False)
    zpath = out_dir / "submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv, csv_name)
    return zpath

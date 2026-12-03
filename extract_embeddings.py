"""Tâche 1 : embeddings multimodaux d'items (128 dimensions).

Trois sources (--source) :
  behavior          : embeddings alignés sur le comportement (réseau sur BERT + CLIP entraîné par contraste sur
                      les historiques du split train, sans labels). Voir mmctr/behavior_embedding.py.
  provided (défaut) : embeddings fournis dans item_raw_feature.parquet (embeddings BERT et CLIP-RN50, colonnes détectées automatiquement).
                      Rapide, sans images ni téléchargement de modèle.
  raw               : extraction à partir des titres (BERT) et des images (CLIP ViT-B/32).
Fusion : normalisation L2 par modalité -> concaténation -> PCA non supervisée vers 128 dimensions.
Seuls des modèles open source et les données fournies sont utilisés.
La sortie contient la ligne de padding item_id=0 (vecteur nul), comme item_info.parquet.

python extract_embeddings.py --data_dir data/MicroLens_1M_x2 --out_dir outputs/emb
python extract_embeddings.py --data_dir data/MicroLens_1M_x2 --source raw --images data/item_images --out_dir outputs/emb
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

TEXT_CANDIDATES = ["item_title", "title", "item_text", "text", "item_description"]


def find_col(df, key):
    c = [x for x in df.columns if key in x.lower()]
    if not c:
        raise SystemExit(f"Aucune colonne contenant '{key}' parmi {list(df.columns)} ; utilisez --txt_col/--img_col.")
    return c[0]


def find_text_col(df, wanted):
    if wanted:
        return wanted
    for c in TEXT_CANDIDATES:
        if c in df.columns:
            return c
    raise SystemExit(f"Colonne texte introuvable parmi {list(df.columns)} ; utilisez --text_col.")


@torch.no_grad()
def text_embeddings(texts, model_name, device, bs=128, max_len=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    for i in tqdm(range(0, len(texts), bs), desc="texte"):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    return torch.cat(out).numpy()


def index_images(image_dir):
    return {p.stem: p for p in Path(image_dir).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


@torch.no_grad()
def image_embeddings(item_ids, image_dir, model_name, device, bs=64):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    proc = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    files = index_images(image_dir)
    emb = None
    found = np.zeros(len(item_ids), dtype=bool)
    for i in tqdm(range(0, len(item_ids), bs), desc="images"):
        batch, pos = [], []
        for k in range(i, min(i + bs, len(item_ids))):
            p = files.get(str(item_ids[k]))
            if p is None:
                continue
            try:
                batch.append(Image.open(p).convert("RGB"))
                pos.append(k)
            except Exception:
                continue
        if not batch:
            continue
        px = proc(images=batch, return_tensors="pt")["pixel_values"].to(device)
        e = model.get_image_features(pixel_values=px).cpu().numpy()
        if emb is None:
            emb = np.zeros((len(item_ids), e.shape[1]), dtype=np.float32)
        emb[pos] = e
        found[pos] = True
    if emb is None:
        raise SystemExit(f"Aucune image trouvée dans {image_dir} (nom attendu : <item_id>.jpg).")
    emb[~found] = emb[found].mean(0)  # imputation par la moyenne pour les images manquantes
    print(f"images trouvées : {found.sum()}/{len(item_ids)}")
    return emb


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="dossier contenant item_raw_feature.parquet")
    ap.add_argument("--source", choices=["provided", "raw", "behavior"], default="provided")
    ap.add_argument("--images", help="dossier item_images (source=raw)")
    ap.add_argument("--out_dir", default="outputs/emb")
    ap.add_argument("--feature_file", default="item_raw_feature.parquet")
    ap.add_argument("--txt_col", help="colonne d'embedding texte (auto : contient 'bert')")
    ap.add_argument("--img_col", help="colonne d'embedding image (auto : contient 'clip')")
    ap.add_argument("--text_col")
    ap.add_argument("--text_model", default="bert-base-chinese")
    ap.add_argument("--image_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--dim", type=int, default=128)
    # --source behavior : embeddings alignés sur le comportement (voir mmctr/behavior_embedding.py)
    ap.add_argument("--train_file", default="train.parquet", help="split train (historiques), dans --data_dir")
    ap.add_argument("--seq_col", default="hist_seq")
    ap.add_argument("--max_rows", type=int, default=3077770, help="lignes train utilisées (0 = toutes) ; 50 %% par défaut")
    ap.add_argument("--pairs", type=int, default=4_000_000)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--exclude_eval_users", action="store_true",
                    help="retire des historiques d'entraînement les utilisateurs présents dans valid/test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    feat = pd.read_parquet(Path(a.data_dir) / a.feature_file)
    feat = feat[feat["item_id"] != 0].sort_values("item_id").reset_index(drop=True)
    ids = feat["item_id"].to_numpy(np.int64)

    if a.source in ("provided", "behavior"):
        a.txt_col = a.txt_col or find_col(feat, "bert")
        a.img_col = a.img_col or find_col(feat, "clip")
        print(f"colonnes utilisées : {a.txt_col} + {a.img_col}")
        t = l2(np.stack(feat[a.txt_col].to_numpy()).astype(np.float32))
        v = l2(np.stack(feat[a.img_col].to_numpy()).astype(np.float32))
    else:
        if not a.images:
            raise SystemExit("--images est requis avec --source raw")
        col = find_text_col(feat, a.text_col)
        titles = feat[col].fillna("").astype(str).tolist()
        t = l2(text_embeddings(titles, a.text_model, a.device))
        v = l2(image_embeddings(ids, a.images, a.image_model, a.device))
    z = np.concatenate([t, v], axis=1)
    z_pca = PCA(n_components=a.dim, random_state=0).fit_transform(z).astype(np.float32)
    if a.source == "behavior":
        from mmctr.behavior_embedding import behavior_embeddings, load_histories
        from mmctr.behavior_embedding import eval_users
        excl = eval_users(a.data_dir) if a.exclude_eval_users else None
        hist = load_histories(Path(a.data_dir) / a.train_file, a.seq_col, a.max_rows or None, exclude_users=excl)
        content = (z - z.mean(0)) / (z.std(0) + 1e-6)
        z, report = behavior_embeddings(content, ids, hist, z_ref=z_pca, dim=a.dim, n_pairs=a.pairs,
                                        window=a.window, epochs=a.epochs, batch=a.batch, tau=a.tau,
                                        seed=a.seed, device=a.device, out_dir=a.out_dir)
        report["exclude_eval_users"] = bool(a.exclude_eval_users)
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        json.dump(report, open(Path(a.out_dir) / "embedding_report.json", "w"), indent=2)
        print("rapport :", report)
    else:
        z = z_pca
    z = z.astype(np.float32)

    ids = np.concatenate([[0], ids])                       # ligne de padding
    z = np.vstack([np.zeros((1, a.dim), np.float32), z])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item_id": ids, "item_emb_d128": list(z.astype(np.float64))}).to_parquet(
        out / "item_emb_d128.parquet")
    print(f"écrit : {out / 'item_emb_d128.parquet'}  shape={z.shape}")


if __name__ == "__main__":
    main()

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end(tmp_path):
    data = tmp_path / "data"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_data.py"), "--out", str(data), "--n_train", "6000", "--n_eval", "1000"], check=True)
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(ROOT / "train.py"), "--config", str(ROOT / "configs/smoke.yaml"), "--data_dir", str(data), "--out_dir", str(out),
                        "--epochs", "4", "--device", "cpu"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (out / "submission.zip").exists()
    import pandas as pd, zipfile
    with zipfile.ZipFile(out / "submission.zip") as z:
        sub = pd.read_csv(z.open("prediction.csv"))
    assert list(sub.columns) == ["ID", "Task1&2"] and sub["ID"].iloc[0] == 0 and sub["Task1&2"].between(0, 1).all()
    aucs = [float(l.split("valid AUC")[1].split("|")[0]) for l in r.stderr.splitlines() if "valid AUC" in l]
    assert max(aucs) > 0.7, aucs


def test_behavior_embeddings_cascade(tmp_path):
    import json
    import pandas as pd
    data = tmp_path / "data"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_data.py"), "--out", str(data),
                    "--n_train", "6000", "--n_eval", "500"], check=True)
    emb = tmp_path / "emb"
    r = subprocess.run([sys.executable, str(ROOT / "extract_embeddings.py"), "--data_dir", str(data), "--source",
                        "behavior", "--out_dir", str(emb), "--max_rows", "3000", "--pairs", "60000", "--epochs", "3",
                        "--batch", "512", "--device", "cpu", "--exclude_eval_users"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.load(open(emb / "embedding_report.json"))
    assert rep["exclude_eval_users"] is True
    assert rep["recall@10_behavior"] > 0.1, rep        # hasard = 10/400 = 0,025
    e = pd.read_parquet(emb / "item_emb_d128.parquet")
    assert e.iloc[0]["item_id"] == 0 and not any(e.iloc[0]["item_emb_d128"]) and len(e.iloc[1]["item_emb_d128"]) == 128
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(ROOT / "train.py"), "--config", str(ROOT / "configs/smoke.yaml"),
                        "--data_dir", str(data), "--item_emb", str(emb / "item_emb_d128.parquet"),
                        "--out_dir", str(out), "--epochs", "2", "--max_train_rows", "3000", "--device", "cpu"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (out / "submission.zip").exists()

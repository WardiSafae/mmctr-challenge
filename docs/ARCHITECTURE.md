# Architecture de la solution

## Vue d'ensemble

```
        MicroLens_1M_x2 (lecture seule)
  train.parquet | valid.parquet | test_unlabeled.parquet | item_info.parquet | item_raw_feature.parquet
  (hist_seq,    | 340 K lignes  | 343 K lignes, sans     | ids, tags,        | titres, BERT 768-d,
   label)       |               | label                  | embedding 128-d   | CLIP-RN50 1024-d
                                                           (organisateurs)

 TACHE 1 : extract_embeddings.py --source behavior              (environ 2 minutes)
   BERT + CLIP -> L2 par modalité -> standardisation (1 792 d)
   paires (a, b) vues à <= 3 positions dans hist_seq (50 % du train, sans label)
   Tour MLP 1792 -> 512 -> 128 (985 K paramètres), sortie normalisée L2
   perte InfoNCE symétrique, tau = 0,1, négatifs = lot de 4 096 paires, 2 époques
   contrôle : rappel@10 sur paires tenues à l'écart (embedding_report.json)
        |
        v   item_emb_d128.parquet (ligne 0 = padding à zéro)
            (Tâche 2 seule : embeddings des organisateurs d'item_info.parquet)
        |
 TACHE 2 : train.py (mmctr/model.py)                            (environ 25 minutes à 50 %)
   ItemTable : ids réindexés (0 = padding), tags, table d'embeddings figée et standardisée
   item = [ID appris 64 | moyenne des tags 64 | embedding projeté 64] = 192
   [historique (50) + item cible] -> Transformer 2 couches (pré-LN) -> attention guidée par la cible
   + niveaux de likes et de vues -> DCNv2 (3 couches) en parallèle d'un MLP 1024-512-256
   -> tête 64-32 -> logit -> sigmoïde ; BCE, AdamW, LR cosinus, AMP, arrêt anticipé (AUC validation)
        |
        v
   prediction.csv (ID, Task1&2) -> submission.zip -> Codabench
```

## Orchestration et garde-fous

```
run.py --task {2 | 1 | 1and2 | compare}     (50 % du train par défaut, --seed réglable)
   2       -> train.py                                    -> task2/submission.zip
   1       -> extract_embeddings.py + merge_embeddings    -> item_info.parquet pour le DIN fixe
   1and2   -> extract_embeddings.py -> train.py           -> task1and2/submission.zip
   compare -> organisateurs, PCA, comportement (même graine, même sous-ensemble)

Garde-fous : tests/test_smoke.py (données synthétiques au schéma x2),
             scripts/check_leakage.py (chevauchement d'utilisateurs, timestamps),
             embedding_report.json (rappel@10 de l'extracteur contre la PCA)
```

## Pourquoi cette architecture

- **Deux modèles séparés** (cascade) : exigé par le règlement ; l'extracteur coûte environ 2 minutes contre environ 25 pour le CTR à 50 % du train,
  ce qui permet d'itérer sur l'un sans réentraîner l'autre et de comparer les embeddings à CTR constant.
- **L'embedding ne lit que le contenu** : une représentation existe pour chaque vidéo, y compris rares ou nouvelles.
- **Même sous-ensemble du train** pour les embeddings et le CTR : les embeddings n'apprennent jamais de lignes que le CTR n'a pas vues.
- **Un seul point d'entrée** : chaque tâche se reproduit par une commande.

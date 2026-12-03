<div align="center">

# MM-CTR — Embeddings alignés sur le comportement + CTR Transformer / DCNv2

**WWW 2025 · EReL@MIR · Multimodal CTR Prediction Challenge** — jeu MicroLens_1M_x2

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13%20(test%C3%A9)-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A5%202.0-orange) ![Licence](https://img.shields.io/badge/licence-MIT-green) ![AUC test](https://img.shields.io/badge/AUC%20test%20Codabench-0.7496-brightgreen)

</div>

> **En bref.** Les embeddings BERT/CLIP décrivent *ce qu'est* une vidéo, pas *comment elle est consommée*. On apprend un petit réseau
> `f(BERT ⊕ CLIP) → R^128` par apprentissage contrastif sur les historiques de visionnage (sans label), puis on l'injecte dans un modèle CTR
> Transformer + DCNv2 entraîné séparément. **AUC de test Codabench : 0,7496 pour la cascade contre 0,7280 sans l'extracteur (+0,0216)**, écart
> identique à celui de la validation, reproduit sur deux graines, avec un entraînement sur 50 % du train.

| | Tâche 2 seule (embeddings des organisateurs) | **Cascade Tâches 1 & 2 (embeddings comportementaux)** |
|---|---|---|
| AUC validation (graines 2025 / 7) | 0,7287 / 0,7285 | **0,7503 / 0,7500** |
| **AUC test Codabench** (graine 2025) | 0,7280 | **0,7496** |

---

## Sommaire

1. [Formulation du problème](#1-formulation-du-problème)
2. [Architecture de la solution](#2-architecture-de-la-solution)
3. [Approche et justification par tâche](#3-approche-et-justification-par-tâche)
4. [Workflow d'exécution](#4-workflow-dexécution)
5. [Mise en œuvre](#5-mise-en-œuvre)
6. [Choix des hyperparamètres et paramètres fixés](#6-choix-des-hyperparamètres-et-paramètres-fixés)
7. [Résultats et interprétations](#7-résultats-et-interprétations)
8. [Limites et améliorations](#8-limites-et-améliorations)
9. [Conformité au règlement](#9-conformité-au-règlement)
10. [Guide de réutilisation](#10-guide-de-réutilisation)
11. [État de validation et attribution](#11-état-de-validation-et-attribution)
12. [Références et structure du dépôt](#12-références-et-structure-du-dépôt)

---

## 1. Formulation du problème

### 1.1 Contexte

Le **Multimodal CTR Prediction Challenge** (WWW 2025, atelier EReL@MIR) porte sur la recommandation de micro-vidéos : prédire si un utilisateur
va **cliquer** sur une vidéo, en exploitant à la fois le comportement passé et le contenu multimodal (titre, image) des vidéos. Le challenge est
organisé en deux sous-tâches (représentation des vidéos, puis prédiction du clic) et en leur cascade ; le classement est unifié sur l'AUC.

### 1.2 Données (MicroLens_1M_x2, environ 866 Mo)

| Fichier | Contenu | Taille |
|---|---|---|
| `train.parquet` | `user_id`, `item_id` (cible), `timestamp`, `hist_seq` (50 items, complétés par 0 à gauche), `hist_seq_ts`, `label`, `likes_level`, `views_level` | 6 155 540 lignes |
| `valid.parquet` | mêmes colonnes, avec `label` | 340 220 lignes |
| `test_unlabeled.parquet` | mêmes colonnes, **sans** `label` ni `ID` (l'identifiant est l'indice de ligne, à partir de 0) | 343 025 lignes |
| `item_info.parquet` | `item_id`, `item_tags` (`array[5]`), embedding de référence 128-d ; **la ligne `item_id = 0` est un padding à zéro** | 91 718 lignes |
| `item_raw_feature.parquet` | titre, tags, niveaux de likes et de vues, `txt_emb_BERT` (768-d), `img_emb_CLIPRN50` (1 024-d) | 91 717 lignes |

### 1.3 Formalisation

- **Entrée** : un utilisateur dont l'historique est `H = (h_1, …, h_50)` (les 50 dernières vidéos vues) et une vidéo candidate `j`.
- **Sortie** : `p = P(clic = 1 | H, j)`, un score dans `[0, 1]` (taux de clic moyen d'environ 20 %).
- **Métrique** : **AUC** = probabilité qu'un exemple cliqué reçoive un score supérieur à un exemple non cliqué (0,5 = hasard). C'est une mesure de
  *classement* : elle ne dépend ni du seuil de décision ni de la calibration. La perte logarithmique est suivie en complément.

### 1.4 Les trois tâches

| Tâche | Ce qu'on produit | Contraintes principales | Évaluation officielle |
|---|---|---|---|
| **1 — Embeddings** | Un embedding 128-d par vidéo (remplace celui d'`item_info.parquet`) | Données fournies uniquement ; modèles open source ; on peut utiliser les historiques mais pas entraîner de bout en bout avec le CTR | Modèle CTR DIN **fixe** des organisateurs |
| **2 — Modèle CTR** | Un modèle de prédiction du clic | Un seul réseau de neurones entraîné de bout en bout ; ni ensemble ni augmentation de données | Soumission de `prediction.csv` |
| **1 & 2 — Cascade** | Les deux, avec **deux modèles séparés et disjoints** | Seul l'embedding 128-d peut changer ; aucune autre donnée ni variable | Soumission de `prediction.csv` |

Depuis le 2026-10-16, le classement est **unifié** : seule la colonne `Task1&2` est scorée, quelle que soit la tâche.

### 1.5 Faits de structure établis par diagnostic

- **Découpage disjoint par utilisateur** : 0,000 des utilisateurs de validation et de test figurent dans le train (`scripts/check_leakage.py`).
- **Découpage non temporel** : les plages de timestamps des trois splits se recouvrent, avec des médianes quasi identiques.
- **Padding** : l'identifiant 0 est réservé (historiques complétés par 0, première ligne d'`item_info.parquet`).

### 1.6 Format de soumission

`submission.zip` contenant `prediction.csv` avec les colonnes `ID,Task1&2` (probabilités de clic, `ID` de 0 à 343 024).

---

## 2. Architecture de la solution

### 2.1 Vue d'ensemble

![Architecture de la solution](figures/architecture.png)

> **Figure à générer en local** (aucune dépendance autre que LaTeX/TikZ). Depuis la racine du dépôt :
>
> ```bash
> cd figures
> pdflatex architecture.tex                                  # produit architecture.pdf
> pdftoppm -png -r 200 -singlefile architecture.pdf architecture   # produit architecture.png (affichée ci-dessus)
> # sans pdftoppm : magick -density 200 architecture.pdf architecture.png   (ou exporter le PDF en PNG depuis un visionneur)
> ```
>


### 2.2 Lecture de l'architecture

| Bloc | Entrées | Traitement | Sortie |
|---|---|---|---|
| **Tâche 1** (`extract_embeddings.py`) | BERT 768-d + CLIP-RN50 1 024-d de chaque vidéo ; paires de vidéos co-vues dans `hist_seq` (50 % du train) | Normalisation L2 par modalité, z-score, tour MLP 1792 → 512 → 128, perte InfoNCE | `item_emb_d128.parquet` (ligne 0 = padding à zéro) |
| **Tâche 2** (`train.py`) | Historique, vidéo cible, niveaux de likes et de vues, tags, embedding 128-d figé | Représentation d'item 192-d, Transformer sur historique ⊕ cible, attention sur la cible, DCNv2 ∥ MLP | Probabilité de clic, `prediction.csv`, `submission.zip` |
| **Orchestration** (`run.py`) | `--task`, `--rows`, `--seed` | Enchaîne extraction, entraînement, fusion, ablation | Dossiers `task2/`, `task1and2/`, `emb_*/`, `compare_*/` |
| **Garde-fous** | Données réelles ou synthétiques | `tests/`, `scripts/check_leakage.py`, `embedding_report.json` | Vérifications de format, de fuite, de qualité des embeddings |

### 2.3 Principes de conception

1. **Deux modèles séparés** (cascade) : exigé par le règlement, et pratique — l'extracteur coûte environ 2 minutes contre environ 25 pour le CTR à 50 % du train.
2. **L'embedding ne lit que le contenu** : une représentation existe pour *chaque* vidéo, y compris rares ou nouvelles.
3. **Un même sous-ensemble du train** (graine fixe) pour l'embedding et le CTR : l'extracteur n'apprend jamais de lignes que le CTR n'a pas vues.
4. **Un seul point d'entrée** (`run.py`) : chaque tâche se reproduit par une commande, avec graine et part du train réglables.

---

## 3. Approche et justification par tâche

### 3.1 Tâche 1 — embeddings alignés sur le comportement

**Principe.** Apprendre `f : R^1792 → R^128` tel que deux vidéos **vues à la suite** par un même utilisateur aient des embeddings proches.

**Mécanisme.**

| Étape | Détail |
|---|---|
| Contenu | BERT (768) et CLIP-RN50 (1 024) fournis, normalisés en L2 **par modalité**, concaténés (1 792), puis standardisés dimension par dimension |
| Paires positives | Deux items de `hist_seq` distants de 1 à 3 positions, tirés de façon vectorisée ; items réels, distincts ; environ 3,8 M paires d'entraînement (50 % du train) |
| Réseau | `Linear(1792→512)`, `LayerNorm`, `GELU`, `Dropout(0,1)`, `Linear(512→128)`, sortie normalisée L2 ; **un seul réseau partagé** par les deux côtés d'une paire (985 K paramètres) |
| Perte | InfoNCE symétrique, température 0,1, négatifs = autres paires du lot (4 096) ; les entrées hors diagonale désignant le **même item** sont masquées |
| Contrôle | Rappel@10 sur 20 000 paires de séquences tenues à l'écart, comparé à celui d'une PCA 128-d du même contenu |

**Pourquoi ces choix.**

| Choix | Argument | Alternative écartée |
|---|---|---|
| Contenu en entrée, pas l'identifiant | Couvre toutes les vidéos, y compris rares ; pas de mémorisation d'identifiants | item2vec classique (une ligne par identifiant) |
| Apprentissage contrastif à négatifs intra-lot | Peu coûteux, évolutif, standard ; pas de table de négatifs | Softmax complet sur 91 717 items |
| Normalisation L2 + température 0,1 | Similarité cosinus bornée ; cohérente avec la recherche de voisins par produit scalaire | Perte MSE sur les embeddings |
| Masque des doublons dans le lot | Les vidéos populaires apparaissent plusieurs fois par lot : sans masque, un item est son propre négatif | Aucun masque |
| Fenêtre de 3 positions | Capture la co-consommation locale sans diluer avec des paires lointaines | Paires sur tout l'historique |
| Aucun label, aucun item cible | L'extracteur ne peut pas apprendre le label d'un exemple ; respecte le règlement | Entraîner sur les clics |
| Sous-ensemble identique au CTR | Les embeddings n'ont jamais vu de lignes absentes du CTR | Utiliser tout le train |

### 3.2 Tâche 2 — modèle CTR

**Principe.** Prédire le clic en comparant la vidéo candidate à l'historique, puis en modélisant les interactions de caractéristiques.

**Mécanisme.**

| Étape | Détail |
|---|---|
| Représentation d'un item (192-d) | Embedding d'ID appris (64) ⊕ moyenne masquée des embeddings de tags appris (64) ⊕ projection `Linear + LayerNorm` de l'embedding 128-d **figé** (64) |
| Encodage de l'historique | Chaque item de l'historique est concaténé à la cible (384-d) + embedding de position appris, puis Transformer de 2 couches (4 têtes, FFN 768, pré-normalisation, dropout 0,2, masque de padding) |
| Agrégation | Attention guidée par la cible (requête = `Linear` de la cible, softmax masqué) → vecteur d'historique 384-d |
| Interactions | `[cible 192 ⊕ niveaux likes/vues 128 ⊕ historique 384]` = 704 → `CrossNetV2` (3 couches) **en parallèle** d'un MLP 1024-512-256 → concaténation (960) → MLP 64-32 → logit |
| Perte et optimisation | BCE sur logit, AdamW, LR cosinus, précision mixte, écrêtage de gradient (norme 5), arrêt anticipé sur l'AUC de validation |
| Taille | 23 762 817 paramètres, dont 12 022 913 entraînables ; les 11 739 904 restants sont la table d'embeddings figée |

**Pourquoi ces choix.**

| Choix | Argument | Alternative écartée |
|---|---|---|
| Table d'embeddings **figée** + projection apprise | Respecte « pas d'entraînement de bout en bout avec l'extracteur » ; la projection laisse le CTR adapter l'échelle | Affiner l'embedding dans le CTR |
| Cible concaténée à chaque item de l'historique | Encodage conscient de la cible, comme DIN mais avec un Transformer | Encoder l'historique seul |
| Positions apprises sur séquence alignée à droite | L'indice de position équivaut à la récence (dernière interaction = position 49) | Positions sinusoïdales |
| Pré-normalisation | Entraînement stable sans échauffement | Post-norm |
| DCNv2 ∥ MLP | Interactions explicites de degré borné + capacité du MLP | MLP seul |
| Pas d'embedding d'utilisateur | Les utilisateurs de validation et de test sont absents du train | `user_id` embedding |
| Timestamps non utilisés | Le règlement interdit de modifier les variables d'entrée ; gain non mesuré | Features temporelles |

> **Origine.** L'architecture Transformer + DCNv2 s'inspire de l'approche publiée de la solution classée 1re de la Tâche 2 (arXiv:2505.03543).
> C'est une **réimplémentation PyTorch autonome** (FuxiCTR n'est pas utilisé), pas une contribution originale.

### 3.3 Tâches 1 & 2 — la cascade

**Principe.** Entraîner l'extracteur (Tâche 1), figer ses sorties, puis entraîner le CTR (Tâche 2) avec ces embeddings à la place de ceux des organisateurs ; seul l'embedding 128-d d'`item_info.parquet` change.

| Point | Justification |
|---|---|
| Deux modèles disjoints, jamais entraînés conjointement | Exigence du règlement (« pas de joint training, impraticable en production ») |
| Même graine, même sous-ensemble, mêmes hyperparamètres pour les trois bras de l'ablation | Isoler l'effet des embeddings (organisateurs, PCA, comportement) |
| Fichier `item_emb_d128.parquet` comme seul point de contact | Interface simple, vérifiable, au format d'`item_info.parquet` (ligne de padding conservée) |
| Mesure | +0,0216 d'AUC en validation **et** au test Codabench ; la PCA seule n'apporte rien (0,7284 contre 0,7287) |

---

## 4. Workflow d'exécution

### 4.1 Vue séquentielle

```text
 données (Parquet)
        │
        ▼
     run.py ──┬── --task 2 ────────► train.py ───────────────────────────────► task2/submission.zip
              ├── --task 1 ────────► extract_embeddings.py ► merge_embeddings ► task1/item_info.parquet
              │                                                (à évaluer avec le DIN fixe des organisateurs)
              ├── --task 1and2 ────► extract_embeddings.py ► train.py ────────► task1and2/submission.zip
              └── --task compare ──► CTR (organisateurs) ► CTR (PCA) ► CTR (comportement)  → 3 soumissions
```

### 4.2 Commandes

| Objectif | Commande | Sorties | Durée (GPU Kaggle, 50 % du train) |
|---|---|---|---|
| Vérifier l'installation | `pytest -q tests` | `2 passed` | 1 à 2 min (CPU) |
| Tâche 2 | `python run.py --task 2 --data_dir DATA --out_dir out` | `out/task2/` | environ 25 min |
| Tâche 1 | `python run.py --task 1 --data_dir DATA --out_dir out` | `out/emb_behavior/`, `out/task1/item_info.parquet` | environ 2 min |
| Cascade 1 & 2 | `python run.py --task 1and2 --data_dir DATA --out_dir out` | `out/task1and2/` | environ 27 min |
| Ablation à trois bras | `python run.py --task compare --data_dir DATA --out_dir out` | `out/compare_*/` | environ 75 min |
| Autre graine | ajouter `--seed 7` | idem | idem |
| Tout le train | ajouter `--rows 0` | idem | environ 17 min par époque |
| Contrôle de fuite | `python scripts/check_leakage.py --data_dir DATA` | affichage | environ 35 s |
| Reproduire le run complet à 100 % | `python train.py --config configs/final.yaml --data_dir DATA --out_dir out_final` | `out_final/` | environ 50 min |

> `DATA` est le dossier contenant les cinq fichiers Parquet. `1and2` est un alias de `1&2` (évite l'échappement du `&` dans le shell).

### 4.3 Séquence typique d'une session

1. `pip install -r requirements.txt` puis `pytest -q tests`.
2. `python scripts/check_leakage.py --data_dir DATA` (vérifier le découpage).
3. `python run.py --task 2 ...` (référence), puis `python run.py --task 1and2 ...` (cascade).
4. Contrôler `submission.zip` (colonnes `ID,Task1&2`, 343 025 lignes, `ID` de 0 à n−1, aucun NaN), puis le soumettre.

---

## 5. Mise en œuvre

Environ 1 100 lignes de Python, sans dépendance à FuxiCTR.

| Fichier | Rôle | Mécanisme |
|---|---|---|
| `run.py` | Point d'entrée unique | Lance chaque étape comme sous-processus ; propage `--rows`, `--seed`, `--epochs`, `--device` aux deux étages ; alias `1and2` |
| `train.py` | Tâche 2 : entraînement + soumission | Charge la configuration YAML, applique les surcharges, fixe la graine, charge les données, entraîne, valide, prédit le test, écrit `submission.zip` |
| `predict.py` | Régénérer une soumission | Reconstruit le pipeline de données, charge `best.pt`, écrit `submission.zip` |
| `extract_embeddings.py` | Tâche 1 | Sources `provided` (PCA 128-d de BERT ⊕ CLIP), `behavior` (extracteur contrastif), `raw` (recalcul depuis titres et images) ; détecte les colonnes ; écrit `item_emb_d128.parquet` avec la ligne de padding |
| `mmctr/data.py` | Données | Lecture Arrow vectorisée (`_list_to_matrix`) ; `ItemTable` (réindexation, 0 = padding, tags, table figée standardisée) ; `_load_split` (colonnes utiles seulement, sous-ensemble à graine fixe) ; `build_data` ; `iterate` |
| `mmctr/model.py` | Modèle CTR | `MMCTRModel` : représentation d'item, Transformer pré-LN, attention guidée par la cible, `CrossNetV2` ∥ MLP, gestion des historiques vides |
| `mmctr/engine.py` | Boucle d'entraînement | AdamW sur les paramètres entraînables, LR cosinus par époque, AMP, écrêtage, arrêt anticipé, restauration du meilleur état, `write_submission` |
| `mmctr/behavior_embedding.py` | Cœur de la Tâche 1 | `sample_pairs` (paires co-vues), `Tower`, InfoNCE symétrique avec masque de doublons, `recall_at_k`, rapport JSON |
| `mmctr/utils.py` | Utilitaires | Graines, lecture YAML, journal horodaté |
| `configs/default.yaml` | Configuration de référence | 50 % du train, hyperparamètres retenus (section 6) |
| `configs/final.yaml` | Run complet rapporté | 100 % du train, `seq_len 64` (héritage d'une surcharge, voir section 6) |
| `configs/smoke.yaml` | Tests CPU | Modèle minuscule |
| `scripts/make_synthetic_data.py` | Données de test | Mini-jeu au schéma exact de x2, avec structure par groupes |
| `scripts/merge_embeddings.py` | Tâche 1 → DIN fixe | Remplace la colonne d'embedding d'`item_info.parquet`, ligne de padding conservée |
| `scripts/check_leakage.py` | Contrôle de fuite | Plages de timestamps, chevauchement d'utilisateurs, taux « futur » par label ; s'arrête si les utilisateurs sont disjoints |
| `tests/test_smoke.py` | Tests de bout en bout | Tâche 2 (AUC > 0,7, format de soumission) et cascade comportementale (rappel@10, ligne de padding) sur données synthétiques |
| `notebooks/mmctr_kaggle.ipynb` | Exécution sur Kaggle | Localise données et dépôt, lance tests, tâches, ablation, contrôle de fuite |
| `docs/` | Documentation | `SYNTHESE.md` (synthèse), `ARCHITECTURE.md` (schémas texte) |
| `figures/architecture.tex` | Figure | Code TikZ de la vue d'ensemble |

---

## 6. Choix des hyperparamètres et paramètres fixés

### 6.1 Données et prétraitement

| Paramètre | Valeur | Justification |
|---|---|---|
| Part du train | 50 % (3 077 770 lignes), sous-ensemble aléatoire à graine fixe (0) | Coût divisé par deux ; même sous-ensemble pour l'embedding et le CTR ; validation et test toujours complets |
| `seq_len` | 50 | Longueur réelle de `hist_seq` |
| `max_tags` | 5 | Largeur de `item_tags` |
| Variables annexes | `likes_level`, `views_level` (décalées de +1, vocabulaire 12) | 0 réservé au padding |
| Table d'embeddings | Standardisée par dimension, ligne de padding nulle | Échelle homogène avec les autres entrées |
| Colonnes lues | Historique, cible, annexes, label, `ID` | `hist_seq_ts`, `timestamp`, `user_id` ignorés (mémoire, conformité) |

### 6.2 Extracteur (Tâche 1)

| Paramètre | Valeur | Statut |
|---|---|---|
| Fenêtre de co-occurrence | 3 positions | Fixé à l'avance, **non réglé** |
| Température τ | 0,1 | Fixé à l'avance, **non réglé** |
| Paires | 4 M tirées (3 800 227 en entraînement, 20 000 en évaluation) | Fixé |
| Lot | 4 096 | Fixé |
| Époques | 2 | Fixé |
| Réseau | 1792 → 512 → 128, `LayerNorm`, `GELU`, dropout 0,1 | Fixé |
| Optimiseur | AdamW, lr 1e-3, décroissance de poids 1e-4 | Fixé |
| Séquences tenues à l'écart | Lignes d'indice multiple de 20 (~5 %) | Fixé |

### 6.3 Modèle CTR

| Paramètre | Valeur | Justification |
|---|---|---|
| `emb_dim` | 64 (item 192-d, séquence 384-d) | 128 testé et rejeté (voir 6.5) |
| Transformer | 2 couches, 4 têtes (dimension 96), FFN 768, pré-LN | Compromis capacité / coût |
| Dropout | 0,2 | Surapprentissage observé à 4 époques |
| Réseau croisé | 3 couches | Valeur usuelle pour DCNv2 |
| MLP profond / tête | 1024-512-256 / 64-32 | Valeur usuelle |

### 6.4 Entraînement

| Paramètre | Valeur | Justification |
|---|---|---|
| Optimiseur | AdamW, `lr 5e-4`, `weight_decay 1e-5` | Retenu après essais (6.5) |
| Lot | 1 024 | Tient en mémoire GPU avec précision mixte |
| Époques / patience | 3 / 1 | Une 4e époque dégradait la validation à 2M lignes |
| Planificateur | Cosinus par époque (`T_max = epochs`, `min_lr 1e-6`) : LR environ 5e-4, 3,75e-4 puis 1,25e-4 | Régularise un modèle qui surapprend vite |
| Écrêtage de gradient | Norme 5,0 | Robustesse aux pics |
| Précision mixte | Activée sur GPU | Gain de vitesse |
| Graine | 2025 (contrôle de variabilité : 7) | Reproductibilité |

### 6.5 Ce qui a été essayé (AUC de validation, 2 M lignes sauf indication)

| Essai | Résultat | Décision |
|---|---|---|
| Référence (2 époques, `wd 1e-6`, LR constant) | 0,7095 | Point de départ |
| Embeddings PCA (2 époques) | 0,7086 | Pas de gain |
| `emb_dim 128`, dropout 0,1 (3 époques) | 0,7047 ; environ 2,5 fois plus lent | Rejeté |
| `wd 1e-5` + LR cosinus (4 époques) | 0,7169 à l'époque 3 ; 0,7135 à l'époque 4 | Retenu avec 3 époques. *Attention : l'essai est confondu avec une époque supplémentaire par rapport à la référence.* |
| Run complet 100 % (`final.yaml`, 3 époques) | 0,7434 | Rapporté |

### 6.6 Ce qui a été fixé sans réglage (par honnêteté)

Tous les hyperparamètres de l'extracteur ; les dimensions du modèle (sauf `emb_dim`) ; `patience` ; l'écrêtage ; le lot. Ils n'ont pas été optimisés,
ce qui laisse de la marge (section 8). `configs/final.yaml` conserve `seq_len: 64` par fidélité au run rapporté : les historiques ayant une
longueur de 50, ce sont 14 positions de padding masqué, sans effet sur le modèle mais avec environ 28 % de calcul supplémentaire.

---

## 7. Résultats et interprétations

Toutes les valeurs sont des AUC. Entraînement sur Kaggle (GPU) ; validation = 340 220 exemples ; test = 343 025 exemples.

### 7.1 Résultats principaux

| Configuration | Part du train | AUC validation | AUC test Codabench |
|---|---|---|---|
| Tâche 2, embeddings des organisateurs (graine 2025) | 50 % | 0,7287 | **0,7280** |
| Tâche 2, embeddings des organisateurs (graine 7) | 50 % | 0,7285 | non soumis |
| PCA de BERT + CLIP (graine 2025) | 50 % | 0,7284 | non soumis |
| **Cascade, embeddings comportementaux (graine 2025)** | 50 % | **0,7503** | **0,7496** |
| **Cascade, embeddings comportementaux (graine 7)** | 50 % | **0,7500** | non soumis |
| Tâche 2, embeddings des organisateurs | 100 % | 0,7434 | non soumis |

### 7.2 Ablation à 50 % — AUC de validation par époque

| Embeddings | Graine | Époque 1 | Époque 2 | Époque 3 | Perte de validation | Rappel@10 |
|---|---|---|---|---|---|---|
| Organisateurs | 2025 | 0,7051 | 0,7209 | 0,7287 | 0,4471 | n/a |
| Organisateurs | 7 | 0,7056 | 0,7223 | 0,7285 | 0,4474 | n/a |
| PCA | 2025 | 0,7031 | 0,7204 | 0,7284 | 0,4470 | 0,0114 |
| **Comportement** | 2025 | 0,7268 | 0,7440 | **0,7503** | 0,4354 | 0,0305 |
| **Comportement** | 7 | 0,7287 | 0,7432 | **0,7500** | 0,4358 | 0,0281 |

### 7.3 Interprétations

1. **Le gain est réel et confirmé hors sélection.** +0,0216 d'AUC en validation (0,7503 − 0,7287) **et** au test Codabench (0,7496 − 0,7280). L'écart validation → test est de 0,0007 pour les deux soumissions : l'optimisme dû à la sélection sur la validation est très faible.
2. **Il vient de l'alignement sur le comportement, pas d'une recompression du contenu.** La PCA du même contenu donne 0,7284, soit l'AUC des embeddings des organisateurs.
3. **Il est reproductible.** +0,0216 (graine 2025) et +0,0215 (graine 7), pour un écart entre graines de 0,0002 à 0,0003 sur l'AUC finale (deux graines : estimation grossière).
4. **Le signal est immédiatement exploitable.** Le gain est déjà de +0,022 à la première époque, et la perte de validation baisse aussi (0,4471 → 0,4354) : ce n'est pas seulement un effet de classement.
5. **L'extracteur apprend bien la structure comportementale.** Le rappel@10 de paires co-vues est multiplié par 2,7 par rapport à la PCA (0,0305 / 0,0281 contre 0,0114 / 0,0117).
6. **Les données comptent.** Passer de 50 % à 100 % du train améliore la Tâche 2 de +0,0147 (0,7287 → 0,7434) ; la cascade n'a pas été exécutée à 100 %.
7. **Surapprentissage visible.** À 50 % du train, la perte d'entraînement finale de la cascade (0,411) est nettement sous la perte de validation (0,436) ; l'embedding d'ID (5,87 M de paramètres) concentre la capacité.

### 7.4 Validité des mesures

- **Fuite** : aucune possibilité de fuite via l'historique d'un même utilisateur (utilisateurs de validation et de test absents du train). Le découpage n'est pas temporel : un embedding appris sur le train peut refléter des co-occurrences d'*autres* utilisateurs plus récentes que l'exemple évalué, ce qui est le cadre habituel d'un découpage aléatoire par utilisateur et vaut aussi pour le CTR.
- **Comparaisons** : graine, sous-ensemble et hyperparamètres constants entre bras.
- **Biais en sens inverse** : sur les lignes d'entraînement du CTR, les embeddings ont vu l'historique de ces utilisateurs, ce que ne voient pas les utilisateurs de validation et de test ; cela tend à *sous-estimer* le gain.
- **Non comparable** : les scores publiés pour l'ancienne version x1 (labels fuités).

### 7.5 Coûts mesurés (GPU Kaggle)

| Étape | Durée |
|---|---|
| Extracteur (chargement compris) | environ 2 min (25 à 35 s par époque) |
| CTR à 50 % du train | environ 7,5 min par époque, environ 25 min pour 3 époques test compris |
| CTR à 100 % du train | environ 17 min par époque |
| CTR avec `emb_dim 128` | environ 2,5 fois plus long |

---

## 8. Limites et améliorations

### 8.1 Limites

| Limite | Conséquence | Piste |
|---|---|---|
| Cascade évaluée à 50 % du train seulement | Le gain à pleine échelle est inconnu | `run.py --task 1and2 --rows 0` |
| Deux graines seulement (PCA : une) | Variabilité grossièrement estimée | 5 graines, bootstrap sur la validation |
| Sélection de l'époque et des hyperparamètres sur la validation | AUC de validation légèrement optimiste | Le test Codabench l'a confirmé (écart 0,0007) ; validation croisée par utilisateur |
| Hyperparamètres de l'extracteur non réglés | Gain probablement sous-optimal | Balayage fenêtre, τ, largeur, époques |
| Rappel@10 tenu à l'écart par ligne, pas par utilisateur | Indicateur interne un peu optimiste | Séparer par `user_id` |
| Tâche 1 non évaluée avec le DIN fixe | Pas d'évaluation « officielle » de la Tâche 1 | Intégrer le baseline des organisateurs |
| `--source raw` et `predict.py` non exécutés sur données réelles | Code non validé | Les exécuter |
| Surapprentissage de l'embedding d'ID | Écart entraînement / validation | Régularisation dédiée |

### 8.2 Améliorations, par axe

**Tâche 1.** Négatifs difficiles et correction de popularité (logQ) ; paires pondérées par l'écart de temps `hist_seq_ts` (règlement à vérifier) ; paire asymétrique « item suivant » ; tags et niveaux dans l'entrée de contenu (règlement à vérifier) ; dropout de modalité ; affinage des encodeurs en mode `raw` ; entraîner l'extracteur sur des utilisateurs distincts de ceux du CTR.

**Tâche 2.** Dropout d'embedding et décroissance de poids dédiés à l'ID ; planificateur par pas avec échauffement ; données et séquences sur le GPU en `int32`, `torch.compile` ; attention croisée ou variante DIN légère (coût en `O(B·L·D²)`) ; features temporelles (règlement à vérifier). *Interdits pour la Tâche 2 : ensemble de modèles, augmentation de données.*

**Ingénierie.** Versions figées, mode déterministe, configuration et versions consignées dans le checkpoint, tests unitaires ciblés (`_list_to_matrix`, `ItemTable`, `sample_pairs`), intégration continue, évaluation de la Tâche 1 avec le DIN fixe.

---

## 9. Conformité au règlement

| Règle | Comment elle est respectée | Où |
|---|---|---|
| Aucune donnée externe | Seuls les cinq fichiers fournis sont lus | `mmctr/data.py`, `extract_embeddings.py` |
| Modèles open source uniquement | PyTorch ; embeddings BERT/CLIP fournis ; `--source raw` n'utilise que des modèles ouverts | `extract_embeddings.py` |
| Extracteur et CTR **séparés**, jamais de bout en bout | Table d'embeddings figée dans le CTR ; deux étapes indépendantes | `mmctr/model.py`, `run.py` |
| Seul l'embedding 128-d change (Tâches 1 & 2) | Le CTR lit les mêmes fichiers ; `merge_embeddings.py` ne remplace que la colonne d'embedding, ligne de padding conservée | `scripts/merge_embeddings.py` |
| CTR : un seul réseau, de bout en bout | `MMCTRModel` unique, entraîné avec une seule perte | `mmctr/model.py`, `mmctr/engine.py` |
| Pas d'ensemble, pas d'arbres, pas d'augmentation | Aucune moyenne de modèles ni de données synthétiques à l'entraînement | — |
| Historiques d'entraînement autorisés pour la Tâche 1 | Utilisés sans label ni item cible, sur le split train seulement | `mmctr/behavior_embedding.py` |
| Pas de modification des variables d'entrée | `timestamp` et `hist_seq_ts` non utilisés | `mmctr/data.py` |
| Format de soumission `ID,Task1&2` | `prediction.csv` dans `submission.zip`, vérifié (343 025 lignes, `ID` de 0 à n−1) | `mmctr/engine.py` |
| Licence MIT ou Apache 2.0 pour les équipes primées | MIT | `LICENSE` |

---

## 10. Guide de réutilisation

### 10.1 Installation

```bash
git clone <url-du-dépôt> && cd mmctr-challenge
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch, numpy, pandas, pyarrow, scikit-learn, pyyaml, tqdm (+ transformers, pillow pour --source raw)
pytest -q tests                          # 2 tests de bout en bout sur données synthétiques (CPU)
```

### 10.2 Données

Télécharger MicroLens_1M_x2 (ModelScope : `reczoo/MicroLens_1M_x2`, archive d'environ 866 Mo) et extraire les cinq fichiers Parquet dans un dossier `DATA`.
Sur Kaggle ou Colab, écrire les sorties dans le dossier de travail (les entrées sont en lecture seule).

### 10.3 Utilisations courantes

```bash
python run.py --task 2     --data_dir DATA --out_dir out                # CTR, embeddings des organisateurs
python run.py --task 1and2 --data_dir DATA --out_dir out                # cascade complète
python run.py --task 1and2 --data_dir DATA --out_dir out --seed 7       # autre graine
python run.py --task 1and2 --data_dir DATA --out_dir out --rows 0       # tout le train
python train.py --data_dir DATA --item_emb mes_embeddings.parquet --out_dir out_mes_emb   # vos propres embeddings
python predict.py --ckpt out/task1and2/best.pt --item_emb out/emb_behavior/item_emb_d128.parquet   # régénérer une soumission
```

### 10.4 Brancher vos propres embeddings (Tâche 2 ou cascade)

Fournir un fichier Parquet avec les colonnes `item_id` et `item_emb_d128` (vecteurs de 128 flottants) **incluant la ligne `item_id = 0` à zéro**,
puis passer `--item_emb chemin.parquet` à `train.py`. La dimension n'est pas imposée par le modèle (la projection s'adapte), mais le règlement exige 128.

### 10.5 Adapter à un autre jeu de données

Tout passe par le YAML (`configs/default.yaml`) :

| Clé | Rôle |
|---|---|
| `data.dir`, `train`, `valid`, `test`, `item_info` | Chemins des fichiers |
| `data.seq_col` / `seq_len` | Colonne d'historique et longueur (alignée à droite, 0 = padding) |
| `data.side_cols` | Variables catégorielles annexes (entiers ≥ 0) ; ignorées si absentes |
| `data.max_tags` | Largeur de `item_tags` (0 = padding) |
| `data.emb_col` | Colonne d'embedding (détectée par le préfixe `item_emb` si absente) |
| `data.max_train_rows` | Part du train (`null` = tout) |
| `output.id_col`, `pred_columns`, `csv_name` | Format de la soumission |

Contrat des données : `item_info` avec `item_id`, `item_tags` (liste d'entiers) et un embedding ; l'identifiant 0 réservé au padding ; labels binaires dans le train et la validation.

### 10.6 Modifier le modèle ou l'extracteur

| Pour changer… | Éditer |
|---|---|
| Taille du Transformer, du réseau croisé, du MLP | section `model` du YAML |
| Optimiseur, LR, planificateur, époques | section `train` du YAML |
| Fenêtre, température, nombre de paires, époques de l'extracteur | arguments de `extract_embeddings.py` (`--window`, `--tau`, `--pairs`, `--epochs`, `--batch`) |
| Échantillonnage de paires (par exemple pondération par le temps) | `sample_pairs` dans `mmctr/behavior_embedding.py` |
| Architecture CTR | `MMCTRModel` dans `mmctr/model.py` |

### 10.7 Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `KeyError: Colonne d'historique introuvable` | Nom de colonne différent | Régler `data.seq_col` |
| Mémoire GPU insuffisante | Lot trop grand | `train.py --batch_size 512` (avec `run.py` : éditer `train.batch_size` dans le YAML) |
| Mémoire RAM insuffisante | Trop de lignes | `run.py --rows 1000000` (ou `train.py --max_train_rows 1000000`) |
| `--task 1&2` ne fonctionne pas dans le shell | Le `&` est interprété | Utiliser `--task 1and2` |
| Résultats légèrement différents d'une exécution à l'autre sur un autre matériel | Pas de mode déterministe strict | Fixer la graine, accepter ±0,0003 d'AUC |
| `Colonne d'embedding introuvable` | Nom différent de `item_emb_d128` | Renommer la colonne ou régler `data.emb_col` |
| Écriture refusée sur Kaggle | Dossier d'entrée en lecture seule | Écrire dans `/kaggle/working` |

### 10.8 Sorties

`out/task2/`, `out/task1and2/` : `best.pt`, `prediction.csv`, `submission.zip` · `out/emb_behavior/` : `item_emb_d128.parquet`, `embedding_report.json` · `out/task1/item_info.parquet`.

### 10.9 Licence

MIT (voir `LICENSE`). Si vous réutilisez ce code, citer ce dépôt et l'article dont l'architecture CTR s'inspire (section 12).

---

## 11. État de validation et attribution

### 11.1 Ce qui a été exécuté

- **Sur le vrai jeu MicroLens_1M_x2 (Kaggle, GPU)** : chargement des cinq fichiers ; Tâche 2 à 50 % et à 100 % du train ; `extract_embeddings.py` en modes `provided` et `behavior` ; `run.py` (tâches 2, 1, 1 & 2, compare) ; `merge_embeddings.py` ; format de `submission.zip` ; deux soumissions Codabench (graine 2025, 50 % du train) : **0,7496** (cascade) et **0,7280** (Tâche 2).
- **Contrôle de fuite** : 0,000 d'utilisateurs de validation et de test présents dans le train. La version actuelle du script, qui s'arrête proprement dans ce cas, n'a été testée que sur données synthétiques (un jeu sans fuite, un jeu volontairement fuité).
- **Sur données synthétiques** au schéma x2 : les deux tests (`tests/test_smoke.py`).

### 11.2 Ce qui n'a pas été fait

Évaluation de la Tâche 1 avec le modèle DIN fixe des organisateurs ; cascade à 100 % du train ; `--source raw` ; `predict.py` sur données réelles ; réglage de l'extracteur ; plus de deux graines ; rang au classement (à consulter sur la page du challenge).

### 11.3 Technologies

- **Utilisées et exercées** : Python, PyTorch (modèles, entraînement, précision mixte), PyArrow et pandas (Parquet), NumPy, scikit-learn (PCA, AUC, perte logarithmique), PyYAML, tqdm, pytest, Kaggle (GPU), ModelScope (téléchargement).
- **Fournies, non recalculées** : embeddings BERT (768-d) et CLIP-RN50 (1 024-d) de `item_raw_feature.parquet` ; embedding de référence d'`item_info.parquet`.
- **Présentes mais jamais exécutées** : `transformers` et `pillow` (mode `--source raw`).
- **Non utilisées** : FuxiCTR ; le modèle DIN fixe.

### 11.4 Originalité

L'architecture CTR reprend une approche publiée. L'extracteur combine des techniques connues (item2vec, InfoNCE, tour de contenu) : c'est un choix de conception motivé et simple, pas une invention. La contribution propre est cette combinaison, son intégration conforme au règlement et la méthodologie d'évaluation (ablation à graines multiples, contrôle de fuite, honnêteté sur les limites).

---

## 12. Références et structure du dépôt

### 12.1 Références

- Page du challenge MM-CTR (Codabench, compétition 5372) ; jeu `reczoo/MicroLens_1M_x2` (ModelScope) ; baseline `reczoo/WWW2025_MMCTR_Challenge` (FuxiCTR).
- Solution classée 1re : arXiv:2505.03543.
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
- Wang et al., *DCN V2*, WWW 2021 · Zhou et al., *Deep Interest Network*, KDD 2018 · Vaswani et al., *Attention Is All You Need*, 2017.
- Devlin et al., *BERT*, 2019 · Radford et al., *CLIP*, 2021 · van den Oord et al., *Contrastive Predictive Coding (InfoNCE)*, 2018 · Barkan et Koenigstein, *Item2Vec*, 2016.

### 12.2 Structure du dépôt

```text
mmctr-challenge/
├── README.md  LICENSE  requirements.txt  .gitignore
├── run.py  train.py  predict.py  extract_embeddings.py        # points d'entrée
├── configs/      default.yaml  final.yaml  smoke.yaml
├── mmctr/        data.py  model.py  engine.py  behavior_embedding.py  utils.py
├── scripts/      make_synthetic_data.py  merge_embeddings.py  check_leakage.py
├── tests/        test_smoke.py
├── notebooks/    mmctr_kaggle.ipynb
├── docs/         SYNTHESE.md  ARCHITECTURE.md
└── figures/      architecture.tex  (+ architecture.pdf / architecture.png à générer)
```

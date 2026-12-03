# Synthèse du projet MM-CTR — réponse au professeur

*Safae Wardi — Master BDSI, USMBA Fès — novembre 2026*

## 1. Objet

Participation au **Multimodal CTR Prediction Challenge** (WWW 2025, atelier EReL@MIR), sur le jeu **MicroLens_1M_x2** : prédire si un utilisateur
clique sur une vidéo, à partir de l'historique de ses 50 dernières vidéos et de la vidéo candidate. Métrique officielle : **AUC** (classement
unifié sur la colonne `Task1&2`). Le jeu compte 6 155 540 lignes d'entraînement, 340 220 de validation, 343 025 de test et 91 717 vidéos.
Le règlement distingue la **Tâche 1** (embeddings de vidéos de 128 dimensions), la **Tâche 2** (modèle de prédiction du clic) et leur cascade
(**Tâches 1 & 2**, deux modèles séparés). Les trois cas sont traités dans un dépôt autonome (environ 1 100 lignes de Python, licence MIT).

## 2. Solution retenue

**Tâche 1 — embeddings alignés sur le comportement (idée centrale).** Les embeddings BERT et CLIP fournis décrivent ce qu'est une vidéo, pas
comment les utilisateurs la regardent. Un petit réseau (BERT ⊕ CLIP, 1 792 dimensions, vers 128 dimensions, 985 K paramètres) est entraîné par
apprentissage contrastif (InfoNCE) : deux vidéos vues à moins de 3 positions l'une de l'autre dans un même historique doivent avoir des
embeddings proches, les autres vidéos du lot servant de négatifs. Aucun label n'est utilisé. Comme le réseau ne lit que le contenu, il produit un
embedding pour toutes les vidéos, y compris les plus rares.

**Tâche 2 — modèle CTR.** Un Transformer encode l'historique concaténé à la vidéo candidate, une attention guidée par la candidate le résume,
puis un réseau DCNv2 en parallèle d'un MLP produit la probabilité de clic (23,8 M de paramètres dont 12 M entraînables ; la table d'embeddings
multimodaux est figée). Cette architecture s'inspire de la solution classée première décrite dans l'article arXiv:2505.03543 : **ce n'est pas une
contribution originale**. La contribution propre est l'extracteur de la Tâche 1, son intégration conforme au règlement et la méthode d'évaluation.

## 3. Mise en œuvre

| Fichier | Rôle |
|---|---|
| `run.py` | Point d'entrée unique : Tâche 2, Tâche 1, Tâches 1 & 2, ablation à trois bras |
| `mmctr/data.py` | Lecture rapide des Parquet (Arrow), réindexation des items (0 = padding), tables d'embeddings |
| `mmctr/model.py` | Modèle CTR (Transformer + DCNv2) |
| `mmctr/engine.py` | Entraînement (AdamW, LR cosinus, précision mixte), arrêt anticipé, écriture de la soumission |
| `mmctr/behavior_embedding.py` | Extracteur contrastif de la Tâche 1 |
| `extract_embeddings.py`, `train.py`, `predict.py` | Scripts de la Tâche 1 et de la Tâche 2 |
| `scripts/check_leakage.py` | Contrôle de fuite (chevauchement d'utilisateurs, découpage temporel) |
| `tests/` | Tests de bout en bout sur données synthétiques au schéma réel |

L'entraînement utilise **50 % du train** (sous-ensemble aléatoire à graine fixe, le même pour les embeddings et le CTR) ; la validation et le test
sont toujours utilisés en entier. Les exécutions ont été faites sur Kaggle (GPU) : environ 7,5 minutes par époque à 50 % du train.

## 4. Résultats (AUC)

| Configuration | Part du train | AUC validation | AUC test Codabench |
|---|---|---|---|
| Tâche 2, embeddings des organisateurs | 50 % | 0,7287 (graine 7 : 0,7285) | **0,7280** |
| PCA de BERT + CLIP | 50 % | 0,7284 | non soumis |
| **Cascade, embeddings comportementaux** | 50 % | **0,7503** (graine 7 : 0,7500) | **0,7496** |
| Tâche 2, embeddings des organisateurs | 100 % | 0,7434 | non soumis |

- Le gain de la cascade est de **+0,0216 en validation et +0,0216 au test Codabench**, soit environ 100 fois l'écart entre graines (0,0002 à
  0,0003 sur l'AUC finale, deux graines seulement).
- Une simple PCA du contenu n'apporte rien (0,7284 contre 0,7287) : le gain vient de l'alignement sur le comportement, pas d'une recompression.
- Indicateur interne sans label (rappel@10 des paires de vidéos co-vues retrouvées parmi les 10 plus proches voisins) : 0,0305 et 0,0281
  selon la graine, contre 0,0114 et 0,0117 pour la PCA.
- La perte entre validation et test est de 0,0007 pour les deux soumissions : l'optimisme dû à la sélection des hyperparamètres sur la validation est
  très faible. Le rang au classement n'est pas reporté ici (à consulter sur la page du challenge).

## 5. Rigueur de la démarche

- **Fuite de données.** Les embeddings sont appris sur les historiques du train ; un gain illusoire était possible si ces historiques contenaient des
  interactions postérieures à des exemples évalués. Le contrôle montre que **0 % des utilisateurs de validation et de test figurent dans le train**
  (découpage disjoint par utilisateur) et que les plages de timestamps se recouvrent (découpage non temporel). Le gain mesuré correspond donc à un
  transfert de connaissance comportementale entre utilisateurs, et le test Codabench le confirme.
- **Comparaisons propres.** L'ablation garde constants la graine, le sous-ensemble et les hyperparamètres ; deux graines ont été exécutées.
- **Défauts corrigés grâce à l'inspection du vrai schéma** : le padding (`item_id = 0`) était traité comme un vrai item, les tags de padding étaient
  comptés comme un tag, la longueur des historiques était de 50 et non de 64.
- **Réglages de l'extracteur** (fenêtre 3, température 0,1, 2 époques) fixés à l'avance et exécutés une seule fois : aucun réglage sur la validation.

## 6. Limites (à dire clairement)

- Cascade évaluée à 50 % du train seulement ; deux graines ; PCA mesurée sur une seule graine.
- Embeddings de la Tâche 1 **non évalués avec le modèle DIN fixe des organisateurs** (le dépôt produit seulement le fichier `item_info.parquet`).
- Le mode `--source raw` (recalcul de BERT et CLIP depuis les titres et images) n'a jamais été exécuté ; `predict.py` n'a pas été exécuté sur les vraies données.
- Le rappel@10 interne est tenu à l'écart par ligne et non par utilisateur : c'est un indicateur de santé, pas une mesure propre de généralisation.
- Les hyperparamètres de l'extracteur n'ont pas été optimisés ; la sélection de l'époque du CTR s'est faite sur la validation.
- Les valeurs publiées pour l'ancienne version x1 (labels fuités) ne sont pas comparables à celles de x2.

## 7. Pistes d'amélioration

Négatifs difficiles et correction de popularité dans l'apprentissage contrastif ; paires pondérées par l'écart de temps (à vérifier avec le règlement) ;
ajout des tags et des niveaux de likes et de vues à l'entrée de contenu ; régularisation de l'embedding d'identifiant du CTR (surapprentissage visible :
perte 0,41 en entraînement contre 0,44 en validation) ; planificateur par pas avec échauffement ; cascade à 100 % du train avec plus de graines ;
évaluation de la Tâche 1 avec le DIN fixe ; tests unitaires et intégration continue.

## 8. Conformité et attribution

Aucune donnée externe ; extracteur et CTR entraînés séparément, seul l'embedding 128-d d'`item_info.parquet` étant modifié ; CTR en un seul réseau,
sans ensemble ni augmentation de données ; extracteur appris sans label ni item cible. Technologies réellement utilisées : Python, PyTorch, PyArrow,
pandas, NumPy, scikit-learn, PyYAML, pytest, Kaggle (GPU). Les embeddings BERT et CLIP-RN50 sont **fournis** par les organisateurs ; FuxiCTR n'est pas
utilisé ; `transformers` n'intervient que dans le mode `raw`, jamais exécuté.

## 9. Conclusion

Un pipeline complet, reproductible et documenté a été réalisé pour les trois configurations du challenge. L'idée d'aligner les embeddings de contenu
sur le comportement améliore l'AUC de **0,7280 à 0,7496 au test** (+0,0216), gain reproduit sur deux graines et confirmé sur des données
indépendantes de la sélection. Les limites ci-dessus sont explicites ; les prochaines étapes naturelles sont l'évaluation avec le DIN fixe et la
cascade à pleine échelle.

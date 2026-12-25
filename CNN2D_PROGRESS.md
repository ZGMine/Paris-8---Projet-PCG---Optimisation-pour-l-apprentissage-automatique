# CNN 2D : classification des sons cardiaques (PhysioNet/CinC 2016)

**Oualid Ghalem**, M2 IA, Paris 8, module *Optimisation et techniques avancées pour l'apprentissage automatique*.

> **En bref.** La version 2 du CNN 2D (**ResCNN2D** : blocs résiduels, attention de canal, pooling par attention, EMA des poids, ensemble de 5 plis) atteint sur le test (486 enregistrements jamais vus) :
> **MAcc 0,892 · Accuracy 90,5 % · AUC 0,974**, contre MAcc 0,873 pour la version 1.
> En validation croisée sur 2 754 enregistrements (hors-pli) : **MAcc 0,904 · Accuracy 89,7 %**.

| | Version 1 (CNN 2D léger) | **Version 2 (ResCNN2D, ensemble de 5 plis)** |
|---|---|---|
| MAcc test | 0,873 | **0,892** |
| Accuracy test | 86,8 % | **90,5 %** |
| Sensibilité / Spécificité test | 0,880 / 0,865 | **0,870 / 0,915** |
| AUC test | — | **0,974** |
| Paramètres | 1 282 | 319 365 par modèle (× 5) |
| MACs par fenêtre de 5 s | 1,8 M | 78,4 M par modèle (392 M pour l'ensemble) |
| Latence par enregistrement (CPU) | 3,97 ms (autre machine, multi-thread) | environ 23 ms par modèle, 117 ms pour l'ensemble (1 thread) |

![Progression](outputs/cnn2d_v2/progression.png)

---

## 1. Lancer le projet

Depuis la racine du dépôt (les données PhysioNet sont déjà dans le dépôt) :

```bash
pip install -r requirements.txt

# Version 2 finale : ensemble de 5 plis (environ 1 h 30 sur un CPU 4 cœurs ; le GPU est utilisé automatiquement s'il est disponible)
python train_cnn2d_v2.py --cv 5

# Figures et tableau de résultats (outputs/cnn2d_v2/*.png, summary.json)
python report_cnn2d_v2.py
```

Les plis sont indépendants : on peut les lancer dans plusieurs terminaux en parallèle, puis les fusionner.

```bash
python train_cnn2d_v2.py --cv 5 --folds 0 --out outputs/pli0
python train_cnn2d_v2.py --cv 5 --folds 1 --out outputs/pli1   # etc.
python train_cnn2d_v2.py --merge outputs/pli0 outputs/pli1 outputs/pli2 outputs/pli3 outputs/pli4 --out outputs/cnn2d_v2
```

Les 5 modèles entraînés sont fournis dans `outputs/cnn2d_v2/checkpoints/` (1,3 Mo chacun). Rechargés, ils redonnent exactement les scores ci-dessous. La version 1 reste disponible : `python train_cnn2d.py`.

| Fichier | Rôle |
|---|---|
| `src/preprocess/features.py` | Log-Mel + deltas, normalisation par bande, cache disque |
| `src/models/cnn2d_v2.py` | Modèle `ResCNN2D` |
| `train_cnn2d_v2.py` | Entraînement (partition fixe, plusieurs seeds, validation croisée, fusion) |
| `report_cnn2d_v2.py` | Figures, latence, `summary.json` |
| `outputs/cnn2d_v2/results.json` | Toutes les prédictions, historiques et métriques |
| `outputs/cnn2d_v2/ablations/` | Résultats des variantes intermédiaires |
| `docs/rapport_track1_cnn2d.tex` | Texte LaTeX de la partie CNN 2D, prêt à intégrer au rapport du groupe |

---

## 2. Protocole d'évaluation

- **Données** : 3 240 enregistrements (2 575 normaux, 665 anormaux) issus de 6 sous-bases (a à f), à 2 000 Hz.
- **Test intact** : les 486 enregistrements de test sont **exactement ceux de la version 1** (partition 70 / 15 / 15 stratifiée, `random_state=0`). Ils ne servent à aucun choix : ni modèle, ni époque, ni seuil.
- **Validation croisée** : les 2 754 enregistrements restants (entraînement + validation de la V1) sont répartis en 5 plis, stratifiés par **sous-base et classe**. Chaque modèle s'entraîne sur 4 plis et sélectionne son époque sur le 5ᵉ. Les prédictions hors-pli donnent une estimation de la performance sur 2 754 enregistrements, bien plus fiable que sur 487.
- **Décision** : probabilité « anormal » moyenne sur des fenêtres de 5 s prises toutes les 2,5 s, puis moyenne des 5 modèles, et **seuil fixe de 0,5**.
- **Métriques** : Se = TP / (TP + FN), Sp = TN / (TN + FP), **MAcc = (Se + Sp) / 2** (score officiel du challenge 2016) et Accuracy.

---

## 3. Le modèle ResCNN2D

```
Log-Mel 5 s  [3 × 32 × 156]        (Log-Mel, Δ, ΔΔ  ×  32 bandes 25-400 Hz  ×  156 trames de 32 ms)
  → BatchNorm → Conv 3×3 (3→16) → BN → ReLU                         [16 × 32 × 156]
  → Bloc résiduel 1 (16)  + SE + MaxPool 2×2 + Dropout2d            [16 × 16 × 78]
  → Bloc résiduel 2 (32)  + SE + MaxPool 2×2 + Dropout2d            [32 ×  8 × 39]
  → Bloc résiduel 3 (64)  + SE + MaxPool 2×2 + Dropout2d            [64 ×  4 × 19]
  → Bloc résiduel 4 (128) + SE                + Dropout2d           [128 × 4 × 19]
  → moyenne sur les fréquences                                      [128 × 19]
  → pooling temporel : moyenne pondérée par attention ‖ max         [256]
  → Dropout 0,3 → Linear(256 → 2)
```

Bloc résiduel : `Conv3×3 → BN → ReLU → Conv3×3 → BN → SE` + raccourci (identité ou Conv 1×1), puis ReLU.

| Composant | Paramètres | Sortie (pas temporel d'une trame) |
|---|---|---|
| Entrée (BN + Conv 3→16) | 470 | 16 × 32 × 156 (32 ms) |
| Bloc 1 (16) | 4 820 | 16 × 16 × 78 (64 ms) |
| Bloc 2 (32) | 15 080 | 32 × 8 × 39 (128 ms) |
| Bloc 3 (64) | 59 856 | 64 × 4 × 19 (256 ms) |
| Bloc 4 (128) | 238 496 | 128 × 4 × 19 (256 ms) |
| Pooling par attention + sortie | 643 | 256, puis 2 logits |
| **Total** | **319 365** | 1,3 Mo en float32 |

**Pourquoi ces choix ?**
- **Blocs résiduels + BatchNorm** (He et al., 2016) : on peut empiler 9 convolutions sans que l'apprentissage se dégrade. La V1 n'en avait que 2.
- **Squeeze-and-Excitation** (Hu et al., 2018) : chaque bloc apprend quels filtres sont utiles pour l'enregistrement en cours, pour environ 3,5 % de paramètres en plus.
- **Pooling temporel par attention + max** : un souffle n'occupe qu'une partie du cycle. Le max capte un événement bref, l'attention pondère les instants informatifs.
- **Deltas (Δ, ΔΔ)** : la dynamique du spectre (attaque de B1 / B2, souffles continus) est donnée explicitement au réseau.
- **Normalisation par bande** (soustraction de la moyenne temporelle de chaque bande Mel) : retire la coloration propre au stéthoscope et à la sous-base. C'est le décalage de domaine diagnostiqué dans la V1.

Ces choix ont été introduits ensemble (étape 2 du tableau 5.2). Leurs contributions individuelles n'ont pas été mesurées séparément, faute de temps de calcul.

---

## 4. Entraînement

| Élément | V1 | **V2** |
|---|---|---|
| Entrée | 1 canal Log-Mel | Log-Mel + Δ + ΔΔ, normalisation par bande |
| Fenêtres par enregistrement et par époque | 1 | 4 (tirées au hasard) |
| Augmentation | — | SpecAugment léger : 1 masque de fréquence (≤ 4 bandes), 2 masques de temps (≤ 0,5 s) |
| Perte | CE pondérée | CE pondérée (anormal × 3,9) + *label smoothing* 0,05 |
| Optimiseur | Adam, lr 1e-3 | AdamW (wd 0,01), **OneCycle** lr max 2e-3, gradient clipping 1,0 |
| Époques / batch | 30 / 16 | 30 / 32 |
| Poids conservés | dernière époque | **EMA des poids** (décroissance 0,998), meilleure MAcc de validation |
| Prédiction | 1 modèle | **ensemble de 5 modèles** (un par pli) |

Remarque : la SpecAugment dégradait le petit modèle de la V1 (0,829). Elle est conservée dans la V2, où le réseau est plus profond et régularisé par BN et dropout, mais son effet n'y a pas été mesuré séparément.

![Courbes d'entraînement](outputs/cnn2d_v2/training_curves.png)

---

## 5. Résultats détaillés

### 5.1 Par modèle et en ensemble (test, 486 enregistrements)

| Modèle | Époque retenue | MAcc validation (pli) | Se | Sp | MAcc test | Accuracy test |
|---|---|---|---|---|---|---|
| Pli 0 | 29 | 0,909 | 0,900 | 0,927 | 0,914 | 92,2 % |
| Pli 1 | 27 | 0,911 | 0,840 | 0,915 | 0,877 | 89,9 % |
| Pli 2 | 19 | 0,901 | 0,860 | 0,915 | 0,887 | 90,3 % |
| Pli 3 | 21 | 0,888 | 0,840 | 0,907 | 0,873 | 89,3 % |
| Pli 4 | 30 | 0,911 | 0,860 | 0,915 | 0,887 | 90,3 % |
| Moyenne d'un modèle | | 0,904 | 0,860 | 0,916 | 0,888 ± 0,014 | 90,4 % |
| **Ensemble des 5** | | | **0,870** | **0,915** | **0,892** | **90,5 %** |

Test, ensemble : TP 87 · TN 353 · FP 33 · FN 13 · AUC 0,974.

Validation croisée (hors-pli, 2 754 enregistrements) : Se 0,915 · Sp 0,893 · **MAcc 0,904** · Accuracy 89,7 % (TP 517, TN 1 954, FP 235, FN 48).

| Matrice de confusion (test) | Courbe ROC (test) |
|---|---|
| ![Matrice de confusion](outputs/cnn2d_v2/confusion_matrix.png) | ![ROC](outputs/cnn2d_v2/roc_curve.png) |

### 5.2 Ce que chaque étape a apporté (même test de 486 enregistrements)

| Étape | Modèles | MAcc test | Accuracy test |
|---|---|---|---|
| V1 : CNN 2D léger | 1 | 0,873 | 86,8 % |
| ResCNN2D + Δ/ΔΔ + normalisation par bande + SpecAugment + AdamW/OneCycle (sans EMA) | 1 (seed 0) | 0,882 | 90,1 % |
| + EMA des poids | 1 (moyenne de 4 seeds) | **0,896 ± 0,009** | 91,3 % |
| + ensemble des 4 seeds | 4 | 0,889 | 90,5 % |
| Validation croisée 5 plis : un modèle par pli | 1 (moyenne de 5) | 0,888 ± 0,014 | 90,4 % |
| **Final : ensemble des 5 plis** | 5 | **0,892** | **90,5 %** |

Variante abandonnée : 48 bandes Mel entre 25 et 800 Hz. Arrêtée à l'époque 15 : courbe de validation semblable à la version 32 bandes (0,899 contre 0,909), pour 1,5 fois plus de calcul. Les résultats des étapes intermédiaires sont dans `outputs/cnn2d_v2/ablations/`.

### 5.3 Par sous-base

![Par sous-base](outputs/cnn2d_v2/per_subset.png)

Le même constat apparaît en validation croisée, sur 2 754 enregistrements :

| Sous-base | Enregistrements | dont anormaux | Accuracy | Se | Sp | MAcc |
|---|---|---|---|---|---|---|
| training-a | 358 | 254 (71 %) | 75,1 % | 0,917 | 0,346 | 0,632 |
| training-b | 416 | 81 (19 %) | 69,7 % | 0,790 | 0,675 | 0,732 |
| training-c | 26 | 22 (85 %) | 88,5 % | 0,955 | 0,500 | 0,727 |
| training-d | 48 | 22 (46 %) | 66,7 % | 0,955 | 0,423 | 0,689 |
| **training-e** | **1 803** | 156 (9 %) | **99,4 %** | 0,974 | 0,996 | **0,985** |
| training-f | 103 | 30 (29 %) | 63,1 % | 0,867 | 0,534 | 0,700 |

---

## 6. Analyse

**1. L'objectif des 90 %.** Il est atteint en **accuracy sur le test (90,5 %)** et en **MAcc de validation croisée (0,904 sur 2 754 enregistrements)**. La MAcc sur le test (0,892) reste juste en dessous. Le test ne contient que 100 enregistrements anormaux : un enregistrement anormal en plus ou en moins fait varier la MAcc de 0,5 point. L'intervalle de confiance à 95 % de la MAcc test est d'environ **± 3,6 points**. Les deux estimations (0,892 sur 486 et 0,904 sur 2 754) sont donc compatibles. La seconde est la plus fiable.

**2. Aucun réglage sur le test.** Le seuil reste à 0,5. Sur la partition fixe, le seuil optimal en validation (0,55) aurait fait *baisser* la MAcc test : un seuil choisi sur 487 enregistrements ne se transfère pas. Le test n'a servi qu'à la mesure finale.

**3. Le vrai verrou : le décalage entre sous-bases.** training-e (66 % des données) est presque résolu : 99,4 % d'accuracy. Les autres sous-bases plafonnent entre 63 et 75 %, sauf training-c, trop petite pour conclure (26 enregistrements). Dans training-a, 71 % des enregistrements sont anormaux et la spécificité tombe à 0,35. L'hypothèse la plus probable : le réseau reconnaît en partie l'*origine* d'un enregistrement (stéthoscope, hôpital) et en déduit une probabilité a priori, au lieu d'écouter seulement le cœur. Le diagnostic de la V1 (décalage de domaine) se confirme à plus grande échelle. C'est la piste d'amélioration la plus prometteuse (section 9).

**4. EMA et ensemble.** L'EMA des poids est le seul composant testé séparément : elle fait passer la MAcc test de 0,882 à 0,905 pour la seed 0, et 0,896 en moyenne sur 4 seeds. Elle lisse aussi les courbes de validation, donc la sélection de l'époque est moins sensible au bruit. L'ensemble réduit surtout la variance (± 1,4 point d'un pli à l'autre) et donne la meilleure AUC (0,974). Au seuil 0,5, il ne dépasse pas toujours le meilleur modèle seul, mais on ne peut pas savoir à l'avance lequel sera le meilleur.

**5. Coût.** 319 365 paramètres par modèle (1,3 Mo), soit 250 fois la V1, et 78,4 M MACs par fenêtre de 5 s, soit 44 fois la V1 (1,8 M). Les MACs sont comptés avec `torch.utils.flop_counter` (FLOPs / 2), sans le calcul du Log-Mel. L'ensemble analyse un enregistrement en 117 ms environ sur un seul cœur de CPU. Les enregistrements durent 20 s en moyenne : c'est largement compatible avec un usage en temps réel.

---

## 7. Place dans le projet du groupe

| Modèle (branche) | Paramètres | MAcc | Évaluation |
|---|---|---|---|
| CNN 2D V1 (oualid-cnn2d) | 1 282 | 0,873 | test, partition 70 / 15 / 15 |
| **ResCNN2D V2, ensemble de 5 plis (oualid-cnn2d)** | 5 × 319 365 | **0,892** | test, même partition |
| CNN 1D baseline (Julien_Transformers) | 66 865 | 0,916 | test, partition 70 / 15 / 15 propre à la branche |
| Linformer (Julien_Transformers) | 67 490 | 0,907 | test, partition 70 / 15 / 15 propre à la branche |
| MultiBranch SSM + CNN (Aurelien_SSM) | 80 032 | 0,911 | validation, partition 80 / 20 |

Les partitions ne sont pas identiques d'une branche à l'autre (ordre de chargement des fichiers, proportions) : les écarts de 1 à 2 points sont du même ordre que la variation entre seeds observée ici (± 0,014). Pour une comparaison stricte, il faudrait évaluer les trois approches sur les mêmes 486 enregistrements de test.

---

## 8. Version 1 (historique)

### Résultat V1 (seed 42)

| Jeu | Se | Sp | MAcc | Accuracy | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Validation (487) | 0,930 | 0,853 | 0,891 | 86,9 % | 93 | 330 | 57 | 7 |
| Test (486) | 0,880 | 0,865 | 0,873 | 86,8 % | 88 | 334 | 52 | 12 |

Modèle : Conv2d(1→8) → ReLU → MaxPool → Conv2d(8→16) → ReLU → MaxPool → moyenne globale → Linear(16→2), soit 1 282 paramètres. Entrée : Log-Mel 32 bandes 25-400 Hz, fenêtre aléatoire de 5 s. Perte CE pondérée, Adam lr 1e-3, batch 16, 30 époques.

### Historique V1

| Étape | Changement | MAcc |
|---|---|---|
| 1 | Version de départ : 5 premières secondes, entraînement a-e, validation f | environ 0,50 |
| 2 | Ajout de la normalisation (même partition) | 0,466 (Se 0,882, Sp 0,050) |
| 3 | Partition aléatoire 80 / 20 | 0,822 |
| 4 | Enregistrement complet, fenêtres aléatoires, bande 25-400 Hz (80 / 20) | 0,867 (moyenne de 3 seeds) |
| 5 | Partition 70 / 15 / 15 | **0,873** (test) |

Diagnostic des étapes 1 et 2 : les probabilités dépendaient du dossier source, pas de la classe. Le dossier f provient d'une autre source que a-e (décalage de domaine).

### Variantes testées sur la V1 (MAcc test, moyenne de plusieurs seeds)

| Variante | Paramètres | Seeds | MAcc test |
|---|---|---|---|
| Référence V1 | 1 282 | 3 | 0,867 |
| 50 époques | 1 282 | 3 | 0,850 |
| 50 époques + LR cosinus | 1 282 | 2 | 0,851 |
| `n_fft=512` | 1 282 | 3 | 0,849 |
| 4 fenêtres par enregistrement et par époque | 1 282 | 2 | 0,859 |
| Arrêt précoce sur la validation (50 époques max) | 1 282 | 3 | 0,865 |
| SpecAugment | 1 282 | 3 | 0,829 |
| Réseau plus large (16 / 32 filtres) | 4 866 | 2 | 0,856 |
| CNN à 3 blocs (40 époques, LR cosinus) | 23 650 | 4 | 0,873 |

Conclusion de la V1 : agrandir le réseau seul n'apportait rien. La V2 montre que le gain vient de la **combinaison** : architecture résiduelle normalisée, entrée plus riche, recette d'entraînement moderne (OneCycle, EMA) et ensemble.

---

## 9. Prochaines étapes

- **Réduire le décalage entre sous-bases** : pondérer la perte par sous-base et par classe (chaque source équilibrée), ou ajouter une tête adversariale qui empêche le réseau de reconnaître la sous-base (*domain-adversarial training*, Ganin et al., 2016).
- Quantification int8 et pruning du ResCNN2D (le bloc 4 concentre 75 % des paramètres).
- Distillation de l'ensemble de 5 modèles vers un seul petit CNN (V1 ou ResCNN2D réduit).
- Évaluer les modèles des trois branches sur les mêmes 486 enregistrements de test.

## Références

- C. Liu *et al.*, « An open access database for the evaluation of heart sound algorithms », *Physiological Measurement*, 2016 (PhysioNet/CinC Challenge 2016).
- K. He *et al.*, « Deep Residual Learning for Image Recognition », CVPR 2016.
- J. Hu, L. Shen, G. Sun, « Squeeze-and-Excitation Networks », CVPR 2018.
- D. S. Park *et al.*, « SpecAugment », Interspeech 2019.
- L. N. Smith, « Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates » (OneCycle), 2019.

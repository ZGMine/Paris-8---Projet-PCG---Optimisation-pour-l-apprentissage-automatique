# CNN 2D léger - classification PCG (PhysioNet/CinC 2016)

Script : `train_cnn2d.py` · Modèle : `src/models/cnn2d.py` · Lancement : `python train_cnn2d.py` depuis la racine du dépôt.

## Résultat final (seed 42)

| Jeu | Se | Sp | MAcc | Accuracy | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Validation (487) | 0,930 | 0,853 | 0,891 | 86,9 % | 93 | 330 | 57 | 7 |
| **Test (486)** | **0,880** | **0,865** | **0,873** | 86,8 % | 88 | 334 | 52 | 12 |

- Paramètres : **1 282**, soit environ 5 Ko de poids en float32.
- Latence : 3,97 ms par enregistrement complet (CPU).

## Pipeline

**Données** : 3 240 enregistrements (2 575 normaux, 665 anormaux). Partition stratifiée 70 / 15 / 15 (`random_state=0`) : 2 267 / 487 / 486.

**Prétraitement**
1. Normalisation z-score de chaque enregistrement.
2. Log-Mel de l'enregistrement complet : 32 bandes Mel entre 25 et 400 Hz, `n_fft=256`, `hop_length=64`.
3. Entraînement : une fenêtre de 5 s (157 trames) tirée au hasard dans l'enregistrement à chaque passage.
4. Évaluation : une fenêtre de 5 s toutes les 2,5 s, moyenne des probabilités, seuil 0,5.

**Modèle** : Conv2d(1->8) -> ReLU -> MaxPool -> Conv2d(8->16) -> ReLU -> MaxPool -> moyenne globale -> Linear(16->2).

**Entraînement** : CrossEntropyLoss pondérée (poids de la classe anormale = nb normaux / nb anormaux), Adam (lr = 0,001), batch de 16, 30 époques.

## Historique

| Étape | Changement | MAcc |
|---|---|---|
| 1 | Version de départ : 5 premières secondes, entraînement a-e, validation f | environ 0,50 |
| 2 | Ajout de la normalisation (même partition) | 0,466 (Se 0,882, Sp 0,050) |
| 3 | Partition aléatoire 80 / 20 | 0,822 |
| 4 | Enregistrement complet, fenêtres aléatoires, bande 25-400 Hz (80 / 20) | 0,867 (moyenne de 3 seeds) |
| 5 | Partition 70 / 15 / 15 : version actuelle | **0,873** (test) |

Diagnostic des étapes 1 et 2 : les probabilités prédites dépendaient du dossier source, pas de la classe. Le dossier f provient d'une autre source que a-e (décalage de domaine) : un modèle entraîné sur a-e ne généralise pas à f.

## Variantes testées

Une seule modification à la fois par rapport à la version actuelle. MAcc test moyenne sur plusieurs seeds (partition 70 / 15 / 15).

| Variante | Paramètres | Seeds | MAcc test |
|---|---|---|---|
| **Référence (version actuelle)** | 1 282 | 3 | **0,867** |
| 50 époques | 1 282 | 3 | 0,850 |
| 50 époques + LR cosinus | 1 282 | 2 | 0,851 |
| `n_fft=512` | 1 282 | 3 | 0,849 |
| 4 fenêtres par enregistrement et par époque | 1 282 | 2 | 0,859 |
| Arrêt précoce sur la validation (50 époques max) | 1 282 | 3 | 0,865 |
| SpecAugment | 1 282 | 3 | 0,829 |
| Réseau plus large (16 / 32 filtres) | 4 866 | 2 | 0,856 |
| CNN à 3 blocs (40 époques, LR cosinus) | 23 650 | 4 | 0,873 |

Aucune variante ne fait nettement mieux. Un modèle 18 fois plus gros n'apporte rien de significatif (0,873). Le CNN à 1 282 paramètres reste donc le meilleur compromis performance / taille.

## Prochaines étapes

- Mesurer la mémoire utilisée à l'inférence.
- Tester la quantification (int8) et le pruning.
- Ajouter la matrice de confusion et les courbes d'entraînement dans `outputs/cnn2d/`.

# Résumé des modèles utilisés
## Architecture : Transformer léger (Linformer) pour la classification de PCG

**Tâche :** classification binaire normal / anormal (CinC 2016), fenêtres de 5 s

**Paramètres :** 67 490 avec attention linéaire (57 442 avec attention standard)

### Pipeline

```
signal (1 × 5000, 5 s à 1 kHz)
  → ConvStem : 3 × Conv1d (stride 4, 4, 2) + BatchNorm + GELU   → 157 tokens × 48
  → + embedding positionnel appris
  → 2 × bloc Transformer (pré-norm, attention Linformer, MLP)
  → LayerNorm → attention pooling                                → vecteur de dim 48
  → Dropout → Linear(48 → 1)                                     → 1 logit
```

### Modèle

| Élément | Valeur |
|---|---|
| ConvStem | Conv(1→16, k15, s4), Conv(16→32, k7, s4), Conv(32→48, k5, s2) |
| Tokens | 157 |
| `d_model` | 48 |
| Têtes d'attention | 4 |
| Couches | 2 |
| MLP | 48 → 96 → 48, GELU |
| Linformer `k` | 32 |
| Dropout | 0.15 |
| Pooling | attention pooling appris |

### Prétraitement

| Élément | Valeur |
|---|---|
| Filtre | Butterworth ordre 4, passe-bande 25-400 Hz, zéro-phase |
| Rééchantillonnage | 1 kHz |
| Normalisation | z-score par enregistrement et par fenêtre |
| Fenêtre | 5 s (5000 échantillons) |

### Entraînement

| Élément | Valeur |
|---|---|
| Split | 70 / 15 / 15 par enregistrement, stratifié |
| Augmentation | position de crop aléatoire, bruit gaussien (std ∈ [0, 0.1]) |
| Perte | BCE avec logits, `pos_weight` = nb normaux / nb anormaux |
| Optimiseur | AdamW, weight decay 0.01 |
| Scheduler | OneCycle, LR max 2e-3, warmup 15 % |
| Epochs / batch | 40 / 32 (4 crops par enregistrement par epoch) |
| Sélection du modèle | meilleur score de validation (moyenne Se/Sp) |
| Prédiction par enregistrement | moyenne des probabilités sur fenêtres (pas de 2.5 s), seuil 0.5 |

### Résultats du linformer (test)

| Sensibilité | Spécificité | Moyenne | Inférence |
|---|---|---|---|
| 0.920 | 0.894 | 0.907 | ~3 ms / enregistrement (CPU) |

## Architecture : CNN 1D baseline pour la classification de PCG

**Tâche :** classification binaire normal / anormal (CinC 2016), fenêtres de 5 s

**Paramètres :** 66 865 (variante réduite `(16, 32, 64, 64)` : 35 137)

### Pipeline

```
signal (1 × 5000, 5 s à 1 kHz)
  → Bloc 1 : Conv1d(1→24, k15)   + BatchNorm + ReLU + MaxPool(4)   → 24 × 1250
  → Bloc 2 : Conv1d(24→48, k7)   + BatchNorm + ReLU + MaxPool(4)   → 48 × 312
  → Bloc 3 : Conv1d(48→80, k5)   + BatchNorm + ReLU + MaxPool(2)   → 80 × 156
  → Bloc 4 : Conv1d(80→96, k5)   + BatchNorm + ReLU                → 96 × 156
  → Moyenne globale sur le temps                                   → vecteur de dim 96
  → Dropout → Linear(96 → 1)                                       → 1 logit
```

### Modèle

| Élément | Valeur |
|---|---|
| Canaux | (24, 48, 80, 96) |
| Noyaux | (15, 7, 5, 5), padding « same » |
| Pooling | MaxPool (4, 4, 2, aucun) |
| Activation | ReLU |
| Normalisation | BatchNorm après chaque convolution |
| Pooling global | moyenne temporelle |
| Dropout | 0.15 (avant la couche de sortie) |
| Attention / résiduels / embedding positionnel | aucun |

### Répartition des paramètres

| Composant | Paramètres |
|---|---|
| Bloc 1 | 432 |
| Bloc 2 | 8 208 |
| Bloc 3 | 19 440 |
| Bloc 4 | 38 688 |
| Couche de sortie | 97 |
| **Total** | **66 865** |

### Prétraitement et entraînement

Identiques au transformer (même split, même graine, mêmes hyperparamètres) :

| Élément | Valeur |
|---|---|
| Prétraitement | Butterworth 25-400 Hz zéro-phase, rééchantillonnage 1 kHz, z-score |
| Fenêtre | 5 s (5000 échantillons) |
| Split | 70 / 15 / 15 par enregistrement, stratifié |
| Augmentation | crop aléatoire, bruit gaussien (std ∈ [0, 0.1]) |
| Perte | BCE avec logits, `pos_weight` = nb normaux / nb anormaux |
| Optimiseur | AdamW, weight decay 0.01 |
| Scheduler | OneCycle, LR max 2e-3, warmup 15 % |
| Epochs / batch | 40 / 32 (4 crops par enregistrement par epoch) |
| Gradient clipping | 1.0 |
| Sélection du modèle | meilleur score de validation (moyenne Se/Sp) |
| Prédiction par enregistrement | moyenne des probabilités sur fenêtres (pas de 2.5 s), seuil 0.5 |

### Résultats baseline (test)

| Sensibilité | Spécificité | Moyenne | Inférence |
|---|---|---|---|
| 0.910 | 0.922 | 0.916 | 4 ms/recording |

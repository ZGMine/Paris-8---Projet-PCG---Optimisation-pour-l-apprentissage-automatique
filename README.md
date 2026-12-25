# Classer les sons du cœur avec un CNN 2D : jusqu'où la taille aide-t-elle ?

> Master 2 I2A, Université Paris 8 · Module « Optimisation et techniques avancées pour l'apprentissage automatique »<br/>
> Branche `oualid-cnn2d` · Piste 1 du projet de groupe (CNN 2D sur spectrogrammes) · Oualid GHALEM

<p align="center">
  <img src="outputs/cnn2d_v2/progression.png" alt="Progression de la MAcc sur le test, de la V1 à la V2" width="820"/><br/>
  <sub>De la V1 à la V2 : MAcc sur les mêmes 486 enregistrements de test.</sub>
</p>

## En bref

Un phonocardiogramme (PCG), c'est le son du cœur enregistré au stéthoscope. Le but du projet est de dire si un enregistrement est **normal ou anormal**, avec des modèles assez légers pour tourner sur un appareil portable.

Je suis parti d'un très petit CNN 2D (1 282 paramètres), puis j'ai construit un réseau **250 fois plus gros** pour voir ce que la taille apporte vraiment.

- **Résultat :** 90,5 % d'accuracy et une MAcc de 0,892 sur le test, et une MAcc de 0,904 en validation croisée.
- **Ce que j'en retiens :** la taille aide peu (+1,9 point de MAcc). Ce qui limite vraiment, ce sont les différences entre les hôpitaux qui ont enregistré les sons.

## Le projet de groupe

| Piste | Membre | Branche |
|---|---|---|
| 1. CNN 2D sur spectrogrammes | Oualid GHALEM | `oualid-cnn2d` (cette branche) |
| 2. Transformer, Linformer et CNN 1D | Julien Angenard | [`Julien_Transformers`](https://github.com/ZGMine/Enhancing-Hybrid-CNN-Architectures-with-a-State-Space-Model-for-Phonocardiogram-Classification/tree/Julien_Transformers) |
| 3. SSM, modèle hybride et rapport du groupe | Aurélien Blanco | [`Aurelien_SSM`](https://github.com/ZGMine/Enhancing-Hybrid-CNN-Architectures-with-a-State-Space-Model-for-Phonocardiogram-Classification/tree/Aurelien_SSM) |

Le rapport commun (format IEEE, en anglais) est sur la branche `Aurelien_SSM`, dans `docs/`. Le texte de ma partie est dans [`docs/rapport_track1_cnn2d.tex`](docs/rapport_track1_cnn2d.tex).

## Données et protocole

- **Données :** PhysioNet/CinC Challenge 2016. Ce sont 3 240 enregistrements (2 575 normaux, 665 anormaux) à 2 000 Hz, répartis en 6 sous-bases (`training-a` à `training-f`) qui viennent d'hôpitaux différents.
- **Découpage :** 70 / 15 / 15, stratifié (`random_state=0`). Cela donne 2 267 enregistrements pour l'entraînement, 487 pour la validation et 486 pour le test, dont 100 anormaux. C'est le même découpage pour la V1 et la V2.
- **Métrique :** MAcc = (sensibilité + spécificité) / 2, la métrique du challenge. Elle compte autant les deux classes, ce qui compte quand 80 % des enregistrements sont normaux.
- **Règles :** l'époque est choisie sur la validation et le seuil de décision reste fixé à 0,5.

## Résultats

| Modèle | Paramètres | MACs par fenêtre de 5 s | Sensibilité | Spécificité | MAcc test | Accuracy test |
|---|---|---|---|---|---|---|
| V1 : CNN 2D léger | 1 282 | 1,8 M | 0,880 | 0,865 | 0,873 | 86,8 % |
| V2 : ResCNN2D, un modèle (moyenne des 5 plis) | 319 365 | 78,4 M | 0,860 | 0,916 | 0,888 ± 0,014 | 90,4 % |
| V2 : ensemble des 5 modèles | 1 596 825 | 392 M | 0,870 | 0,915 | **0,892** | **90,5 %** |

L'ensemble fait la moyenne des réponses des 5 modèles de la validation croisée. Il obtient une AUC de 0,974 sur le test. En validation croisée, sur les 2 754 enregistrements hors test, sa MAcc est de 0,904. Le test ne contient que 100 enregistrements anormaux, donc la MAcc test a une marge d'environ ± 3,6 points (intervalle de confiance à 95 %).

<table>
  <tr>
    <td align="center"><img src="outputs/cnn2d_v2/roc_curve.png" alt="Courbe ROC sur le test" width="380"/><br/><sub>Courbe ROC sur le test</sub></td>
    <td align="center"><img src="outputs/cnn2d_v2/confusion_matrix.png" alt="Matrice de confusion sur le test" width="380"/><br/><sub>Matrice de confusion sur le test (seuil 0,5)</sub></td>
  </tr>
</table>

## Ce qui change entre la V1 et la V2

1. **Une entrée plus riche.** J'ai ajouté au Log-Mel ses variations dans le temps (Δ et ΔΔ). J'ai aussi retiré la moyenne de chaque bande de fréquence, ce qui enlève une partie de la « couleur » propre à chaque stéthoscope.
2. **Un réseau plus profond.** La V2 a 4 blocs résiduels avec Squeeze-and-Excitation, puis un pooling par attention qui donne plus de poids aux moments les plus utiles de l'enregistrement.
3. **Un entraînement plus stable.** J'utilise AdamW, un learning rate OneCycle, un SpecAugment léger, du label smoothing, et une moyenne glissante des poids (EMA).
4. **Une évaluation plus fiable.** Je fais une validation croisée en 5 plis sur les 2 754 enregistrements hors test, puis la moyenne des 5 modèles obtenus.

```
.wav (2 000 Hz)
  → Log-Mel 32 bandes (25-400 Hz) + Δ + ΔΔ        [3 × 32 × 156 pour 5 s]
  → ResCNN2D : entrée 3×3, 4 blocs résiduels + SE, pooling par attention
  → fenêtres de 5 s tous les 2,5 s, moyenne des probabilités
  → normal / anormal
```

## Ce que j'en retiens

**1. La taille n'est pas le verrou.** Avec 249 fois plus de paramètres et 44 fois plus de calculs, le modèle seul gagne +1,5 point de MAcc, et l'ensemble +1,9 point. L'accuracy passe bien au-dessus de 90 %, mais le gain reste faible pour un réseau aussi gros.

**2. Le vrai problème, ce sont les hôpitaux.**

<p align="center">
  <img src="outputs/cnn2d_v2/per_subset.png" alt="Accuracy sur le test pour chaque sous-base" width="620"/>
</p>

Sur le test, le modèle reconnaît 99,1 % des enregistrements de `training-e` (338 enregistrements), mais seulement 54,5 à 76,5 % de ceux de `training-a`, `b` et `f`. La validation croisée, sur beaucoup plus d'enregistrements, dit la même chose : 99,4 % sur `training-e`, et 63 à 75 % sur `training-a`, `b`, `d` et `f`. Les Transformers de Julien butent eux aussi sur `training-a`. Ça rejoint le choix du groupe de miser sur des modèles minuscules : grossir le réseau ne règle pas ce problème.

**3. L'EMA des poids aide nettement.** C'est le seul composant que j'ai testé séparément. Avec la même seed, elle fait passer la MAcc test de 0,882 à 0,905, et la moyenne sur 4 seeds est de 0,896.

## Limites

- Il n'y a qu'un seul jeu de test, de 486 enregistrements dont 100 anormaux, d'où la marge de ± 3,6 points sur la MAcc.
- Les membres du groupe n'utilisent pas tous le même découpage : il faut comparer les chiffres du groupe avec prudence.
- L'ensemble coûte 5 fois plus cher qu'un seul modèle : environ 117 ms par enregistrement sur un seul cœur de CPU, contre environ 23 ms pour un modèle.
- Je n'ai pas testé le cas le plus difficile : entraîner sur certains hôpitaux, puis tester sur un hôpital jamais vu.

## Pistes pour la suite

- Pondérer l'entraînement par sous-base, pour que les petits hôpitaux comptent davantage.
- Apprendre des représentations qui ne dépendent pas de l'hôpital, par exemple avec un entraînement adversarial de domaine.
- Tester chaque hôpital à part, en le gardant entièrement hors de l'entraînement.

## Lancer le code

Les données PhysioNet sont déjà dans le dossier `classification-of-heart-sound-recordings-...`, à la racine du dépôt. La V2 utilise automatiquement le GPU s'il est disponible.

```bash
pip install -r requirements.txt
python train_cnn2d.py             # V1
python train_cnn2d_v2.py --cv 5   # V2 : validation croisée en 5 plis et ensemble
python report_cnn2d_v2.py         # figures, latence et MACs à partir des modèles sauvegardés
```

Les 5 modèles entraînés sont fournis dans `outputs/cnn2d_v2/checkpoints/` : `report_cnn2d_v2.py` refait toutes les figures sans réentraîner.

## Organisation de la branche

| Fichier | Rôle |
|---|---|
| `train_cnn2d.py` | entraînement de la V1 |
| `train_cnn2d_v2.py` | entraînement de la V2 (plusieurs seeds ou validation croisée) |
| `report_cnn2d_v2.py` | figures, latence et MACs |
| `src/preprocess/features.py` | calcul des spectrogrammes Log-Mel, mis en cache |
| `src/models/cnn2d.py`, `src/models/cnn2d_v2.py` | les réseaux de la V1 et de la V2 |
| `outputs/cnn2d_v2/` | résultats, figures, modèles entraînés et variantes testées (`ablations/`) |
| [`CNN2D_PROGRESS.md`](CNN2D_PROGRESS.md) | carnet de bord détaillé : choix, résultats, analyse |
| [`docs/rapport_track1_cnn2d.tex`](docs/rapport_track1_cnn2d.tex) | ma partie du rapport du groupe, en LaTeX |
| `projet.ipynb` | notebook commun du début du projet (chargement des données, représentations) |

## Sources et références

- Données : [PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/) ([fichiers](https://physionet.org/content/challenge-2016/1.0.0/#files))
- K. He, X. Zhang, S. Ren et J. Sun, « Deep residual learning for image recognition », CVPR 2016.
- J. Hu, L. Shen et G. Sun, « Squeeze-and-excitation networks », CVPR 2018.
- D. S. Park *et al.*, « SpecAugment: A simple data augmentation method for automatic speech recognition », Interspeech 2019.

Bibliothèques et ressources communes du groupe :

```bibtex
@misc{hwang2023torchaudio,
   title={TorchAudio 2.1: Advancing speech recognition, self-supervised learning, and audio processing components for PyTorch},
   author={Jeff Hwang and Moto Hira and Caroline Chen and Xiaohui Zhang and Zhaoheng Ni and Guangzhi Sun and Pingchuan Ma and Ruizhe Huang and Vineel Pratap and Yuekai Zhang and Anurag Kumar and Chin-Yun Yu and Chuang Zhu and Chunxi Liu and Jacob Kahn and Mirco Ravanelli and Peng Sun and Shinji Watanabe and Yangyang Shi and Yumeng Tao and Robin Scheibler and Samuele Cornell and Sean Kim and Stavros Petridis},
   year={2023},
   eprint={2310.17864},
   archivePrefix={arXiv},
   primaryClass={eess.AS}
}

@article{yang2021torchaudio,
  title={TorchAudio: Building Blocks for Audio and Speech Processing},
  author={Yao-Yuan Yang and Moto Hira and Zhaoheng Ni and
          Anjali Chourdia and Artyom Astafurov and Caroline Chen and
          Ching-Feng Yeh and Christian Puhrsch and David Pollack and
          Dmitriy Genzel and Donny Greenberg and Edward Z. Yang and
          Jason Lian and Jay Mahadeokar and Jeff Hwang and Ji Chen and
          Peter Goldsborough and Prabhat Roy and Sean Narenthiran and
          Shinji Watanabe and Soumith Chintala and
          Vincent Quenneville-Bélair and Yangyang Shi},
  journal={arXiv preprint arXiv:2110.15018},
  year={2021}
}

@article{article,
  author = {Zaman, Khalid and Sah, Melike and Direkoglu, Cem and Unoki, Masashi},
  year = {2023},
  month = {01},
  pages = {106620-106649},
  title = {A Survey of Audio Classification Using Deep Learning},
  volume = {11},
  journal = {IEEE Access},
  doi = {10.1109/ACCESS.2023.3318015}
}

```

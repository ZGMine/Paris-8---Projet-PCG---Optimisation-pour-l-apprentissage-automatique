# Paris-8---Projet-PCG---Optimisation-pour-l-apprentissage-automatique
Réalisation du projet académique de Paris 8 pour le module Optimisation et techniques avancées pour l'apprentissage automatique.

# Sources
Projet source : https://physionet.org/content/challenge-2016/1.0.0/
Fichiers et data source : https://physionet.org/content/challenge-2016/1.0.0/#files

# Branche `oualid-cnn2d` : CNN 2D sur spectrogrammes Log-Mel

**Question étudiée :** jusqu'où peut aller un CNN 2D sur spectrogramme, de 1 282 à 1,6 million de paramètres, et qu'est-ce qui limite vraiment ses performances ?

| Version | Modèle | Paramètres | MACs par fenêtre de 5 s | MAcc test | Accuracy test |
|---|---|---|---|---|---|
| V1 | CNN 2D léger, 2 blocs convolutifs | 1 282 | 1,8 M | 0,873 | 86,8 % |
| V2 | ResCNN2D (blocs résiduels, SE, pooling par attention), ensemble de 5 plis | 5 × 319 365 | 5 × 78,4 M | **0,892** | **90,5 %** |

Les deux versions sont évaluées sur les mêmes 486 enregistrements de test (partition 70 / 15 / 15 stratifiée, `random_state=0`), avec un seuil fixe de 0,5. En validation croisée sur les 2 754 autres enregistrements, la V2 obtient une MAcc de 0,904.

**À retenir :** un modèle 250 fois plus gros ne gagne que 1,9 point de MAcc. Le verrou n'est pas la taille du réseau mais le décalage entre hôpitaux : la sous-base training-e est reconnue à 99,4 %, alors que training-a, b, d et f plafonnent entre 63 et 75 %.

**Lancer depuis la racine du dépôt :**

```bash
pip install -r requirements.txt
python train_cnn2d.py             # V1
python train_cnn2d_v2.py --cv 5   # V2 : ensemble de 5 plis
python report_cnn2d_v2.py         # figures, latence, MACs
```

- Documentation complète (pipeline, résultats, analyse) : [`CNN2D_PROGRESS.md`](CNN2D_PROGRESS.md)
- Figures et modèles entraînés : [`outputs/cnn2d_v2/`](outputs/cnn2d_v2/)
- Texte LaTeX de cette partie pour le rapport du groupe : [`docs/rapport_track1_cnn2d.tex`](docs/rapport_track1_cnn2d.tex)

Les autres pistes du groupe sont sur les branches `Aurelien_SSM` (SSM et modèles hybrides, rapport du groupe dans `docs/`) et `Julien_Transformers` (Transformer, Linformer et CNN 1D).

# References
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


# Paris-8---Projet-PCG---Optimisation-pour-l-apprentissage-automatique
Réalisation du projet académique de Paris 8 pour le module Optimisation et techniques avancées pour l'apprentissage automatique.

# Sources
Projet source : https://physionet.org/content/challenge-2016/1.0.0/
Fichiers et data source : https://physionet.org/content/challenge-2016/1.0.0/#files

# Objectif de cette branche (transformer)
Un CNN simple sert de baseline pour comparer les résultats du linformer. L'objectif principal est de comparer les performances d'une architecture transformer à d'autres architectures comme celles mises en place par les autres personnes du groupe ainsi qu'à des architectures répandues et utilisées dans les papiers comme MobileNet.
En plus du linformer, j'aimerais tester avec l'ablation de l'encodage positionnel (positional encoding ablation) et un petit conformer (Convolution-augmented Transformer).
 Différentes représentations (signal brute, MFCC, log-mel) pourraient aussi comparées avec le baseline CNN et les architectures transformers si le temps le permet. 

# Naviguer le dépôt

Chaque personne du groupe était chargée de mettre en place différents modèles afin de comparer la taille et les résultats en fonction des modèles utilisés.

Le travail est trouvable dans des branches du dépôt GitHub : 
- Aurélien Blanco (SSM) : https://github.com/ZGMine/Paris-8---Projet-PCG---Optimisation-pour-l-apprentissage-automatique/tree/Aurelien_SSM

- Oualid Ghalem (CNN 2D) : https://github.com/ZGMine/Paris-8---Projet-PCG---Optimisation-pour-l-apprentissage-automatique/tree/oualid-cnn2d

- Julien Angenard (Linformers) : https://github.com/ZGMine/Paris-8---Projet-PCG---Optimisation-pour-l-apprentissage-automatique/tree/Julien_Transformers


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

@article{ahmadi2025unsupervised,
  title={Unsupervised time-series signal analysis with autoencoders and vision transformers: A review of architectures and applications},
  author={Ahmadi, Hossein and Mahdimahalleh, Sajjad Emdadi and Farahat, Arman and Saffari, Banafsheh},
  journal={arXiv preprint arXiv:2504.16972},
  year={2025}
}

@article{ahmed2026cardio,
  title={Cardio-Dense: Diagnosis of Cardiac Abnormalities Based on Phonocardiogram Using Improved Swin Transformer Through Lightweight Dense Blocks},
  author={Ahmed, Alaa ES and Ibrahim, Mostafa EA and Daadaa, Yassine},
  journal={Diagnostics},
  volume={16},
  number={10},
  pages={1421},
  year={2026},
  publisher={MDPI}
}

@article{althaph2026convolutions,
  title={From convolutions to transformers: a comparative analysis of deep learning models for heart sound classification},
  author={Althaph, Bollapalli and Sah, Devyani and Reddy, Lasya and Sireesha, Venkatannagari and Samyuktha, Yeddula and Challa, Nagendra Panini},
  journal={Journal of Umm Al-Qura University for Medical Science},
  volume={12},
  number={2},
  pages={37},
  year={2026},
  publisher={Springer}
}


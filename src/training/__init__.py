"""
Fonctions utilisées pour l'entraînement des modèles
"""

from .train import audio_collate_fn, train_model

__all__ = [
    "audio_collate_fn",
    "train_model",
]

__version__ = '0.0.1'

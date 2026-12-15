"""
Modèles utilisés pour la classification PCG
"""

from .AudioSSMClassifier import (
    AudioSSMClassifier,
    BaggedAudioSSMClassifier,
    S4DRealLayer,
    SSMBlock,
    StackedAudioSSMClassifier,
)
from .HybridAudioModels import (
    BiS4DComplexLayer,
    HybridMetaEnsemble,
    LogMelBiComplexSSMClassifier,
    Spectrogram2DCNNClassifier,
)

__all__ = [
    "AudioSSMClassifier",
    "BaggedAudioSSMClassifier",
    "BiS4DComplexLayer",
    "HybridMetaEnsemble",
    "LogMelBiComplexSSMClassifier",
    "S4DRealLayer",
    "SSMBlock",
    "Spectrogram2DCNNClassifier",
    "StackedAudioSSMClassifier",
]

__version__ = '0.0.1'

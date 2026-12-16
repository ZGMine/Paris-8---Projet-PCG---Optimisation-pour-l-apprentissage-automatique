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
from .SimpleHybridClassifier import (
    MinimalRealSSM,
    Selectable2DTransform,
    Simple2DCNNClassifier,
    SimpleGatedHybridClassifier,
    SimpleSSMClassifier,
)
from .MultiBranchHybridClassifier import (
    COMBO_BRANCHES,
    MultiBranchGatedHybridClassifier,
)

__all__ = [
    "AudioSSMClassifier",
    "BaggedAudioSSMClassifier",
    "BiS4DComplexLayer",
    "COMBO_BRANCHES",
    "HybridMetaEnsemble",
    "LogMelBiComplexSSMClassifier",
    "MinimalRealSSM",
    "MultiBranchGatedHybridClassifier",
    "S4DRealLayer",
    "SSMBlock",
    "Selectable2DTransform",
    "Simple2DCNNClassifier",
    "SimpleGatedHybridClassifier",
    "SimpleSSMClassifier",
    "Spectrogram2DCNNClassifier",
    "StackedAudioSSMClassifier",
]

__version__ = '0.0.1'

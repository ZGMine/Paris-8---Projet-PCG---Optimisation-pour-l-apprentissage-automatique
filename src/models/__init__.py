"""
Modèles utilisés pour la classification PCG
"""

from .SimpleSSMClassifier import (
    BaggedSimpleSSMClassifier,
    MinimalRealSSM,
    SimpleSSMClassifier,
    StackedSimpleSSMClassifier,
)
from .Simple2DCNNClassifier import (
    Selectable2DTransform,
    Simple2DCNNClassifier,
)
from .SimpleHybridClassifier import (
    SimpleGatedHybridClassifier,
)
from .MultiBranchHybridClassifier import (
    COMBO_BRANCHES,
    MultiBranchGatedHybridClassifier,
)

__all__ = [
    "BaggedSimpleSSMClassifier",
    "COMBO_BRANCHES",
    "MinimalRealSSM",
    "MultiBranchGatedHybridClassifier",
    "Selectable2DTransform",
    "Simple2DCNNClassifier",
    "SimpleGatedHybridClassifier",
    "SimpleSSMClassifier",
    "StackedSimpleSSMClassifier",
]

__version__ = "0.0.2"

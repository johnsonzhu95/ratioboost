"""Scale-free detection of rare events in financial-statement panels."""

from .benchmark import Benchmark, Entry, Results
from .datasets import load_dataset
from .detectors import Detector, make_detector, register
from .explain import Explanation
from .model import RatioBoost
from .panel import Panel
from .representation import RatioRepresentation
from .schema import PanelSchema, PeerFeature, size_and_growth
from .splits import RollingOrigin, Split, TrainOnce

__version__ = "0.1.0"

__all__ = [
    "Benchmark",
    "Detector",
    "Entry",
    "Explanation",
    "Panel",
    "PanelSchema",
    "PeerFeature",
    "RatioBoost",
    "RatioRepresentation",
    "Results",
    "RollingOrigin",
    "Split",
    "TrainOnce",
    "load_dataset",
    "make_detector",
    "register",
    "size_and_growth",
]

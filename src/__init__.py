"""Multi-modal dialogue system package."""

__version__ = "1.0.0"
__author__ = "AI Projects"
__email__ = "projects@example.com"

from .utils.config import Config
from .utils.utils import set_seed, get_device, setup_logging
from .models.model import create_model, MultiModalDialogueModel
from .data.dataset import MultiModalDataset, DataProcessor, create_data_loaders
from .eval.metrics import DialogueEvaluator, evaluate_model

__all__ = [
    "Config",
    "set_seed", 
    "get_device", 
    "setup_logging",
    "create_model",
    "MultiModalDialogueModel",
    "MultiModalDataset",
    "DataProcessor", 
    "create_data_loaders",
    "DialogueEvaluator",
    "evaluate_model"
]

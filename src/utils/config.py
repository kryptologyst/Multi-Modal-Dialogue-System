"""Configuration management for the multi-modal dialogue system."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from omegaconf import OmegaConf
import torch


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    
    # Speech processing
    speech_model_name: str = "facebook/wav2vec2-base-960h"
    speech_sample_rate: int = 16000
    
    # Vision processing
    vision_model_name: str = "openai/clip-vit-base-patch32"
    image_size: int = 224
    
    # Text processing
    text_model_name: str = "facebook/blenderbot-400M-distill"
    max_length: int = 512
    
    # Fusion
    fusion_type: str = "late"  # early, late, cross_attention
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_layers: int = 6
    
    # Training
    learning_rate: float = 1e-4
    batch_size: int = 16
    num_epochs: int = 10
    warmup_steps: int = 1000
    
    # Device
    device: str = "auto"  # auto, cuda, mps, cpu
    
    def __post_init__(self) -> None:
        """Set device automatically if auto."""
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"


@dataclass
class DataConfig:
    """Configuration for data processing."""
    
    # Paths
    data_dir: str = "data"
    audio_dir: str = "data/audio"
    image_dir: str = "data/images"
    text_dir: str = "data/text"
    annotations_file: str = "data/annotations.json"
    
    # Processing
    audio_max_duration: float = 10.0  # seconds
    image_resize_size: int = 224
    text_max_tokens: int = 512
    
    # Augmentation
    audio_augment: bool = True
    image_augment: bool = True
    text_augment: bool = False
    
    # Splits
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1


@dataclass
class EvalConfig:
    """Configuration for evaluation."""
    
    # Metrics
    metrics: List[str] = field(default_factory=lambda: [
        "bleu", "rouge", "bert_score", "perplexity", "accuracy"
    ])
    
    # Generation
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    
    # Evaluation
    eval_batch_size: int = 8
    num_beams: int = 4


@dataclass
class DemoConfig:
    """Configuration for demo application."""
    
    # Interface
    interface_type: str = "streamlit"  # streamlit, gradio
    port: int = 8501
    host: str = "localhost"
    
    # Safety
    enable_safety_filters: bool = True
    max_input_length: int = 1000
    
    # Features
    enable_audio_upload: bool = True
    enable_image_upload: bool = True
    enable_text_input: bool = True
    show_attention_maps: bool = True


@dataclass
class Config:
    """Main configuration class."""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    demo: DemoConfig = field(default_factory=DemoConfig)
    
    # General
    seed: int = 42
    debug: bool = False
    log_level: str = "INFO"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        cfg_dict = OmegaConf.load(config_path)
        return OmegaConf.to_object(cfg_dict)
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        cfg_dict = OmegaConf.structured(self)
        OmegaConf.save(cfg_dict, config_path)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return OmegaConf.to_container(OmegaConf.structured(self), resolve=True)

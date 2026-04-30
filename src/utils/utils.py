"""Utility functions for the multi-modal dialogue system."""

import random
import numpy as np
import torch
import logging
from typing import Any, Dict, List, Optional, Union
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For MPS (Apple Silicon)
    if hasattr(torch.backends, "mps"):
        torch.mps.manual_seed(seed)


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification ("auto", "cuda", "mps", "cpu").
        
    Returns:
        PyTorch device object.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration.
    
    Args:
        level: Logging level.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def safe_load_audio(audio_path: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """Safely load audio file with error handling.
    
    Args:
        audio_path: Path to audio file.
        sample_rate: Target sample rate.
        
    Returns:
        Audio array or None if loading fails.
    """
    try:
        import librosa
        audio, _ = librosa.load(audio_path, sr=sample_rate)
        return audio
    except Exception as e:
        logging.warning(f"Failed to load audio {audio_path}: {e}")
        return None


def safe_load_image(image_path: str, size: int = 224) -> Optional[np.ndarray]:
    """Safely load image file with error handling.
    
    Args:
        image_path: Path to image file.
        size: Target image size.
        
    Returns:
        Image array or None if loading fails.
    """
    try:
        from PIL import Image
        import torchvision.transforms as transforms
        
        image = Image.open(image_path).convert("RGB")
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        return transform(image)
    except Exception as e:
        logging.warning(f"Failed to load image {image_path}: {e}")
        return None


def truncate_text(text: str, max_length: int = 512) -> str:
    """Truncate text to maximum length.
    
    Args:
        text: Input text.
        max_length: Maximum length.
        
    Returns:
        Truncated text.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."


def format_dialogue_history(history: List[Dict[str, str]], max_turns: int = 5) -> str:
    """Format dialogue history for model input.
    
    Args:
        history: List of dialogue turns.
        max_turns: Maximum number of turns to include.
        
    Returns:
        Formatted dialogue string.
    """
    if not history:
        return ""
    
    # Take only recent turns
    recent_history = history[-max_turns:]
    
    formatted = []
    for turn in recent_history:
        speaker = turn.get("speaker", "User")
        text = turn.get("text", "")
        formatted.append(f"{speaker}: {text}")
    
    return "\n".join(formatted)


def create_toy_dataset() -> Dict[str, List[Dict[str, Any]]]:
    """Create a toy dataset for testing purposes.
    
    Returns:
        Dictionary containing train/val/test splits.
    """
    # Sample dialogue data
    dialogues = [
        {
            "id": "dialogue_001",
            "audio_path": "data/audio/sample_001.wav",
            "image_path": "data/images/sample_001.jpg",
            "text": "Hello, how are you today?",
            "response": "I'm doing well, thank you for asking! How can I help you?",
            "context": "greeting"
        },
        {
            "id": "dialogue_002", 
            "audio_path": "data/audio/sample_002.wav",
            "image_path": "data/images/sample_002.jpg",
            "text": "What do you see in this image?",
            "response": "I can see a beautiful landscape with mountains and trees.",
            "context": "visual_question"
        },
        {
            "id": "dialogue_003",
            "audio_path": "data/audio/sample_003.wav", 
            "image_path": "data/images/sample_003.jpg",
            "text": "Can you describe the weather?",
            "response": "Based on the image, it looks like a sunny day with clear skies.",
            "context": "weather_inquiry"
        },
        {
            "id": "dialogue_004",
            "audio_path": "data/audio/sample_004.wav",
            "image_path": "data/images/sample_004.jpg", 
            "text": "Tell me about this object",
            "response": "I can see what appears to be a modern building with glass windows.",
            "context": "object_description"
        },
        {
            "id": "dialogue_005",
            "audio_path": "data/audio/sample_005.wav",
            "image_path": "data/images/sample_005.jpg",
            "text": "What's happening here?",
            "response": "It looks like people are having a conversation in a cafe setting.",
            "context": "scene_description"
        }
    ]
    
    # Split data
    train_size = int(0.8 * len(dialogues))
    val_size = int(0.1 * len(dialogues))
    
    return {
        "train": dialogues[:train_size],
        "val": dialogues[train_size:train_size + val_size],
        "test": dialogues[train_size + val_size:]
    }


def validate_inputs(audio_path: Optional[str] = None, 
                   image_path: Optional[str] = None,
                   text: Optional[str] = None) -> bool:
    """Validate input modalities.
    
    Args:
        audio_path: Path to audio file.
        image_path: Path to image file.
        text: Text input.
        
    Returns:
        True if at least one modality is provided.
    """
    inputs = [audio_path, image_path, text]
    return any(input_val is not None and input_val.strip() for input_val in inputs)


def clean_text(text: str) -> str:
    """Clean and normalize text input.
    
    Args:
        text: Raw text input.
        
    Returns:
        Cleaned text.
    """
    if not text:
        return ""
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Remove special characters that might cause issues
    import re
    text = re.sub(r'[^\w\s.,!?]', '', text)
    
    return text.strip()


def get_model_size(model: torch.nn.Module) -> Dict[str, int]:
    """Get model size information.
    
    Args:
        model: PyTorch model.
        
    Returns:
        Dictionary with parameter counts.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": total_params - trainable_params
    }

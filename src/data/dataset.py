"""Data processing utilities for multi-modal dialogue system."""

import json
import os
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import librosa
import soundfile as sf
from transformers import AutoTokenizer
import logging

from .utils import safe_load_audio, safe_load_image, clean_text


class MultiModalDataset(Dataset):
    """Dataset class for multi-modal dialogue data."""
    
    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer: AutoTokenizer,
        image_size: int = 224,
        audio_sample_rate: int = 16000,
        max_text_length: int = 512,
        audio_max_duration: float = 10.0,
        augment: bool = False
    ):
        """Initialize dataset.
        
        Args:
            data: List of dialogue samples.
            tokenizer: Text tokenizer.
            image_size: Target image size.
            audio_sample_rate: Target audio sample rate.
            max_text_length: Maximum text sequence length.
            audio_max_duration: Maximum audio duration in seconds.
            augment: Whether to apply data augmentation.
        """
        self.data = data
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.audio_sample_rate = audio_sample_rate
        self.max_text_length = max_text_length
        self.audio_max_duration = audio_max_duration
        self.augment = augment
        
        # Image transforms
        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        if augment:
            self.augment_transform = transforms.Compose([
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample."""
        sample = self.data[idx]
        
        # Process text
        text = clean_text(sample.get("text", ""))
        response = clean_text(sample.get("response", ""))
        
        # Tokenize text
        text_encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        response_encoding = self.tokenizer(
            response,
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Process image
        image_path = sample.get("image_path")
        image = None
        if image_path and os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert("RGB")
                if self.augment:
                    image = self.augment_transform(image)
                else:
                    image = self.image_transform(image)
            except Exception as e:
                logging.warning(f"Failed to load image {image_path}: {e}")
                # Create dummy image
                image = torch.zeros(3, self.image_size, self.image_size)
        else:
            # Create dummy image
            image = torch.zeros(3, self.image_size, self.image_size)
        
        # Process audio
        audio_path = sample.get("audio_path")
        audio = None
        if audio_path and os.path.exists(audio_path):
            audio = safe_load_audio(audio_path, self.audio_sample_rate)
            if audio is not None:
                # Truncate or pad audio
                max_samples = int(self.audio_max_duration * self.audio_sample_rate)
                if len(audio) > max_samples:
                    audio = audio[:max_samples]
                else:
                    audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
            else:
                audio = np.zeros(max_samples, dtype=np.float32)
        else:
            max_samples = int(self.audio_max_duration * self.audio_sample_rate)
            audio = np.zeros(max_samples, dtype=np.float32)
        
        return {
            "id": sample.get("id", f"sample_{idx}"),
            "text_input_ids": text_encoding["input_ids"].squeeze(0),
            "text_attention_mask": text_encoding["attention_mask"].squeeze(0),
            "response_input_ids": response_encoding["input_ids"].squeeze(0),
            "response_attention_mask": response_encoding["attention_mask"].squeeze(0),
            "image": image,
            "audio": torch.from_numpy(audio).float(),
            "context": sample.get("context", "general"),
            "text": text,
            "response": response
        }


class DataProcessor:
    """Data processor for multi-modal dialogue system."""
    
    def __init__(self, config):
        """Initialize data processor.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model.text_model_name)
        
        # Add special tokens if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_data(self, data_path: str) -> Dict[str, List[Dict[str, Any]]]:
        """Load data from file or create toy dataset.
        
        Args:
            data_path: Path to data file.
            
        Returns:
            Dictionary with train/val/test splits.
        """
        if os.path.exists(data_path):
            with open(data_path, 'r') as f:
                data = json.load(f)
        else:
            logging.warning(f"Data file {data_path} not found. Creating toy dataset.")
            from .utils import create_toy_dataset
            data = create_toy_dataset()
            
            # Save toy dataset
            os.makedirs(os.path.dirname(data_path), exist_ok=True)
            with open(data_path, 'w') as f:
                json.dump(data, f, indent=2)
        
        return data
    
    def create_datasets(self, data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, MultiModalDataset]:
        """Create dataset objects for each split.
        
        Args:
            data: Dictionary with train/val/test data.
            
        Returns:
            Dictionary with dataset objects.
        """
        datasets = {}
        
        for split in ["train", "val", "test"]:
            if split in data:
                augment = (split == "train" and self.config.data.text_augment)
                datasets[split] = MultiModalDataset(
                    data=data[split],
                    tokenizer=self.tokenizer,
                    image_size=self.config.model.image_size,
                    audio_sample_rate=self.config.model.speech_sample_rate,
                    max_text_length=self.config.model.max_length,
                    audio_max_duration=self.config.data.audio_max_duration,
                    augment=augment
                )
        
        return datasets
    
    def create_dataloaders(
        self, 
        datasets: Dict[str, MultiModalDataset],
        batch_size: Optional[int] = None
    ) -> Dict[str, DataLoader]:
        """Create data loaders for each split.
        
        Args:
            datasets: Dictionary with dataset objects.
            batch_size: Batch size (uses config if None).
            
        Returns:
            Dictionary with data loaders.
        """
        if batch_size is None:
            batch_size = self.config.model.batch_size
        
        dataloaders = {}
        
        for split, dataset in datasets.items():
            shuffle = (split == "train")
            dataloaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=2,
                pin_memory=True,
                drop_last=(split == "train")
            )
        
        return dataloaders
    
    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Custom collate function for batching.
        
        Args:
            batch: List of samples.
            
        Returns:
            Batched tensors.
        """
        # Stack tensors
        batched = {}
        
        for key in batch[0].keys():
            if isinstance(batch[0][key], torch.Tensor):
                batched[key] = torch.stack([sample[key] for sample in batch])
            elif isinstance(batch[0][key], str):
                batched[key] = [sample[key] for sample in batch]
            else:
                batched[key] = [sample[key] for sample in batch]
        
        return batched


def create_data_loaders(config) -> Tuple[Dict[str, DataLoader], DataProcessor]:
    """Create data loaders from configuration.
    
    Args:
        config: Configuration object.
        
    Returns:
        Tuple of (dataloaders, data_processor).
    """
    processor = DataProcessor(config)
    
    # Load data
    data = processor.load_data(config.data.annotations_file)
    
    # Create datasets
    datasets = processor.create_datasets(data)
    
    # Create dataloaders
    dataloaders = processor.create_dataloaders(datasets)
    
    return dataloaders, processor

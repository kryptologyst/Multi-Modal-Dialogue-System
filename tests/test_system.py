"""Unit tests for multi-modal dialogue system."""

import pytest
import torch
import numpy as np
import tempfile
import os
from PIL import Image
import json

from src.utils.config import Config, ModelConfig, DataConfig
from src.utils.utils import set_seed, get_device, create_toy_dataset, validate_inputs
from src.data.dataset import MultiModalDataset, DataProcessor
from src.models.model import MultiModalDialogueModel, SpeechEncoder, VisionEncoder, TextEncoder


class TestConfig:
    """Test configuration utilities."""
    
    def test_config_creation(self):
        """Test configuration creation."""
        config = Config()
        assert config.seed == 42
        assert config.model.device == "auto"
        assert config.data.train_split == 0.8
    
    def test_model_config_device_auto(self):
        """Test automatic device selection."""
        config = ModelConfig(device="auto")
        assert config.device in ["cuda", "mps", "cpu"]
    
    def test_config_to_dict(self):
        """Test configuration to dictionary conversion."""
        config = Config()
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        assert "model" in config_dict
        assert "data" in config_dict


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        # This is hard to test directly, but we can check it doesn't raise an error
        assert True
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("auto")
        assert device in [torch.device("cuda"), torch.device("mps"), torch.device("cpu")]
        
        device = get_device("cpu")
        assert device == torch.device("cpu")
    
    def test_create_toy_dataset(self):
        """Test toy dataset creation."""
        dataset = create_toy_dataset()
        assert "train" in dataset
        assert "val" in dataset
        assert "test" in dataset
        
        assert len(dataset["train"]) > 0
        assert len(dataset["val"]) > 0
        assert len(dataset["test"]) > 0
        
        # Check sample structure
        sample = dataset["train"][0]
        assert "id" in sample
        assert "text" in sample
        assert "response" in sample
        assert "context" in sample
    
    def test_validate_inputs(self):
        """Test input validation."""
        # Valid inputs
        assert validate_inputs(text="hello")
        assert validate_inputs(audio_path="test.wav")
        assert validate_inputs(image_path="test.jpg")
        
        # Invalid inputs
        assert not validate_inputs()
        assert not validate_inputs(text="")
        assert not validate_inputs(audio_path="")
        assert not validate_inputs(image_path="")


class TestDataProcessor:
    """Test data processing."""
    
    def test_data_processor_creation(self):
        """Test data processor creation."""
        config = Config()
        processor = DataProcessor(config)
        assert processor.config == config
        assert processor.tokenizer is not None
    
    def test_toy_dataset_loading(self):
        """Test loading toy dataset."""
        config = Config()
        processor = DataProcessor(config)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            toy_data = create_toy_dataset()
            json.dump(toy_data, f)
            temp_path = f.name
        
        try:
            data = processor.load_data(temp_path)
            assert "train" in data
            assert "val" in data
            assert "test" in data
        finally:
            os.unlink(temp_path)
    
    def test_dataset_creation(self):
        """Test dataset creation."""
        config = Config()
        processor = DataProcessor(config)
        
        # Create toy data
        toy_data = create_toy_dataset()
        
        # Create datasets
        datasets = processor.create_datasets(toy_data)
        
        assert "train" in datasets
        assert "val" in datasets
        assert "test" in datasets
        
        # Check dataset properties
        train_dataset = datasets["train"]
        assert len(train_dataset) > 0
        
        # Test getting a sample
        sample = train_dataset[0]
        assert "text_input_ids" in sample
        assert "image" in sample
        assert "audio" in sample


class TestModels:
    """Test model components."""
    
    def test_speech_encoder(self):
        """Test speech encoder."""
        encoder = SpeechEncoder()
        
        # Create dummy audio
        audio = torch.randn(1, 16000)  # 1 second of audio
        
        # Forward pass
        with torch.no_grad():
            output = encoder(audio)
        
        assert output.shape[0] == 1  # batch size
        assert output.shape[2] == encoder.hidden_size
    
    def test_vision_encoder(self):
        """Test vision encoder."""
        encoder = VisionEncoder()
        
        # Create dummy image
        image = torch.randn(1, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            output = encoder(image)
        
        assert output.shape[0] == 1  # batch size
        assert output.shape[1] == encoder.hidden_size
    
    def test_text_encoder(self):
        """Test text encoder."""
        encoder = TextEncoder()
        
        # Create dummy text
        input_ids = torch.randint(0, 1000, (1, 10))
        attention_mask = torch.ones(1, 10)
        
        # Forward pass
        with torch.no_grad():
            output = encoder(input_ids, attention_mask)
        
        assert output.shape[0] == 1  # batch size
        assert output.shape[1] == 10  # sequence length
        assert output.shape[2] == encoder.hidden_size
    
    def test_multimodal_model_creation(self):
        """Test multi-modal model creation."""
        config = Config()
        model = MultiModalDialogueModel(config)
        
        assert model.config == config
        assert model.device in [torch.device("cuda"), torch.device("mps"), torch.device("cpu")]
    
    def test_model_forward_pass(self):
        """Test model forward pass."""
        config = Config()
        model = MultiModalDialogueModel(config)
        
        # Create dummy inputs
        batch_size = 2
        text_input_ids = torch.randint(0, 1000, (batch_size, 10))
        text_attention_mask = torch.ones(batch_size, 10)
        audio = torch.randn(batch_size, 16000)
        images = torch.randn(batch_size, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            outputs = model(
                text_input_ids=text_input_ids,
                text_attention_mask=text_attention_mask,
                audio=audio,
                images=images
            )
        
        assert "generated_ids" in outputs
        assert "fused_features" in outputs


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_pipeline(self):
        """Test end-to-end pipeline."""
        config = Config()
        
        # Create toy dataset
        toy_data = create_toy_dataset()
        
        # Create data processor
        processor = DataProcessor(config)
        datasets = processor.create_datasets(toy_data)
        
        # Create model
        model = MultiModalDialogueModel(config)
        
        # Test with a single sample
        sample = datasets["train"][0]
        
        # Prepare inputs
        text_input_ids = sample["text_input_ids"].unsqueeze(0)
        text_attention_mask = sample["text_attention_mask"].unsqueeze(0)
        audio = sample["audio"].unsqueeze(0)
        images = sample["image"].unsqueeze(0)
        
        # Forward pass
        with torch.no_grad():
            outputs = model(
                text_input_ids=text_input_ids,
                text_attention_mask=text_attention_mask,
                audio=audio,
                images=images
            )
        
        assert "generated_ids" in outputs
        assert outputs["generated_ids"].shape[0] == 1


if __name__ == "__main__":
    pytest.main([__file__])

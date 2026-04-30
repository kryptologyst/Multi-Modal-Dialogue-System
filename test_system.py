"""Test script to verify the multi-modal dialogue system works correctly."""

import os
import sys
import tempfile
import json
from PIL import Image
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.config import Config
from src.utils.utils import set_seed, create_toy_dataset
from src.data.dataset import DataProcessor
from src.models.model import create_model


def test_configuration():
    """Test configuration system."""
    print("Testing configuration system...")
    
    config = Config()
    assert config.seed == 42
    assert config.model.device in ["cuda", "mps", "cpu"]
    assert config.data.train_split == 0.8
    
    print("✅ Configuration system working correctly")


def test_data_processing():
    """Test data processing pipeline."""
    print("Testing data processing pipeline...")
    
    config = Config()
    processor = DataProcessor(config)
    
    # Create toy dataset
    toy_data = create_toy_dataset()
    assert len(toy_data["train"]) > 0
    assert len(toy_data["val"]) > 0
    assert len(toy_data["test"]) > 0
    
    # Test dataset creation
    datasets = processor.create_datasets(toy_data)
    assert "train" in datasets
    assert "val" in datasets
    assert "test" in datasets
    
    # Test getting a sample
    train_dataset = datasets["train"]
    sample = train_dataset[0]
    
    assert "text_input_ids" in sample
    assert "image" in sample
    assert "audio" in sample
    assert "response" in sample
    
    print("✅ Data processing pipeline working correctly")


def test_model_creation():
    """Test model creation."""
    print("Testing model creation...")
    
    config = Config()
    model = create_model(config)
    
    assert model is not None
    assert hasattr(model, 'speech_encoder')
    assert hasattr(model, 'vision_encoder')
    assert hasattr(model, 'text_encoder')
    assert hasattr(model, 'fusion')
    
    print("✅ Model creation working correctly")


def test_model_forward_pass():
    """Test model forward pass."""
    print("Testing model forward pass...")
    
    config = Config()
    model = create_model(config)
    
    # Create dummy inputs
    batch_size = 1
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
    
    print("✅ Model forward pass working correctly")


def test_end_to_end():
    """Test end-to-end pipeline."""
    print("Testing end-to-end pipeline...")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Create configuration
    config = Config()
    
    # Create toy dataset
    toy_data = create_toy_dataset()
    
    # Create data processor
    processor = DataProcessor(config)
    datasets = processor.create_datasets(toy_data)
    
    # Create model
    model = create_model(config)
    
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
    
    print("✅ End-to-end pipeline working correctly")


def test_response_generation():
    """Test response generation."""
    print("Testing response generation...")
    
    config = Config()
    model = create_model(config)
    
    # Test text-only generation
    response = model.generate_response(
        text="Hello, how are you?",
        max_length=50
    )
    
    assert isinstance(response, str)
    assert len(response) > 0
    
    print("✅ Response generation working correctly")


def create_test_assets():
    """Create test assets for demonstration."""
    print("Creating test assets...")
    
    # Create data directory
    os.makedirs("data/images", exist_ok=True)
    os.makedirs("data/audio", exist_ok=True)
    
    # Create a simple test image
    test_image = Image.new('RGB', (224, 224), color='blue')
    test_image.save("data/images/test_image.jpg")
    
    # Create toy dataset
    toy_data = create_toy_dataset()
    
    # Save toy dataset
    with open("data/annotations.json", "w") as f:
        json.dump(toy_data, f, indent=2)
    
    print("✅ Test assets created")


def main():
    """Run all tests."""
    print("Multi-Modal Dialogue System - Test Suite")
    print("=" * 50)
    
    try:
        # Import torch here to catch import errors early
        import torch
        
        # Run tests
        test_configuration()
        test_data_processing()
        test_model_creation()
        test_model_forward_pass()
        test_end_to_end()
        test_response_generation()
        
        # Create test assets
        create_test_assets()
        
        print("\n" + "=" * 50)
        print("🎉 ALL TESTS PASSED!")
        print("The multi-modal dialogue system is working correctly.")
        print("\nNext steps:")
        print("1. Run training: python scripts/train.py")
        print("2. Run evaluation: python scripts/evaluate.py")
        print("3. Launch demo: streamlit run demo/streamlit_demo.py")
        print("4. Run main script: python main.py")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install required dependencies: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

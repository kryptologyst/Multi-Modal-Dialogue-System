"""Modernized main script for multi-modal dialogue system."""

import os
import sys
import logging
from typing import Optional, Dict, Any
import torch
import numpy as np
from PIL import Image
import librosa
import soundfile as sf
from transformers import AutoTokenizer, AutoProcessor
import cv2

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.config import Config
from src.utils.utils import set_seed, get_device, setup_logging, safe_load_audio, safe_load_image
from src.models.model import create_model


class MultiModalDialogueSystem:
    """Modern multi-modal dialogue system."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the dialogue system.
        
        Args:
            config_path: Path to configuration file.
        """
        # Load configuration
        if config_path and os.path.exists(config_path):
            self.config = Config.from_yaml(config_path)
        else:
            self.config = Config()
        
        # Setup
        set_seed(self.config.seed)
        setup_logging(self.config.log_level)
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.device = get_device(self.config.model.device)
        self.model = None
        self.tokenizer = None
        
        # Load model
        self.load_model()
    
    def load_model(self) -> None:
        """Load the trained model."""
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = create_model(self.config)
            
            # Try to load checkpoint
            checkpoint_path = "checkpoints/best_model.pt"
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.logger.info("Loaded trained model from checkpoint")
            else:
                self.logger.info("Using pre-trained model weights")
            
            self.model.to(self.device)
            self.model.eval()
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            self.model = None
    
    def process_speech(self, audio_path: str) -> Optional[torch.Tensor]:
        """Process speech input.
        
        Args:
            audio_path: Path to audio file.
            
        Returns:
            Processed audio tensor or None.
        """
        try:
            audio = safe_load_audio(audio_path, self.config.model.speech_sample_rate)
            if audio is not None:
                # Convert to tensor
                audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
                return audio_tensor
            return None
        except Exception as e:
            self.logger.warning(f"Failed to process speech: {e}")
            return None
    
    def process_vision(self, image_path: str) -> Optional[torch.Tensor]:
        """Process visual input.
        
        Args:
            image_path: Path to image file.
            
        Returns:
            Processed image tensor or None.
        """
        try:
            image = safe_load_image(image_path, self.config.model.image_size)
            if image is not None:
                return image.unsqueeze(0)  # Add batch dimension
            return None
        except Exception as e:
            self.logger.warning(f"Failed to process vision: {e}")
            return None
    
    def detect_objects(self, image_path: str) -> Dict[str, Any]:
        """Detect objects in image using OpenCV.
        
        Args:
            image_path: Path to image file.
            
        Returns:
            Dictionary with detection results.
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {"faces": 0, "objects": []}
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Face detection
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Object detection (simplified)
            # In a real implementation, you would use a more sophisticated object detector
            
            return {
                "faces": len(faces),
                "face_locations": faces.tolist() if len(faces) > 0 else [],
                "objects": []  # Placeholder for more sophisticated detection
            }
            
        except Exception as e:
            self.logger.warning(f"Failed to detect objects: {e}")
            return {"faces": 0, "objects": []}
    
    def generate_response(
        self, 
        text: str = "", 
        audio_path: Optional[str] = None,
        image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate response for multi-modal input.
        
        Args:
            text: Input text.
            audio_path: Path to audio file.
            image_path: Path to image file.
            
        Returns:
            Dictionary with response and metadata.
        """
        if self.model is None:
            return {
                "response": "Model not loaded. Please check the model files.",
                "error": "Model not available"
            }
        
        try:
            # Process inputs
            audio_tensor = None
            image_tensor = None
            vision_context = {}
            
            if audio_path:
                audio_tensor = self.process_speech(audio_path)
            
            if image_path:
                image_tensor = self.process_vision(image_path)
                vision_context = self.detect_objects(image_path)
            
            # Prepare text input
            if not text.strip():
                text = "Hello"
            
            # Add vision context to text if available
            if vision_context.get("faces", 0) > 0:
                text += f" I can see {vision_context['faces']} face(s) in the image."
            
            # Generate response
            with torch.no_grad():
                response = self.model.generate_response(
                    text=text,
                    audio=audio_tensor,
                    image=image_tensor,
                    max_length=self.config.eval.max_new_tokens
                )
            
            return {
                "response": response,
                "input_text": text,
                "vision_context": vision_context,
                "audio_processed": audio_tensor is not None,
                "image_processed": image_tensor is not None
            }
            
        except Exception as e:
            self.logger.error(f"Failed to generate response: {e}")
            return {
                "response": f"Error generating response: {e}",
                "error": str(e)
            }


def main():
    """Main function demonstrating the system."""
    print("Multi-Modal Dialogue System")
    print("=" * 40)
    
    # Initialize system
    system = MultiModalDialogueSystem()
    
    # Example usage
    print("\nExample 1: Text-only dialogue")
    result = system.generate_response(text="Hello! How are you today?")
    print(f"Input: Hello! How are you today?")
    print(f"Response: {result['response']}")
    
    print("\nExample 2: Text with image context")
    # Create a dummy image for demonstration
    dummy_image_path = "data/images/dummy.jpg"
    os.makedirs("data/images", exist_ok=True)
    
    # Create a simple test image
    test_image = Image.new('RGB', (224, 224), color='blue')
    test_image.save(dummy_image_path)
    
    result = system.generate_response(
        text="What do you see in this image?",
        image_path=dummy_image_path
    )
    print(f"Input: What do you see in this image?")
    print(f"Response: {result['response']}")
    print(f"Vision Context: {result['vision_context']}")
    
    print("\nExample 3: Multi-modal input")
    result = system.generate_response(
        text="Tell me about what you see and hear",
        image_path=dummy_image_path,
        audio_path=None  # Would need actual audio file
    )
    print(f"Input: Tell me about what you see and hear")
    print(f"Response: {result['response']}")
    
    print("\nSystem ready for interactive use!")
    print("Use the Streamlit demo for full functionality: streamlit run demo/streamlit_demo.py")


if __name__ == "__main__":
    main()

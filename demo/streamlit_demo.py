"""Interactive demo for multi-modal dialogue system."""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import io
import logging
from typing import Optional, Dict, Any
import json
import os

from src.utils.config import Config
from src.utils.utils import set_seed, get_device, safe_load_audio, safe_load_image
from src.models.model import create_model
from transformers import AutoTokenizer


class MultiModalDemo:
    """Interactive demo for multi-modal dialogue system."""
    
    def __init__(self, config: Config):
        """Initialize demo.
        
        Args:
            config: Demo configuration.
        """
        self.config = config
        self.device = get_device(config.model.device)
        
        # Initialize components
        self.model = None
        self.tokenizer = None
        
        # Load model
        self.load_model()
    
    def load_model(self) -> None:
        """Load the trained model."""
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            
            # Load model
            self.model = create_model(self.config)
            
            # Try to load checkpoint
            checkpoint_path = "checkpoints/best_model.pt"
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                st.success("✅ Model loaded successfully!")
            else:
                st.warning("⚠️ No trained model found. Using pre-trained weights.")
            
            self.model.to(self.device)
            self.model.eval()
            
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            self.model = None
    
    def process_audio(self, audio_file) -> Optional[torch.Tensor]:
        """Process uploaded audio file.
        
        Args:
            audio_file: Uploaded audio file.
            
        Returns:
            Processed audio tensor or None.
        """
        if audio_file is None:
            return None
        
        try:
            # Read audio file
            audio_bytes = audio_file.read()
            
            # Convert to numpy array
            import librosa
            audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=self.config.model.speech_sample_rate)
            
            # Convert to tensor
            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
            
            return audio_tensor
            
        except Exception as e:
            st.error(f"Failed to process audio: {e}")
            return None
    
    def process_image(self, image_file) -> Optional[torch.Tensor]:
        """Process uploaded image file.
        
        Args:
            image_file: Uploaded image file.
            
        Returns:
            Processed image tensor or None.
        """
        if image_file is None:
            return None
        
        try:
            # Load image
            image = Image.open(image_file).convert("RGB")
            
            # Resize and normalize
            import torchvision.transforms as transforms
            transform = transforms.Compose([
                transforms.Resize((self.config.model.image_size, self.config.model.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            image_tensor = transform(image).unsqueeze(0)
            
            return image_tensor
            
        except Exception as e:
            st.error(f"Failed to process image: {e}")
            return None
    
    def generate_response(
        self, 
        text: str, 
        audio: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None
    ) -> str:
        """Generate response for given inputs.
        
        Args:
            text: Input text.
            audio: Audio tensor.
            image: Image tensor.
            
        Returns:
            Generated response.
        """
        if self.model is None:
            return "Model not loaded. Please check the model files."
        
        try:
            with torch.no_grad():
                # Tokenize text
                inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Prepare audio and image
                if audio is not None:
                    audio = audio.to(self.device)
                else:
                    audio = torch.zeros(1, 16000).to(self.device)
                
                if image is not None:
                    image = image.to(self.device)
                else:
                    image = torch.zeros(1, 3, self.config.model.image_size, self.config.model.image_size).to(self.device)
                
                # Generate response
                response = self.model.generate_response(
                    text=text,
                    audio=audio,
                    image=image,
                    max_length=self.config.eval.max_new_tokens
                )
                
                return response
                
        except Exception as e:
            return f"Error generating response: {e}"
    
    def run_demo(self) -> None:
        """Run the interactive demo."""
        st.set_page_config(
            page_title="Multi-Modal Dialogue System",
            page_icon="🤖",
            layout="wide"
        )
        
        st.title("🤖 Multi-Modal Dialogue System")
        st.markdown("Interact with an AI that can understand text, speech, and images!")
        
        # Sidebar
        st.sidebar.header("Configuration")
        
        # Safety settings
        if st.sidebar.checkbox("Enable Safety Filters", value=self.config.demo.enable_safety_filters):
            st.sidebar.info("Safety filters are enabled to prevent inappropriate content.")
        
        # Main interface
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.header("Input")
            
            # Text input
            if self.config.demo.enable_text_input:
                text_input = st.text_area(
                    "Enter your message:",
                    placeholder="Type your message here...",
                    height=100
                )
            else:
                text_input = ""
            
            # Audio upload
            if self.config.demo.enable_audio_upload:
                audio_file = st.file_uploader(
                    "Upload Audio File:",
                    type=['wav', 'mp3', 'm4a'],
                    help="Upload an audio file to include speech input"
                )
            else:
                audio_file = None
            
            # Image upload
            if self.config.demo.enable_image_upload:
                image_file = st.file_uploader(
                    "Upload Image:",
                    type=['jpg', 'jpeg', 'png', 'gif'],
                    help="Upload an image to include visual context"
                )
            else:
                image_file = None
            
            # Generate button
            if st.button("Generate Response", type="primary"):
                if not text_input.strip() and audio_file is None and image_file is None:
                    st.warning("Please provide at least one input modality.")
                else:
                    # Process inputs
                    audio_tensor = self.process_audio(audio_file)
                    image_tensor = self.process_image(image_file)
                    
                    # Generate response
                    with st.spinner("Generating response..."):
                        response = self.generate_response(text_input, audio_tensor, image_tensor)
                    
                    # Display response
                    st.session_state['response'] = response
        
        with col2:
            st.header("Response")
            
            if 'response' in st.session_state:
                st.write(st.session_state['response'])
                
                # Show input summary
                st.subheader("Input Summary")
                if text_input.strip():
                    st.write(f"**Text:** {text_input}")
                if audio_file is not None:
                    st.write(f"**Audio:** {audio_file.name}")
                if image_file is not None:
                    st.write(f"**Image:** {image_file.name}")
            else:
                st.info("Enter your input and click 'Generate Response' to see the AI's reply.")
        
        # Examples section
        st.header("Examples")
        
        example_col1, example_col2, example_col3 = st.columns(3)
        
        with example_col1:
            st.subheader("Text Only")
            st.code("Hello! How are you today?")
        
        with example_col2:
            st.subheader("Text + Image")
            st.code("What do you see in this image?")
        
        with example_col3:
            st.subheader("Text + Audio")
            st.code("Can you transcribe what I just said?")
        
        # Model info
        st.sidebar.header("Model Information")
        st.sidebar.write(f"**Text Model:** {self.config.model.text_model_name}")
        st.sidebar.write(f"**Speech Model:** {self.config.model.speech_model_name}")
        st.sidebar.write(f"**Vision Model:** {self.config.model.vision_model_name}")
        st.sidebar.write(f"**Fusion Type:** {self.config.model.fusion_type}")
        st.sidebar.write(f"**Device:** {self.device}")
        
        # Safety disclaimer
        st.sidebar.header("Safety Notice")
        st.sidebar.warning(
            "This is a research/educational demo. "
            "The model may generate inappropriate or incorrect responses. "
            "Please use responsibly."
        )


def main():
    """Main demo function."""
    # Load configuration
    config = Config()
    
    # Set seed
    set_seed(config.seed)
    
    # Create and run demo
    demo = MultiModalDemo(config)
    demo.run_demo()


if __name__ == "__main__":
    main()

"""Multi-modal dialogue model architecture."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from transformers import (
    AutoModel, 
    AutoTokenizer, 
    AutoProcessor,
    Wav2Vec2Model,
    CLIPModel,
    BlenderbotForConditionalGeneration
)
import logging

from ..utils.utils import get_device


class SpeechEncoder(nn.Module):
    """Speech encoder using Wav2Vec2."""
    
    def __init__(self, model_name: str = "facebook/wav2vec2-base-960h"):
        """Initialize speech encoder.
        
        Args:
            model_name: Name of the Wav2Vec2 model.
        """
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size
        
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            audio: Audio tensor of shape (batch_size, sequence_length).
            
        Returns:
            Audio embeddings of shape (batch_size, sequence_length, hidden_size).
        """
        outputs = self.model(audio)
        return outputs.last_hidden_state


class VisionEncoder(nn.Module):
    """Vision encoder using CLIP."""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        """Initialize vision encoder.
        
        Args:
            model_name: Name of the CLIP model.
        """
        super().__init__()
        self.model = CLIPModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.vision_config.hidden_size
        
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            images: Image tensor of shape (batch_size, channels, height, width).
            
        Returns:
            Image embeddings of shape (batch_size, hidden_size).
        """
        outputs = self.model.vision_model(images)
        return outputs.pooler_output


class TextEncoder(nn.Module):
    """Text encoder using transformer model."""
    
    def __init__(self, model_name: str = "facebook/blenderbot-400M-distill"):
        """Initialize text encoder.
        
        Args:
            model_name: Name of the text model.
        """
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size
        
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            input_ids: Input token IDs.
            attention_mask: Attention mask.
            
        Returns:
            Text embeddings.
        """
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state


class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism."""
    
    def __init__(self, hidden_size: int, num_heads: int = 8):
        """Initialize cross-modal attention.
        
        Args:
            hidden_size: Hidden dimension size.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            mask: Attention mask.
            
        Returns:
            Attended features.
        """
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.query(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.hidden_size
        )
        
        return self.out(attn_output)


class MultiModalFusion(nn.Module):
    """Multi-modal fusion module."""
    
    def __init__(
        self, 
        fusion_type: str = "late",
        hidden_size: int = 768,
        num_heads: int = 8
    ):
        """Initialize fusion module.
        
        Args:
            fusion_type: Type of fusion ("early", "late", "cross_attention").
            hidden_size: Hidden dimension size.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.fusion_type = fusion_type
        self.hidden_size = hidden_size
        
        if fusion_type == "early":
            # Concatenate features and project
            self.projection = nn.Linear(hidden_size * 3, hidden_size)
        elif fusion_type == "late":
            # Weighted combination
            self.weights = nn.Parameter(torch.ones(3))
            self.normalize = nn.LayerNorm(hidden_size)
        elif fusion_type == "cross_attention":
            # Cross-modal attention
            self.cross_attn = CrossModalAttention(hidden_size, num_heads)
            self.normalize = nn.LayerNorm(hidden_size)
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    
    def forward(
        self, 
        text_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_features: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            text_features: Text features.
            audio_features: Audio features.
            vision_features: Vision features.
            
        Returns:
            Fused features.
        """
        if self.fusion_type == "early":
            # Concatenate and project
            combined = torch.cat([text_features, audio_features, vision_features], dim=-1)
            return self.projection(combined)
        
        elif self.fusion_type == "late":
            # Weighted combination
            weights = F.softmax(self.weights, dim=0)
            fused = (weights[0] * text_features + 
                    weights[1] * audio_features + 
                    weights[2] * vision_features)
            return self.normalize(fused)
        
        elif self.fusion_type == "cross_attention":
            # Cross-modal attention
            # Use text as query, audio and vision as key/value
            audio_attended = self.cross_attn(text_features, audio_features, audio_features)
            vision_attended = self.cross_attn(text_features, vision_features, vision_features)
            
            # Combine attended features
            fused = text_features + audio_attended + vision_attended
            return self.normalize(fused)
        
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")


class MultiModalDialogueModel(nn.Module):
    """Main multi-modal dialogue model."""
    
    def __init__(self, config):
        """Initialize the model.
        
        Args:
            config: Model configuration.
        """
        super().__init__()
        self.config = config
        self.device = get_device(config.device)
        
        # Encoders
        self.speech_encoder = SpeechEncoder(config.speech_model_name)
        self.vision_encoder = VisionEncoder(config.vision_model_name)
        self.text_encoder = TextEncoder(config.text_model_name)
        
        # Fusion
        self.fusion = MultiModalFusion(
            fusion_type=config.fusion_type,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads
        )
        
        # Response generation
        self.response_generator = BlenderbotForConditionalGeneration.from_pretrained(
            config.text_model_name
        )
        
        # Projection layers to align dimensions
        self.speech_projection = nn.Linear(
            self.speech_encoder.hidden_size, config.hidden_size
        )
        self.vision_projection = nn.Linear(
            self.vision_encoder.hidden_size, config.hidden_size
        )
        self.text_projection = nn.Linear(
            self.text_encoder.hidden_size, config.hidden_size
        )
        
        # Move to device
        self.to(self.device)
    
    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        audio: torch.Tensor,
        images: torch.Tensor,
        response_input_ids: Optional[torch.Tensor] = None,
        response_attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            text_input_ids: Input text token IDs.
            text_attention_mask: Text attention mask.
            audio: Audio tensor.
            images: Image tensor.
            response_input_ids: Response token IDs (for training).
            response_attention_mask: Response attention mask (for training).
            
        Returns:
            Dictionary with model outputs.
        """
        # Encode modalities
        text_features = self.text_encoder(text_input_ids, text_attention_mask)
        audio_features = self.speech_encoder(audio)
        vision_features = self.vision_encoder(images)
        
        # Project to common dimension
        text_features = self.text_projection(text_features)
        audio_features = self.speech_projection(audio_features)
        vision_features = self.vision_projection(vision_features)
        
        # Pool features if needed
        if len(audio_features.shape) > 2:
            audio_features = audio_features.mean(dim=1)  # Pool over time
        if len(vision_features.shape) > 2:
            vision_features = vision_features.mean(dim=1)  # Pool over spatial
        
        # Fuse modalities
        fused_features = self.fusion(text_features, audio_features, vision_features)
        
        # Generate response
        if response_input_ids is not None:
            # Training mode
            outputs = self.response_generator(
                input_ids=response_input_ids,
                attention_mask=response_attention_mask,
                labels=response_input_ids,
                encoder_hidden_states=fused_features
            )
            return {
                "loss": outputs.loss,
                "logits": outputs.logits,
                "fused_features": fused_features
            }
        else:
            # Inference mode
            generated = self.response_generator.generate(
                encoder_hidden_states=fused_features,
                max_length=self.config.max_length,
                num_beams=4,
                early_stopping=True
            )
            return {
                "generated_ids": generated,
                "fused_features": fused_features
            }
    
    def generate_response(
        self,
        text: str,
        audio: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
        max_length: int = 100
    ) -> str:
        """Generate response for given inputs.
        
        Args:
            text: Input text.
            audio: Audio tensor.
            image: Image tensor.
            max_length: Maximum response length.
            
        Returns:
            Generated response text.
        """
        self.eval()
        
        with torch.no_grad():
            # Tokenize text
            tokenizer = AutoTokenizer.from_pretrained(self.config.text_model_name)
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if audio is not None:
                audio = audio.to(self.device)
            if image is not None:
                image = image.to(self.device)
            
            # Generate
            outputs = self.forward(
                text_input_ids=inputs["input_ids"],
                text_attention_mask=inputs["attention_mask"],
                audio=audio if audio is not None else torch.zeros(1, 16000).to(self.device),
                images=image if image is not None else torch.zeros(1, 3, 224, 224).to(self.device)
            )
            
            # Decode response
            response_ids = outputs["generated_ids"]
            response_text = tokenizer.decode(response_ids[0], skip_special_tokens=True)
            
            return response_text


def create_model(config) -> MultiModalDialogueModel:
    """Create model from configuration.
    
    Args:
        config: Model configuration.
        
    Returns:
        Initialized model.
    """
    return MultiModalDialogueModel(config)

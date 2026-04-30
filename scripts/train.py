"""Training script for multi-modal dialogue system."""

import os
import json
import logging
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np

from src.utils.config import Config
from src.utils.utils import set_seed, get_device, setup_logging, get_model_size
from src.data.dataset import create_data_loaders
from src.models.model import create_model
from src.eval.metrics import evaluate_model


class Trainer:
    """Trainer for multi-modal dialogue model."""
    
    def __init__(self, config: Config):
        """Initialize trainer.
        
        Args:
            config: Training configuration.
        """
        self.config = config
        self.device = get_device(config.model.device)
        
        # Setup logging
        setup_logging(config.log_level)
        self.logger = logging.getLogger(__name__)
        
        # Set seed
        set_seed(config.seed)
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.tokenizer = None
        self.dataloaders = None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
    def setup(self) -> None:
        """Setup training components."""
        self.logger.info("Setting up training components...")
        
        # Create data loaders
        self.dataloaders, self.data_processor = create_data_loaders(self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
        
        # Create model
        self.model = create_model(self.config)
        self.model.to(self.device)
        
        # Print model info
        model_info = get_model_size(self.model)
        self.logger.info(f"Model parameters: {model_info}")
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.model.learning_rate,
            weight_decay=0.01
        )
        
        # Setup scheduler
        total_steps = len(self.dataloaders["train"]) * self.config.model.num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.model.warmup_steps,
            num_training_steps=total_steps
        )
        
        self.logger.info("Training setup complete!")
    
    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(
            self.dataloaders["train"], 
            desc=f"Epoch {self.current_epoch + 1}/{self.config.model.num_epochs}"
        )
        
        for batch in progress_bar:
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            outputs = self.model(
                text_input_ids=batch["text_input_ids"],
                text_attention_mask=batch["text_attention_mask"],
                audio=batch["audio"],
                images=batch["image"],
                response_input_ids=batch["response_input_ids"],
                response_attention_mask=batch["response_attention_mask"]
            )
            
            loss = outputs["loss"]
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Log every 100 steps
            if self.global_step % 100 == 0:
                self.logger.info(
                    f"Step {self.global_step}: Loss = {loss.item():.4f}, "
                    f"LR = {self.scheduler.get_last_lr()[0]:.2e}"
                )
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self) -> float:
        """Validate the model.
        
        Returns:
            Average validation loss.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.dataloaders["val"], desc="Validating"):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(
                    text_input_ids=batch["text_input_ids"],
                    text_attention_mask=batch["text_attention_mask"],
                    audio=batch["audio"],
                    images=batch["image"],
                    response_input_ids=batch["response_input_ids"],
                    response_attention_mask=batch["response_attention_mask"]
                )
                
                loss = outputs["loss"]
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint.
        
        Args:
            epoch: Current epoch.
            is_best: Whether this is the best model.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.to_dict()
        }
        
        # Save regular checkpoint
        checkpoint_path = f"checkpoints/checkpoint_epoch_{epoch}.pt"
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = "checkpoints/best_model.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_val_loss = checkpoint["best_val_loss"]
        self.current_epoch = checkpoint["epoch"]
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def train(self) -> None:
        """Main training loop."""
        self.logger.info("Starting training...")
        
        for epoch in range(self.current_epoch, self.config.model.num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            # Log epoch results
            self.logger.info(
                f"Epoch {epoch + 1}/{self.config.model.num_epochs}: "
                f"Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}"
            )
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping check
            if len(self.val_losses) > 3:
                recent_losses = self.val_losses[-3:]
                if all(recent_losses[i] >= recent_losses[i-1] for i in range(1, len(recent_losses))):
                    self.logger.info("Early stopping triggered!")
                    break
        
        self.logger.info("Training completed!")
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate the trained model.
        
        Returns:
            Evaluation metrics.
        """
        self.logger.info("Evaluating model...")
        
        # Load best model
        best_checkpoint_path = "checkpoints/best_model.pt"
        if os.path.exists(best_checkpoint_path):
            self.load_checkpoint(best_checkpoint_path)
        
        # Evaluate
        metrics = evaluate_model(
            self.model, 
            self.dataloaders["test"], 
            self.tokenizer,
            self.config
        )
        
        # Log results
        self.logger.info("Evaluation Results:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        # Save results
        results_path = "assets/evaluation_results.json"
        os.makedirs("assets", exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        return metrics


def main():
    """Main training function."""
    # Load configuration
    config = Config()
    
    # Create trainer
    trainer = Trainer(config)
    
    # Setup and train
    trainer.setup()
    trainer.train()
    
    # Evaluate
    trainer.evaluate()


if __name__ == "__main__":
    main()

"""
Training module for Arabic ASR model with CTC loss.
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, Optional, Tuple
from pathlib import Path
from src.utils import save_checkpoint, load_checkpoint, count_parameters
from src.model import ArabicASR

logger = logging.getLogger(__name__)


class Trainer:
    """Train Arabic ASR model with CTC loss."""
    
    def __init__(
        self,
        model: ArabicASR,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        config: Dict,
        checkpoint_dir: str = "./models/checkpoints"
    ):
        """
        Initialize trainer.
        
        Args:
            model: ArabicASR model
            optimizer: Optimizer (AdamW recommended)
            scheduler: Learning rate scheduler
            device: Device (cuda or cpu)
            config: Configuration dictionary
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training config
        self.max_epochs = config.get('training', {}).get('epochs', 30)
        self.gradient_clip_norm = config.get('training', {}).get('gradient_clip_norm', 5.0)
        self.log_frequency = config.get('logging', {}).get('log_frequency', 10)
        
        # Early stopping
        self.early_stopping_patience = config.get('early_stopping', {}).get('patience', 5)
        self.early_stopping_min_delta = config.get('early_stopping', {}).get('min_delta', 0.0001)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Metrics
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
    
    def train_epoch(self, train_loader, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training dataloader
            epoch: Epoch number
        
        Returns:
            Average epoch loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            mel_spectrograms = batch.mel_spectrograms.to(self.device)
            input_lengths = batch.input_lengths.to(self.device)
            target_indices = batch.target_indices.to(self.device)
            target_lengths = batch.target_lengths.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            logits = self.model(mel_spectrograms, input_lengths)
            
            # Compute loss
            logits_permuted = logits.permute(1, 0, 2)  # (time, batch, vocab)
            loss = self.model.ctc_loss(
                logits_permuted,
                target_indices.long(),
                input_lengths,
                target_lengths
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            
            # Optimizer step
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % self.log_frequency == 0:
                avg_loss = total_loss / num_batches
                logger.info(
                    f"Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} | "
                    f"Loss: {avg_loss:.4f} | LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self, val_loader, epoch: int) -> float:
        """
        Validate model.
        
        Args:
            val_loader: Validation dataloader
            epoch: Epoch number
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                mel_spectrograms = batch.mel_spectrograms.to(self.device)
                input_lengths = batch.input_lengths.to(self.device)
                target_indices = batch.target_indices.to(self.device)
                target_lengths = batch.target_lengths.to(self.device)
                
                # Forward pass
                logits = self.model(mel_spectrograms, input_lengths)
                
                # Compute loss
                logits_permuted = logits.permute(1, 0, 2)  # (time, batch, vocab)
                loss = self.model.ctc_loss(
                    logits_permuted,
                    target_indices.long(),
                    input_lengths,
                    target_lengths
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        logger.info(f"Epoch {epoch} | Validation Loss: {avg_loss:.4f}")
        
        return avg_loss
    
    def check_early_stopping(self, val_loss: float) -> bool:
        """
        Check if early stopping condition is met.
        
        Args:
            val_loss: Validation loss
        
        Returns:
            True if training should stop
        """
        if val_loss < self.best_val_loss - self.early_stopping_min_delta:
            self.best_val_loss = val_loss
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping triggered after {self.patience_counter} epochs without improvement")
                return True
            return False
    
    def fit(
        self,
        train_loader,
        val_loader,
        start_epoch: int = 0
    ) -> Tuple[Dict, int]:
        """
        Train model for multiple epochs.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            start_epoch: Starting epoch for resume
        
        Returns:
            Tuple of (metrics_dict, final_epoch)
        """
        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info("=" * 60)
        
        total_params, trainable_params = count_parameters(self.model)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        
        for epoch in range(start_epoch, self.max_epochs):
            logger.info(f"\n--- Epoch {epoch + 1}/{self.max_epochs} ---")
            
            # Train
            train_loss = self.train_epoch(train_loader, epoch + 1)
            
            # Validate
            val_loss = self.validate(val_loader, epoch + 1)
            
            # Save checkpoint
            checkpoint_path = self.checkpoint_dir / f"epoch_{epoch + 1:03d}.pt"
            metrics = {
                'train_loss': train_loss,
                'val_loss': val_loss,
                'epoch': epoch + 1
            }
            save_checkpoint(self.model, self.optimizer, self.scheduler, epoch + 1, metrics, str(checkpoint_path))
            
            # Update learning rate
            if self.scheduler:
                if hasattr(self.scheduler, 'step'):
                    # ReduceLROnPlateau
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()
            
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
            
            # Early stopping
            if self.check_early_stopping(val_loss):
                break
        
        final_metrics = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch + 1
        }
        
        logger.info("\n" + "=" * 60)
        logger.info("Training completed")
        logger.info(f"Final train loss: {final_metrics['final_train_loss']:.4f}")
        logger.info(f"Final val loss: {final_metrics['final_val_loss']:.4f}")
        logger.info(f"Best val loss: {final_metrics['best_val_loss']:.4f}")
        logger.info("=" * 60)
        
        return final_metrics, epoch + 1
    
    def load_checkpoint(self, checkpoint_path: str) -> Tuple[int, Dict]:
        """
        Load checkpoint for resuming training.
        
        Args:
            checkpoint_path: Path to checkpoint
        
        Returns:
            Tuple of (epoch, metrics)
        """
        epoch, metrics = load_checkpoint(
            self.model,
            self.optimizer,
            self.scheduler,
            checkpoint_path,
            self.device
        )
        return epoch, metrics


def main():
    """Test trainer."""
    print("Trainer module loaded successfully")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()

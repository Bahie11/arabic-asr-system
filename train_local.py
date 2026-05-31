#!/usr/bin/env python
"""Train Arabic ASR model on local dataset with local audio files."""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.local_dataset_loader import LocalDatasetLoader
from src.preprocessor import AudioPreprocessor, CharacterVocabulary
from src.model import ArabicASR
from src.constants import SAMPLE_RATE


class AudioDataset(Dataset):
    """PyTorch Dataset wrapper for local audio data."""
    
    def __init__(self, loader, preprocessor, vocab, max_samples=None):
        self.loader = loader
        self.preprocessor = preprocessor
        self.vocab = vocab
        self.samples = []
        self.max_samples = max_samples
        self._load_samples()
    
    def _load_samples(self):
        """Load all samples into memory for training."""
        for i, sample in enumerate(self.loader):
            if self.max_samples and i >= self.max_samples:
                break
            self.samples.append(sample)
            if (i + 1) % 100 == 0:
                print(f"  Loaded {i + 1} samples...")
        
        print(f"✓ Total samples loaded: {len(self.samples)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Preprocess audio
        mel_spec = self.preprocessor.compute_mel_spectrogram(sample.audio_array)
        
        # Encode text
        encoded_text = self.vocab.encode(sample.text)
        
        # Return as dict
        return {
            'mel_spectrogram': mel_spec,
            'text': encoded_text,
            'text_length': len(encoded_text),
            'audio_length': mel_spec.shape[1]  # time dimension
        }


def collate_batch(batch):
    """Collate batch with variable-length sequences."""
    import torch
    
    # Pad mel-spectrograms
    max_audio_len = max(item['audio_length'] for item in batch)
    mel_specs = []
    
    for item in batch:
        mel_spec = item['mel_spectrogram']
        # Pad to max_audio_len
        pad_len = max_audio_len - mel_spec.shape[1]
        if pad_len > 0:
            mel_spec = torch.nn.functional.pad(mel_spec, (0, pad_len))
        mel_specs.append(mel_spec)
    
    mel_specs = torch.stack(mel_specs)
    
    # Pad text
    max_text_len = max(item['text_length'] for item in batch)
    texts = []
    text_lengths = []
    
    for item in batch:
        text = item['text']
        text_lengths.append(len(text))
        if len(text) < max_text_len:
            text = torch.cat([text, torch.zeros(max_text_len - len(text), dtype=text.dtype)])
        texts.append(text)
    
    texts = torch.stack(texts)
    text_lengths = torch.tensor(text_lengths)
    audio_lengths = torch.tensor([item['audio_length'] for item in batch])
    
    return {
        'mel_spectrogram': mel_specs,
        'text': texts,
        'text_lengths': text_lengths,
        'audio_lengths': audio_lengths
    }


def train_local(
    dataset_path: str,
    config_path: str = "configs/config.yaml",
    num_epochs: int = 10,
    batch_size: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_samples: int = None,
    learning_rate: float = 1e-3
):
    """Train model on local dataset."""
    
    print(f"\n{'='*70}")
    print(f"Arabic ASR Training on Local Dataset")
    print(f"{'='*70}\n")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"Config loaded from: {config_path}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {num_epochs}")
    
    # Initialize local dataset loader
    print(f"\nInitializing dataset loader...")
    loader = LocalDatasetLoader(
        dataset_path=dataset_path,
        max_samples=max_samples
    )
    
    loader.load_dataset()
    
    # Print dataset statistics
    print(f"\nComputing dataset statistics...")
    stats = loader.get_sample_statistics(min(100, len(loader)))
    print(f"  Average duration: {stats['avg_duration']:.2f}s")
    print(f"  Max duration: {stats['max_duration']:.2f}s")
    print(f"  Min duration: {stats['min_duration']:.2f}s")
    print(f"  Average text length: {stats['avg_text_length']:.0f} chars")
    print(f"  Files found ratio: {stats['files_found_ratio']*100:.1f}%")
    
    # Preview samples
    print(f"\nPreview of dataset samples:")
    loader.preview_samples(n=3)
    
    # Initialize preprocessor
    print(f"\nInitializing preprocessor...")
    preprocessor = AudioPreprocessor()
    
    # Build vocabulary from dataset
    print(f"Building character vocabulary from dataset...")
    vocab = CharacterVocabulary.from_dataset(loader)
    print(f"✓ Vocabulary size: {vocab.vocab_size}")
    
    # Create PyTorch dataset
    print(f"\nCreating PyTorch dataset...")
    dataset = AudioDataset(loader, preprocessor, vocab, max_samples=max_samples)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0
    )
    
    print(f"✓ DataLoader created with {len(dataloader)} batches")
    
    # Initialize model
    print(f"\nInitializing model...")
    model = ArabicASR(n_mels=80, vocab_size=vocab.vocab_size)
    model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model initialized with {num_params/1e6:.1f}M parameters")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )
    
    # Initialize learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=2,
        verbose=True
    )
    
    # CTC Loss
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction='mean')
    
    print(f"\n{'='*70}")
    print(f"Starting Training")
    print(f"{'='*70}\n")
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            # Move to device
            mel_specs = batch['mel_spectrogram'].to(device)
            texts = batch['text'].to(device)
            audio_lengths = batch['audio_lengths'].to(device)
            text_lengths = batch['text_lengths'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            
            # Model expects (batch, n_mels, time)
            logits = model(mel_specs)  # (time, batch, vocab_size)
            
            # CTC loss expects:
            # - logits: (T, N, C) - time, batch, classes
            # - targets: (N, S) - batch, seq
            # - input_lengths: (N,) - actual lengths in logits
            # - target_lengths: (N,) - actual lengths in targets
            
            loss = ctc_loss(
                logits,
                texts,
                audio_lengths,
                text_lengths
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / num_batches
                print(f"  Batch {batch_idx+1}/{len(dataloader)}: Loss={avg_loss:.4f}")
        
        # Epoch summary
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = f"models/checkpoints/epoch_{epoch+1:02d}_loss_{avg_loss:.4f}.pt"
        os.makedirs("models/checkpoints", exist_ok=True)
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'vocab_size': vocab.vocab_size
        }, checkpoint_path)
        print(f"✓ Checkpoint saved: {checkpoint_path}")
        
        # Learning rate scheduling
        scheduler.step(avg_loss)
    
    print(f"\n{'='*70}")
    print(f"Training Complete!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Arabic ASR on local dataset")
    parser.add_argument("--dataset-path", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to load")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    
    args = parser.parse_args()
    
    train_local(
        dataset_path=args.dataset_path,
        config_path=args.config,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        max_samples=args.max_samples,
        learning_rate=args.lr
    )

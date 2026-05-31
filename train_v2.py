"""
Main training script for Arabic ASR model.

Usage:
    python train.py --config configs/config.yaml
"""

import argparse
import logging
import yaml
import torch
import torch.optim as optim
from pathlib import Path

from src.model import ArabicASR
from src.trainer import Trainer
from src.dataset_loader import DatasetLoader
from src.preprocessor import AudioPreprocessor, CharacterVocabulary
from src.utils import setup_logging, get_device, create_experiment_dir, save_metrics


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    # Parse arguments
    parser = argparse.ArgumentParser(description="Train Arabic ASR model")
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Config file path')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto', help='Device (cuda/cpu/auto)')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup logging
    log_dir = create_experiment_dir(config['paths']['logs_dir'])
    logger = setup_logging(log_dir, name='arabic_asr_train')
    logger.info("=" * 60)
    logger.info("Arabic ASR Training Started")
    logger.info("=" * 60)
    logger.info(f"Config: {args.config}")
    logger.info(f"Log directory: {log_dir}")
    
    # Device
    if args.device == 'auto':
        device = get_device()
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    # Dataset loading
    logger.info("\n--- Loading Dataset ---")
    train_loader = DatasetLoader(
        dataset_name=config['dataset']['primary'],
        language=config['dataset']['language'],
        split='train',
        streaming=config['dataset']['streaming'],
        max_samples=config['dataset'].get('max_samples_for_testing')
    )
    
    val_loader = DatasetLoader(
        dataset_name=config['dataset']['primary'],
        language=config['dataset']['language'],
        split='validation',
        streaming=config['dataset']['streaming'],
        max_samples=config['dataset'].get('max_samples_for_testing')
    )
    
    # Build vocabulary
    logger.info("Building vocabulary...")
    dataset = train_loader.load_dataset()
    vocab = CharacterVocabulary.from_dataset(dataset, n_samples=100)
    logger.info(f"Vocabulary size: {vocab.size}")
    
    # Create model
    logger.info("\n--- Creating Model ---")
    model = ArabicASR(
        n_mels=config['audio']['n_mels'],
        vocab_size=vocab.size,
        cnn_filters=config['model']['cnn_filters'],
        cnn_kernel=config['model']['cnn_kernel'],
        cnn_dropout=config['model']['cnn_dropout'],
        lstm_units=config['model']['lstm_units'],
        lstm_layers=config['model']['lstm_layers'],
        lstm_dropout=config['model']['lstm_dropout'],
    )
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config['scheduler']['factor'],
        patience=config['scheduler']['patience'],
        min_lr=config['scheduler']['min_lr'],
        verbose=True
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        checkpoint_dir=config['paths']['checkpoints_dir']
    )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        start_epoch, metrics = trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Note: Actual training requires custom Dataset/DataLoader implementation
    logger.info("\n--- Training Setup Complete ---")
    logger.info("Note: Full training loop requires custom Dataset/DataLoader implementation")
    logger.info("Trainer and model are ready for training with actual data loaders")
    
    # Save training config
    metrics_path = Path(log_dir) / "config.yaml"
    with open(metrics_path, 'w') as f:
        yaml.dump(config, f)
    logger.info(f"Config saved to {metrics_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()

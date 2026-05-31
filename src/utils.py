"""
Utility functions for Arabic ASR system.
"""

import os
import json
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
from datetime import datetime


def create_experiment_dir(base_dir: str = "./logs") -> str:
    """
    Create timestamped experiment directory.
    
    Args:
        base_dir: Base logs directory
    
    Returns:
        Path to experiment directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, timestamp)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    metrics: Dict[str, float],
    path: str
) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        epoch: Current epoch
        metrics: Training metrics
        path: Save path
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
    }
    
    torch.save(checkpoint, path)
    logging.info(f"Checkpoint saved to {path}")


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    path: str,
    device: str = "cpu"
) -> Tuple[int, Dict[str, float]]:
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        path: Checkpoint path
        device: Device to load on
    
    Returns:
        Tuple of (epoch, metrics)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and checkpoint["scheduler_state_dict"]:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    epoch = checkpoint["epoch"]
    metrics = checkpoint["metrics"]
    
    logging.info(f"Checkpoint loaded from {path} (epoch {epoch})")
    return epoch, metrics


def validate_audio_shape(audio: np.ndarray, sample_rate: int = 16000) -> bool:
    """
    Validate audio array shape and type.
    
    Args:
        audio: Audio array
        sample_rate: Expected sample rate
    
    Returns:
        True if valid
    """
    if not isinstance(audio, np.ndarray):
        return False
    if audio.dtype not in [np.float32, np.float64]:
        return False
    if len(audio.shape) != 1:
        return False
    if len(audio) == 0:
        return False
    return True


def compute_data_statistics(dataset, n_samples: int = 1000) -> Dict[str, float]:
    """
    Compute statistics from dataset samples.
    
    Args:
        dataset: Dataset iterator
        n_samples: Number of samples to analyze
    
    Returns:
        Dictionary of statistics
    """
    durations = []
    text_lengths = []
    
    for i, sample in enumerate(dataset):
        if i >= n_samples:
            break
        
        audio_data = sample.get("audio", {}).get("array", [])
        sample_rate = sample.get("audio", {}).get("sampling_rate", 16000)
        duration = len(audio_data) / sample_rate if len(audio_data) > 0 else 0
        durations.append(duration)
        
        text = sample.get("sentence", "")
        text_lengths.append(len(text))
    
    if not durations:
        return {}
    
    return {
        "avg_duration_seconds": np.mean(durations),
        "max_duration_seconds": np.max(durations),
        "min_duration_seconds": np.min(durations),
        "std_duration_seconds": np.std(durations),
        "avg_text_length": np.mean(text_lengths),
        "max_text_length": np.max(text_lengths),
        "min_text_length": np.min(text_lengths),
        "num_samples_analyzed": len(durations),
    }


def save_metrics(metrics: Dict[str, Any], path: str) -> None:
    """
    Save metrics to JSON file.
    
    Args:
        metrics: Metrics dictionary
        path: Save path
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logging.info(f"Metrics saved to {path}")


def load_metrics(path: str) -> Dict[str, Any]:
    """
    Load metrics from JSON file.
    
    Args:
        path: Metrics file path
    
    Returns:
        Metrics dictionary
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Metrics file not found: {path}")
    
    with open(path, 'r') as f:
        return json.load(f)


def setup_logging(log_dir: str, name: str = "arabic_asr") -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_dir: Directory for log files
        name: Logger name
    
    Returns:
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    
    # File handler
    log_file = os.path.join(log_dir, f"{name}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_device() -> torch.device:
    """Get available device (CUDA or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

"""
Core data structures for Arabic ASR system.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
import numpy as np
import torch


@dataclass
class AudioSample:
    """Raw audio sample from dataset."""
    
    audio_array: np.ndarray           # Raw waveform (float32)
    sample_rate: int                  # Sample rate in Hz (16000)
    transcription: str                # Original text transcription
    speaker_id: Optional[str] = None  # Speaker identifier
    duration_seconds: float = 0.0     # Duration in seconds
    source_dataset: str = "common_voice"  # Source dataset name
    
    @property
    def num_samples(self) -> int:
        """Total number of audio samples in waveform."""
        return len(self.audio_array) if self.audio_array is not None else 0
    
    def validate(self) -> bool:
        """Validate audio sample integrity."""
        assert self.sample_rate == 16000, f"Expected 16kHz, got {self.sample_rate}"
        assert isinstance(self.audio_array, np.ndarray), "audio_array must be ndarray"
        assert self.audio_array.dtype in [np.float32, np.float64], "audio_array must be float"
        assert len(self.transcription) > 0, "transcription cannot be empty"
        assert self.duration_seconds > 0, "duration must be > 0"
        return True


@dataclass
class MelSpectrogram:
    """Mel-frequency spectrogram representation of audio."""
    
    data: torch.Tensor              # Shape: (n_mels, time_steps)
    n_mels: int                     # Number of mel bins
    sample_rate: int = 16000        # Original sample rate
    n_fft: int = 400                # FFT window size
    hop_length: int = 160           # Hop length
    f_min: float = 80.0             # Min frequency
    f_max: float = 7600.0           # Max frequency
    mean: float = 0.0               # Normalization mean
    std: float = 1.0                # Normalization std
    duration_seconds: float = 0.0   # Original audio duration
    
    @property
    def num_frames(self) -> int:
        """Number of time frames (columns)."""
        return self.data.shape[1]
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Shape as (n_mels, time_steps)."""
        return self.data.shape
    
    def validate(self) -> bool:
        """Validate mel-spectrogram."""
        assert self.data.shape[0] == self.n_mels, f"Mels mismatch: {self.data.shape[0]} vs {self.n_mels}"
        assert self.data.dtype == torch.float32, "data must be float32"
        assert self.data.shape[1] > 0, "time steps must be > 0"
        return True


@dataclass
class CharacterVocabulary:
    """Character-level vocabulary for CTC."""
    
    char2idx: Dict[str, int]        # Character → index mapping
    idx2char: Dict[int, str]        # Index → character mapping
    CTC_BLANK: int = 0              # CTC alignment blank token
    
    @property
    def size(self) -> int:
        """Total vocabulary size (includes CTC blank)."""
        return len(self.char2idx) + 1
    
    @property
    def characters(self) -> List[str]:
        """List of characters (excluding CTC blank)."""
        return sorted(self.char2idx.keys())
    
    def encode(self, text: str) -> torch.Tensor:
        """
        Convert text to character indices.
        
        Args:
            text: Normalized Arabic text
        
        Returns:
            Tensor of character indices
        """
        indices = [self.char2idx.get(c, self.CTC_BLANK) for c in text]
        return torch.tensor(indices, dtype=torch.long)
    
    def decode(self, indices: torch.Tensor) -> str:
        """
        Convert character indices to text.
        
        Args:
            indices: Tensor of character indices
        
        Returns:
            Decoded text string
        """
        indices = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
        chars = [self.idx2char.get(int(i), "?") for i in indices]
        return "".join(chars)


@dataclass
class TrainingBatch:
    """Batch of preprocessed samples for training."""
    
    mel_spectrograms: torch.Tensor  # Shape: (batch, n_mels, time_steps)
    input_lengths: torch.Tensor     # Shape: (batch,)
    target_texts: List[str]         # List of ground-truth texts
    target_indices: torch.Tensor    # Concatenated character indices
    target_lengths: torch.Tensor    # Shape: (batch,)
    
    @property
    def batch_size(self) -> int:
        """Batch size."""
        return self.mel_spectrograms.shape[0]
    
    @property
    def max_time_steps(self) -> int:
        """Maximum time steps in batch."""
        return self.mel_spectrograms.shape[2]
    
    def to_device(self, device: str) -> "TrainingBatch":
        """Move batch to device."""
        return TrainingBatch(
            mel_spectrograms=self.mel_spectrograms.to(device),
            input_lengths=self.input_lengths.to(device),
            target_texts=self.target_texts,
            target_indices=self.target_indices.to(device),
            target_lengths=self.target_lengths.to(device),
        )
    
    def validate(self) -> bool:
        """Validate batch consistency."""
        batch_size = self.batch_size
        assert self.input_lengths.shape == (batch_size,), "input_lengths mismatch"
        assert self.target_lengths.shape == (batch_size,), "target_lengths mismatch"
        assert len(self.target_texts) == batch_size, "target_texts length mismatch"
        return True


@dataclass
class EvaluationMetrics:
    """Model evaluation metrics."""
    
    wer: float                      # Word Error Rate (0-1)
    cer: float                      # Character Error Rate (0-1)
    inference_time_ms: float        # Milliseconds per sample
    num_samples: int                # Number of test samples
    predictions: List[str] = field(default_factory=list)  # Model predictions
    references: List[str] = field(default_factory=list)   # Ground truth
    
    def __str__(self) -> str:
        return (
            f"WER: {self.wer:.4f} | CER: {self.cer:.4f} | "
            f"Latency: {self.inference_time_ms:.1f}ms | "
            f"Samples: {self.num_samples}"
        )
    
    def to_dict(self) -> Dict:
        """Export as dictionary."""
        return {
            "wer": self.wer,
            "cer": self.cer,
            "inference_time_ms": self.inference_time_ms,
            "num_samples": self.num_samples,
        }

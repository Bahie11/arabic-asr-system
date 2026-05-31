# Data Model: Arabic ASR System

**Date**: 2026-05-02  
**Reference**: `/specs/001-arabic-asr/plan.md`  
**Status**: Phase 1 Complete

---

## Overview

This document defines the data structures, entities, and their relationships for the Arabic ASR system.

---

## Core Entities

### Entity: AudioSample

Represents a single raw audio sample from HuggingFace datasets.

```python
@dataclass
class AudioSample:
    audio_array: np.ndarray          # Raw waveform (float32)
    sample_rate: int                 # Sample rate in Hz (always 16000)
    transcription: str               # Original text transcription
    speaker_id: Optional[str]        # Speaker identifier (if available)
    duration_seconds: float          # Duration in seconds
    source_dataset: str              # "common_voice" or "masc"
    
    @property
    def num_samples(self) -> int:
        """Total number of audio samples."""
        return len(self.audio_array)
    
    def validate(self):
        """Validate audio sample integrity."""
        assert self.sample_rate == 16000, f"Expected 16kHz, got {self.sample_rate}"
        assert isinstance(self.audio_array, np.ndarray), "audio_array must be ndarray"
        assert self.audio_array.dtype == np.float32, "audio_array must be float32"
        assert len(self.transcription) > 0, "transcription cannot be empty"
```

### Entity: MelSpectrogram

Represents preprocessed audio as mel-frequency spectrogram.

```python
@dataclass
class MelSpectrogram:
    data: torch.Tensor              # Shape: (n_mels, time_steps), dtype=float32
    n_mels: int                     # Number of mel frequency bins
    sample_rate: int                # Original sample rate (16000)
    n_fft: int                      # FFT window size (400)
    hop_length: int                 # Hop length (160)
    f_min: float                    # Minimum frequency (80 Hz)
    f_max: float                    # Maximum frequency (7600 Hz)
    mean: float                     # Mean used for normalization
    std: float                      # Std used for normalization
    duration_seconds: float         # Original audio duration
    
    @property
    def num_frames(self) -> int:
        """Number of time frames (columns)."""
        return self.data.shape[1]
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Shape as (n_mels, time_steps)."""
        return self.data.shape
    
    def to_tensor(self, batch_first: bool = True) -> torch.Tensor:
        """Convert to tensor for model input.
        
        Returns:
            If batch_first=True: (1, n_mels, time_steps) for single sample
            If batch_first=False: (time_steps, n_mels) for sequence
        """
        if batch_first:
            return self.data.unsqueeze(0)
        else:
            return self.data.T
```

### Entity: TextNormalization

Represents normalization rules applied to Arabic text.

```python
@dataclass
class TextNormalization:
    """Configuration for Arabic text normalization."""
    
    remove_diacritics: bool = True          # Remove tashkeel
    normalize_alef: bool = True             # أ, إ, ا → ا
    normalize_waw_hamza: bool = True        # ؤ → و
    normalize_yaa_hamza: bool = True        # ئ → ي
    normalize_taa_marbuta: bool = True      # ة → ه
    normalize_alef_maksura: bool = True     # ى → ي
    remove_punctuation: bool = True         # Remove non-Arabic chars
    normalize_whitespace: bool = True       # Collapse multiple spaces
    
    def apply(self, text: str) -> str:
        """Apply all normalization rules to text."""
        # Implementation in AudioPreprocessor
        pass
```

### Entity: CharacterVocabulary

Represents the character-level vocabulary for CTC.

```python
@dataclass
class CharacterVocabulary:
    """Arabic character vocabulary with CTC blank token."""
    
    # Mappings
    char2idx: Dict[str, int]        # Character → index (0 reserved for CTC blank)
    idx2char: Dict[int, str]        # Index → character
    
    # Special tokens
    CTC_BLANK: int = 0              # CTC alignment token (not printed)
    
    @property
    def size(self) -> int:
        """Total vocabulary size (includes CTC blank)."""
        return len(self.char2idx) + 1
    
    @property
    def characters(self) -> List[str]:
        """List of characters (excluding CTC blank)."""
        return sorted(self.char2idx.keys())
    
    def encode(self, text: str) -> torch.Tensor:
        """Convert text to character indices.
        
        Args:
            text: Normalized Arabic text
        
        Returns:
            Tensor of shape (text_length,) with character indices
        """
        indices = [self.char2idx.get(c, self.CTC_BLANK) for c in text]
        return torch.tensor(indices, dtype=torch.long)
    
    def decode(self, indices: torch.Tensor) -> str:
        """Convert character indices to text.
        
        Args:
            indices: Tensor of character indices
        
        Returns:
            Decoded text string
        """
        chars = [self.idx2char.get(int(i), "?") for i in indices]
        return "".join(chars)
    
    @staticmethod
    def from_dataset(dataset_iter, n_samples: int = 500) -> "CharacterVocabulary":
        """Build vocabulary from dataset samples."""
        vocab = set()
        for i, sample in enumerate(dataset_iter):
            if i >= n_samples:
                break
            # Assume sample has "sentence" field
            text = sample.get("sentence", "")
            vocab.update(text)
        
        # Sort for deterministic ordering
        sorted_vocab = sorted(list(vocab))
        char2idx = {c: i+1 for i, c in enumerate(sorted_vocab)}  # 0 is CTC blank
        idx2char = {i+1: c for i, c in enumerate(sorted_vocab)}
        
        return CharacterVocabulary(char2idx=char2idx, idx2char=idx2char)
```

### Entity: TrainingBatch

Represents a batch of samples for model training.

```python
@dataclass
class TrainingBatch:
    """Batch of preprocessed samples for training/evaluation."""
    
    mel_spectrograms: torch.Tensor  # Shape: (batch, n_mels, time_steps)
    input_lengths: torch.Tensor     # Shape: (batch,) - actual time steps per sample
    target_texts: List[str]         # List of ground-truth texts
    target_indices: torch.Tensor    # Concatenated character indices for CTC
    target_lengths: torch.Tensor    # Shape: (batch,) - length of each target
    
    @property
    def batch_size(self) -> int:
        return self.mel_spectrograms.shape[0]
    
    @property
    def max_time_steps(self) -> int:
        return self.mel_spectrograms.shape[2]
    
    def to_device(self, device: str) -> "TrainingBatch":
        """Move batch to specified device (cuda/cpu)."""
        return TrainingBatch(
            mel_spectrograms=self.mel_spectrograms.to(device),
            input_lengths=self.input_lengths.to(device),
            target_texts=self.target_texts,
            target_indices=self.target_indices.to(device),
            target_lengths=self.target_lengths.to(device),
        )
```

### Entity: EvaluationMetrics

Represents evaluation results.

```python
@dataclass
class EvaluationMetrics:
    """Model evaluation metrics."""
    
    wer: float                      # Word Error Rate (0-1)
    cer: float                      # Character Error Rate (0-1)
    inference_time_ms: float        # Milliseconds per sample
    num_samples: int                # Number of test samples
    predictions: List[str]          # Model predictions
    references: List[str]           # Ground truth
    
    def __str__(self) -> str:
        return (
            f"WER: {self.wer:.4f} | CER: {self.cer:.4f} | "
            f"Latency: {self.inference_time_ms:.1f}ms | "
            f"Samples: {self.num_samples}"
        )
    
    def to_dict(self) -> Dict[str, float]:
        """Export as dictionary for JSON serialization."""
        return {
            "wer": self.wer,
            "cer": self.cer,
            "inference_time_ms": self.inference_time_ms,
            "num_samples": self.num_samples,
        }
```

---

## Data Relationships

```
HuggingFace Dataset
    ↓
    ├─→ AudioSample (raw)
    │   ├─→ audio_array (16kHz)
    │   └─→ transcription (raw Arabic text)
    │
    ├─→ TextNormalization.apply()
    │   └─→ normalized_text
    │
    ├─→ AudioPreprocessor.compute_mel_spectrogram()
    │   └─→ MelSpectrogram (80 bins, normalized)
    │
    ├─→ CharacterVocabulary.encode()
    │   └─→ target_indices (for CTC)
    │
    └─→ TrainingBatch (collated for training)
        ├─→ mel_spectrograms (batch × 80 × time)
        ├─→ input_lengths
        ├─→ target_indices
        └─→ target_lengths

Model Training
    ↓
    ├─→ Forward pass: MelSpectrogram → logits (batch × time × vocab_size)
    ├─→ CTC Loss: logits + targets → scalar loss
    └─→ Backward pass: loss → gradients

Model Evaluation
    ↓
    ├─→ Inference: MelSpectrogram → logits
    ├─→ Greedy decoding: logits → predicted_text
    ├─→ Compare vs. reference_text
    └─→ EvaluationMetrics (WER, CER, latency)
```

---

## Validation Rules

### AudioSample Validation
```python
def validate_audio_sample(sample: AudioSample):
    assert sample.sample_rate == 16000
    assert sample.audio_array.dtype == np.float32
    assert len(sample.audio_array) > 0
    assert len(sample.transcription) > 0
    assert sample.duration_seconds > 0
```

### MelSpectrogram Validation
```python
def validate_mel_spectrogram(mel: MelSpectrogram):
    assert mel.data.shape[0] == mel.n_mels, f"Mels mismatch: {mel.data.shape[0]} vs {mel.n_mels}"
    assert mel.data.dtype == torch.float32
    assert abs(mel.data.mean()) < 0.1, f"Mean not normalized: {mel.data.mean()}"
    assert abs(mel.data.std() - 1.0) < 0.1, f"Std not normalized: {mel.data.std()}"
```

### TrainingBatch Validation
```python
def validate_training_batch(batch: TrainingBatch):
    batch_size = batch.batch_size
    assert batch.input_lengths.shape == (batch_size,)
    assert batch.target_lengths.shape == (batch_size,)
    assert len(batch.target_texts) == batch_size
    assert batch.mel_spectrograms.shape[0] == batch_size
```

---

## Storage Strategy

### Training Run Storage
```
logs/
├── training.log              # Per-epoch: loss, learning rate
└── metrics.json              # Final: WER, CER, latency

models/checkpoints/
├── arabic_asr_best.pt        # Best model (lowest val loss)
└── arabic_asr_latest.pt      # Latest model (optional, for recovery)

configs/
└── config.yaml               # Hyperparameters used
```

### Output Files
```
README.md                      # Results table, architecture diagram
```

---

## Type Definitions

```python
# For type hints in code
OptionalAudioSample = Optional[AudioSample]
AudioBatch = List[AudioSample]
MelBatch = torch.Tensor  # (batch, n_mels, time)
LogitTensor = torch.Tensor  # (batch, time, vocab_size)
```

---

## Serialization Formats

### Model Checkpoint
```python
torch.save({
    "model_state_dict": model.state_dict(),
    "vocab": {
        "char2idx": vocabulary.char2idx,
        "idx2char": vocabulary.idx2char,
    },
    "config": {
        "n_mels": 80,
        "vocab_size": 101,
        "sample_rate": 16000,
    },
    "metrics": {
        "wer": 0.22,
        "cer": 0.08,
    },
}, "arabic_asr_best.pt")
```

### Metrics Export
```json
{
  "wer": 0.22,
  "cer": 0.08,
  "inference_time_ms": 95.3,
  "num_samples": 1000,
  "timestamp": "2026-05-02T15:30:00Z"
}
```

---

## Scalability Considerations

### Current Scale
- Samples: ~10K per split
- Vocabulary: ~100 characters
- Model parameters: ~25M
- Memory: ~50MB model + 200MB data cache

### Future Scale (if needed)
- Samples: 100K+ (larger datasets)
- Vocabulary: 1K+ (multilingual)
- Model parameters: 100M+ (Transformer upgrade)
- Memory: Model compression via quantization

---

## Summary

This data model supports:
- ✅ Streaming data pipeline (no persistence)
- ✅ Variable-length audio/text handling
- ✅ CTC-compatible training data preparation
- ✅ Efficient batch processing
- ✅ Reproducible model evaluation
- ✅ Easy serialization and checkpointing

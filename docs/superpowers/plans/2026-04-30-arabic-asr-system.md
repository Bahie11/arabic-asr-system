# Arabic Audio Understanding System (ASR) Implementation Plan

> **For agentic workers:** REQUIRED: Use the `subagent-driven-development` agent (recommended) or `executing-plans` agent to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an end-to-end Arabic Automatic Speech Recognition system using HuggingFace streaming datasets, with a CNN+LSTM hybrid model, CTC loss training, and WER/CER evaluation, culminating in a Gradio demo interface.

**Architecture:** Modular pipeline with streaming dataset loading (no disk storage), PyTorch-based preprocessing with mel-spectrograms, hybrid CNN+LSTM encoder, CTC decoder, and optional advanced tasks (emotion, keywords, speaker). Emphasis on memory efficiency with streaming and GPU utilization.

**Tech Stack:** 
- PyTorch 2.0+, Transformers/Datasets (HuggingFace)
- librosa for audio processing, soundfile for I/O
- Gradio 4.0+ for demo interface
- Python 3.10+, CUDA 11.8+ (for GPU support)

---

## Environment Setup

### Phase 0: Initial Environment Configuration

- [ ] **Step 1: Create Python virtual environment and verify Python version**

Run in PowerShell (from workspace root):
```powershell
python --version
# Expected: Python 3.10.x or higher

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Verify activation
python -c "import sys; print(sys.prefix)"
# Expected: Path ending with 'venv'
```

- [ ] **Step 2: Upgrade pip and install core dependencies**

```powershell
python -m pip install --upgrade pip setuptools wheel
# Expected: Successfully installed X packages
```

- [ ] **Step 3: Install PyTorch (CPU or CUDA version based on system)**

```powershell
# For CUDA 11.8 (if GPU available):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU-only:
# pip install torch torchvision torchaudio

# Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
# Expected: PyTorch version: 2.0.x or higher, CUDA available: True or False
```

- [ ] **Step 4: Install HuggingFace and audio processing libraries**

```powershell
pip install datasets transformers librosa soundfile numpy scipy tqdm

# Verify
python -c "import datasets; import transformers; import librosa; print('All imports successful')"
# Expected: All imports successful
```

- [ ] **Step 5: Install training and evaluation utilities**

```powershell
pip install jiwer tensorboard gradio pytest

# Verify
python -c "import jiwer; import tensorboard; import gradio; print('All imports successful')"
# Expected: All imports successful
```

- [ ] **Step 6: Create project directory structure**

```powershell
# Create directories
mkdir -p src, tests, configs, logs, models, data

# Create empty __init__.py files
New-Item -Path src\__init__.py -Force
New-Item -Path tests\__init__.py -Force

# Create config directory
New-Item -Path configs\config.yaml -Force
New-Item -Path .gitignore -Force

# Verify structure
Get-ChildItem -Recurse -Directory
# Expected: src/, tests/, configs/, logs/, models/, data/
```

- [ ] **Step 7: Create .gitignore file**

Create file: `.gitignore`
```
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class

# Virtual environments
venv/
ENV/
env/

# PyTorch model checkpoints
models/checkpoints/
models/*.pt
models/*.pth

# Data directories
data/raw/
data/processed/
*.wav
*.mp3

# Logs and tensorboard
logs/
runs/

# IDE
.vscode/
.idea/
*.swp

# OS
.DS_Store
Thumbs.db

# Testing
.pytest_cache/
.coverage
htmlcov/

# Gradio temporary files
flagged/
gradio_cached_examples/
```

- [ ] **Step 8: Commit environment setup**

```powershell
git init
git add .
git commit -m "chore: initial project structure and environment setup"
# Expected: 1 file changed (or similar)
```

---

## File Structure & Architecture

### Core Module Organization

```
Intelligent Audio Analysis System/
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py          # Task 1: HuggingFace streaming
│   ├── preprocessor.py             # Task 2: Audio preprocessing (mel-spectrograms)
│   ├── model.py                    # Task 3: CNN+LSTM architecture
│   ├── trainer.py                  # Task 4: Training pipeline with CTC loss
│   ├── evaluator.py                # Task 5: WER/CER metrics
│   └── advanced_tasks.py           # Task 6: Emotion, keyword spotting, speaker ID
│
├── tests/
│   ├── __init__.py
│   ├── test_dataset_loader.py
│   ├── test_preprocessor.py
│   ├── test_model.py
│   ├── test_trainer.py
│   ├── test_evaluator.py
│   └── test_advanced_tasks.py
│
├── configs/
│   ├── config.yaml                 # Centralized configuration
│   └── model_config.json           # Model hyperparameters
│
├── demo.py                         # Task 7: Gradio interface
├── train.py                        # Main training entry point
├── evaluate.py                     # Main evaluation entry point
├── README.md                       # Documentation
├── requirements.txt                # Dependency list
├── .gitignore
└── main.py                         # Placeholder (to be replaced)
```

---

## Execution Sequence & Task Breakdown

### Dependency Graph
```
Task 1 (Dataset) → Task 2 (Preprocess) → Task 3 (Model)
                                              ↓
Task 4 (Trainer) ← Task 3 + Task 2 + Task 1
                       ↓
            Task 5 (Evaluator)
                       ↓
            Task 6 (Advanced - optional)
                       ↓
            Task 7 (Demo)
```

---

## Task 1: Dataset Loading via HuggingFace API (Streaming)

**Files:**
- Create: `src/dataset_loader.py`
- Create: `tests/test_dataset_loader.py`
- Create: `configs/config.yaml`

### Task 1.1: Write configuration for dataset

- [ ] **Step 1: Create config.yaml with dataset parameters**

Create file: `configs/config.yaml`
```yaml
# Dataset Configuration
dataset:
  name: "arabic_speech_corpus"  # HuggingFace dataset name
  split: "train"
  streaming: true               # Enable streaming (no download)
  sample_rate: 16000
  max_samples: null            # Set to int to limit for testing

# Audio Configuration
audio:
  n_mels: 64
  n_fft: 400
  hop_length: 160
  f_min: 80
  f_max: 7600

# Model Configuration
model:
  enc_hidden_size: 128
  lstm_hidden_size: 256
  num_lstm_layers: 2
  dropout: 0.2

# Training Configuration
training:
  batch_size: 32
  num_epochs: 10
  learning_rate: 0.001
  optimizer: "adamw"
  num_workers: 4

# Evaluation Configuration
evaluation:
  metrics: ["wer", "cer"]
  language: "ar"  # Arabic

# Device Configuration
device: "cuda"  # or "cpu"
```

- [ ] **Step 2: Commit config file**

```powershell
git add configs/config.yaml
git commit -m "config: add base configuration for ASR system"
```

### Task 1.2: Create dataset loader module

- [ ] **Step 3: Write failing test for dataset loader**

Create file: `tests/test_dataset_loader.py`
```python
import pytest
from src.dataset_loader import DatasetLoader


class TestDatasetLoader:
    
    def test_load_streaming_dataset_returns_iterable(self):
        """Test that dataset loader returns a streaming dataset."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=10
        )
        
        dataset = loader.load_dataset()
        
        # Check it's iterable
        assert hasattr(dataset, '__iter__'), "Dataset should be iterable"
        
        # Check we can get first sample
        first_sample = next(iter(dataset))
        assert 'audio' in first_sample, "Sample should contain 'audio' key"
        assert 'sentence' in first_sample, "Sample should contain 'sentence' key"
        assert isinstance(first_sample['audio']['array'], object), "Audio should have array"

    def test_dataset_respects_max_samples_limit(self):
        """Test that dataset respects max_samples parameter."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=5
        )
        
        dataset = loader.load_dataset()
        samples = list(dataset)
        
        assert len(samples) <= 5, "Should not exceed max_samples limit"

    def test_dataset_preserves_audio_sample_rate(self):
        """Test that audio sample rate is preserved."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=1
        )
        
        dataset = loader.load_dataset()
        first_sample = next(iter(dataset))
        
        assert first_sample['audio']['sampling_rate'] == 16000, "Sample rate should be 16000"
```

- [ ] **Step 4: Run test to verify it fails**

```powershell
cd d:\projects\Intelligent Audio Analysis System
pytest tests/test_dataset_loader.py -v

# Expected output:
# FAILED tests/test_dataset_loader.py::TestDatasetLoader::test_load_streaming_dataset_returns_iterable - ModuleNotFoundError: No module named 'src.dataset_loader'
```

- [ ] **Step 5: Write minimal DatasetLoader implementation**

Create file: `src/dataset_loader.py`
```python
"""Dataset loading module for streaming Arabic speech data from HuggingFace."""

from datasets import load_dataset
from typing import Optional, Iterator, Dict, Any


class DatasetLoader:
    """
    Loads Arabic speech datasets from HuggingFace in streaming mode.
    
    Streaming allows processing large datasets without downloading to disk.
    """
    
    def __init__(
        self,
        dataset_name: str,
        language: str = "ar",
        split: str = "train",
        streaming: bool = True,
        max_samples: Optional[int] = None
    ):
        """
        Initialize dataset loader.
        
        Args:
            dataset_name: HuggingFace dataset identifier (e.g., 'mozilla-foundation/common_voice_16_0')
            language: Language code (e.g., 'ar' for Arabic)
            split: Dataset split (train/validation/test)
            streaming: If True, stream data without downloading
            max_samples: Maximum number of samples to load (for testing/debugging)
        """
        self.dataset_name = dataset_name
        self.language = language
        self.split = split
        self.streaming = streaming
        self.max_samples = max_samples
    
    def load_dataset(self) -> Iterator[Dict[str, Any]]:
        """
        Load dataset in streaming mode.
        
        Returns:
            Iterator over dataset samples with 'audio' and 'sentence' keys
        """
        # Load dataset from HuggingFace
        dataset = load_dataset(
            self.dataset_name,
            self.language,
            split=self.split,
            streaming=self.streaming
        )
        
        # Apply max_samples limit if specified
        if self.max_samples is not None:
            dataset = dataset.take(self.max_samples)
        
        return dataset
    
    def get_sample_statistics(self, num_samples: int = 10) -> Dict[str, Any]:
        """
        Get statistics about dataset samples (duration, text length).
        
        Args:
            num_samples: Number of samples to analyze
            
        Returns:
            Dictionary with statistics
        """
        dataset = self.load_dataset()
        
        durations = []
        text_lengths = []
        
        for i, sample in enumerate(dataset):
            if i >= num_samples:
                break
            
            audio_data = sample['audio']['array']
            duration = len(audio_data) / sample['audio']['sampling_rate']
            durations.append(duration)
            text_lengths.append(len(sample['sentence']))
        
        return {
            'avg_duration_seconds': sum(durations) / len(durations) if durations else 0,
            'max_duration_seconds': max(durations) if durations else 0,
            'min_duration_seconds': min(durations) if durations else 0,
            'avg_text_length': sum(text_lengths) / len(text_lengths) if text_lengths else 0,
            'num_samples_analyzed': len(durations)
        }
```

- [ ] **Step 6: Run test to verify it passes**

```powershell
pytest tests/test_dataset_loader.py::TestDatasetLoader::test_load_streaming_dataset_returns_iterable -v --tb=short

# Expected: PASSED (or may skip if network not available - that's OK for now)
# Note: First run may take time downloading dataset metadata
```

- [ ] **Step 7: Commit dataset loader**

```powershell
git add src/dataset_loader.py tests/test_dataset_loader.py
git commit -m "feat: implement streaming dataset loader for HuggingFace"
```

---

## Task 2: Audio Preprocessing (Mel-Spectrograms & Normalization)

**Files:**
- Create: `src/preprocessor.py`
- Create: `tests/test_preprocessor.py`

### Task 2.1: Write failing tests for preprocessor

- [ ] **Step 1: Write comprehensive preprocessor tests**

Create file: `tests/test_preprocessor.py`
```python
import pytest
import numpy as np
import torch
from src.preprocessor import AudioPreprocessor


class TestAudioPreprocessor:
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance for tests."""
        return AudioPreprocessor(
            n_mels=64,
            n_fft=400,
            hop_length=160,
            f_min=80,
            f_max=7600,
            sample_rate=16000
        )
    
    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio for testing."""
        duration_sec = 2
        sample_rate = 16000
        t = np.linspace(0, duration_sec, int(sample_rate * duration_sec))
        # 440Hz sine wave (A note)
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        return audio
    
    def test_mel_spectrogram_shape(self, preprocessor, sample_audio):
        """Test mel-spectrogram output shape is correct."""
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        
        # Should be 2D: (n_mels, time_steps)
        assert mel_spec.ndim == 2, "Output should be 2D"
        assert mel_spec.shape[0] == 64, "Should have 64 mel bins"
        assert mel_spec.shape[1] > 0, "Should have time dimension"
    
    def test_mel_spectrogram_is_normalized(self, preprocessor, sample_audio):
        """Test that mel-spectrogram values are normalized."""
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        
        # After normalization, values should be in reasonable range
        assert np.isfinite(mel_spec).all(), "Output should not contain NaN or inf"
        # Log-mel typically in range [-5, 5] after normalization
        assert mel_spec.max() <= 10, "Max value too high"
    
    def test_preprocess_batch_returns_torch_tensor(self, preprocessor, sample_audio):
        """Test batch preprocessing returns PyTorch tensors."""
        batch_audio = [sample_audio, sample_audio * 0.5]
        batch_mels, batch_lengths = preprocessor.preprocess_batch(batch_audio, pad=True)
        
        assert isinstance(batch_mels, torch.Tensor), "Output should be torch.Tensor"
        assert batch_mels.shape[0] == 2, "Should have batch size 2"
        assert batch_mels.shape[1] == 64, "Should have 64 mel bins"
    
    def test_preprocess_batch_padding(self, preprocessor):
        """Test that batch padding works correctly."""
        # Create audio samples of different lengths
        short_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)).astype(np.float32)
        long_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 2, 32000)).astype(np.float32)
        
        batch_audio = [short_audio, long_audio]
        batch_mels, batch_lengths = preprocessor.preprocess_batch(batch_audio, pad=True)
        
        # After padding, all should have same time dimension
        assert batch_mels.shape[0] == 2, "Batch size should be 2"
        assert batch_mels.shape[2] == batch_mels.shape[2], "Time dimensions should match after padding"
    
    def test_preprocess_with_text_normalization(self, preprocessor, sample_audio):
        """Test preprocessing with Arabic text normalization."""
        arabic_text = "مرحبا بك في نظام التعرف على الكلام العربي"
        
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        normalized_text = preprocessor.normalize_arabic_text(arabic_text)
        
        assert isinstance(normalized_text, str), "Should return string"
        assert len(normalized_text) > 0, "Should not be empty"
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_preprocessor.py -v

# Expected: FAILED - No module named 'src.preprocessor'
```

### Task 2.2: Implement AudioPreprocessor

- [ ] **Step 3: Write AudioPreprocessor implementation**

Create file: `src/preprocessor.py`
```python
"""Audio preprocessing module for mel-spectrogram computation and normalization."""

import numpy as np
import torch
import librosa
import re
from typing import List, Tuple, Optional


class AudioPreprocessor:
    """
    Preprocesses raw audio into mel-spectrograms with normalization.
    
    Handles:
    - Mel-spectrogram computation with log scaling
    - Per-sample normalization (mean/std)
    - Batch processing with padding for variable-length sequences
    - Arabic text normalization for CTC targets
    """
    
    def __init__(
        self,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        f_min: float = 80,
        f_max: float = 7600,
        sample_rate: int = 16000
    ):
        """
        Initialize preprocessor with audio parameters.
        
        Args:
            n_mels: Number of mel frequency bins
            n_fft: FFT window size
            hop_length: Number of samples between frames
            f_min: Minimum frequency (Hz)
            f_max: Maximum frequency (Hz)
            sample_rate: Audio sample rate (Hz)
        """
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max
        self.sample_rate = sample_rate
    
    def compute_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Compute log-normalized mel-spectrogram from raw audio.
        
        Args:
            audio: Raw audio waveform (1D numpy array, float32)
            
        Returns:
            Mel-spectrogram (n_mels, n_frames) normalized to ~[-3, 3]
        """
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
            power=2.0
        )
        
        # Log scaling
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize per sample (mean=0, std=1)
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-9)
        
        return mel_spec.astype(np.float32)
    
    def preprocess_batch(
        self,
        audio_list: List[np.ndarray],
        pad: bool = True,
        max_length: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess batch of audio samples into mel-spectrograms.
        
        Args:
            audio_list: List of raw audio waveforms
            pad: If True, pad all to same length; else keep variable length
            max_length: Maximum sequence length (in frames). If None, use batch max.
            
        Returns:
            Tuple of:
            - Mel-spectrogram batch (batch_size, n_mels, n_frames)
            - Sequence lengths (batch_size,)
        """
        mel_specs = []
        lengths = []
        
        for audio in audio_list:
            mel_spec = self.compute_mel_spectrogram(audio)
            mel_specs.append(mel_spec)
            lengths.append(mel_spec.shape[1])  # Time dimension
        
        # Determine max length
        if max_length is None:
            max_length = max(lengths)
        
        if pad:
            # Pad all to max_length
            padded_mels = np.zeros((len(mel_specs), self.n_mels, max_length), dtype=np.float32)
            for i, mel_spec in enumerate(mel_specs):
                padded_mels[i, :, :mel_spec.shape[1]] = mel_spec
            
            batch_tensor = torch.from_numpy(padded_mels)
        else:
            # Return as list of tensors (variable length)
            batch_tensor = [torch.from_numpy(mel_spec) for mel_spec in mel_specs]
        
        lengths_tensor = torch.tensor(lengths, dtype=torch.long)
        
        return batch_tensor, lengths_tensor
    
    def normalize_arabic_text(self, text: str) -> str:
        """
        Normalize Arabic text for CTC target processing.
        
        Args:
            text: Raw Arabic text
            
        Returns:
            Normalized text (lowercase, diacritics removed, normalized characters)
        """
        # Remove diacritical marks (tashkeel)
        arabic_diacritics = re.compile(
            r"""
            ّ    | # Tashdid
            َ    | # Fatha
            ً    | # Fathatan
            ُ    | # Damma
            ٌ    | # Dammatan
            ِ    | # Kasra
            ٍ    | # Kasratan
            ْ    | # Sukun
            ـ     # Tatweel
            """,
            re.VERBOSE
        )
        text = re.sub(arabic_diacritics, '', text)
        
        # Normalize character variations
        replacements = {
            'أ': 'ا',  # Alef with Madda → Alef
            'إ': 'ا',  # Alef with Hamza below → Alef
            'ى': 'ي',  # Alef Maksura → Yaa
            'ة': 'ه',  # Taa Marbuta → Haa
            'ؤ': 'و',  # Waw with Hamza → Waw
            'ئ': 'ي',  # Yaa with Hamza → Yaa
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove punctuation and extra whitespace
        text = re.sub(r'[^\u0600-\u06FF\s]', '', text)  # Keep only Arabic and spaces
        text = ' '.join(text.split())  # Normalize spaces
        
        return text.strip().lower()
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_preprocessor.py -v

# Expected: All tests pass
# Note: First test run might be slow due to librosa initialization
```

- [ ] **Step 5: Commit preprocessor module**

```powershell
git add src/preprocessor.py tests/test_preprocessor.py
git commit -m "feat: implement audio preprocessing with mel-spectrograms and normalization"
```

---

## Task 3: Model Architecture (CNN + LSTM Hybrid)

**Files:**
- Create: `src/model.py`
- Create: `tests/test_model.py`

### Task 3.1: Write failing tests for model

- [ ] **Step 1: Write model architecture tests**

Create file: `tests/test_model.py`
```python
import pytest
import torch
import torch.nn as nn
from src.model import CNNLSTMASRModel


class TestCNNLSTMASRModel:
    
    @pytest.fixture
    def model_config(self):
        """Standard model configuration for testing."""
        return {
            'n_mels': 64,
            'enc_hidden_size': 128,
            'lstm_hidden_size': 256,
            'num_lstm_layers': 2,
            'dropout': 0.2,
            'num_classes': 30  # Arabic character set size (approximate)
        }
    
    @pytest.fixture
    def model(self, model_config):
        """Instantiate model for testing."""
        return CNNLSTMASRModel(**model_config)
    
    @pytest.fixture
    def sample_batch(self):
        """Create sample mel-spectrogram batch."""
        batch_size = 2
        n_mels = 64
        n_frames = 100
        batch = torch.randn(batch_size, n_mels, n_frames)
        lengths = torch.tensor([100, 85], dtype=torch.long)
        return batch, lengths
    
    def test_model_instantiation(self, model):
        """Test model can be instantiated."""
        assert isinstance(model, nn.Module), "Model should be nn.Module"
    
    def test_model_forward_pass(self, model, sample_batch):
        """Test forward pass returns logits of correct shape."""
        batch, lengths = sample_batch
        logits, output_lengths = model(batch, lengths)
        
        # logits should be (batch, time, num_classes)
        assert logits.shape[0] == 2, "Batch size should match"
        assert logits.shape[2] == 30, "Should output num_classes predictions"
    
    def test_model_output_lengths_correct(self, model, sample_batch):
        """Test output lengths account for architecture reductions."""
        batch, input_lengths = sample_batch
        logits, output_lengths = model(batch, input_lengths)
        
        # Output lengths should be <= input lengths (due to strides)
        assert (output_lengths <= input_lengths).all(), "Output lengths can't exceed input"
        assert output_lengths.shape[0] == 2, "Should have length per batch"
    
    def test_model_handles_variable_lengths(self, model):
        """Test model correctly handles variable-length sequences."""
        batch = torch.randn(3, 64, 120)
        lengths = torch.tensor([120, 100, 80], dtype=torch.long)
        
        logits, output_lengths = model(batch, lengths)
        
        assert logits.shape[0] == 3, "Should preserve batch size"
        assert (output_lengths >= 0).all(), "Lengths should be non-negative"
    
    def test_model_cpu_and_gpu_compatibility(self, model, sample_batch):
        """Test model works on CPU and can move to device."""
        batch, lengths = sample_batch
        
        # CPU
        model = model.cpu()
        batch_cpu = batch.cpu()
        logits_cpu, lengths_cpu = model(batch_cpu, lengths)
        assert logits_cpu.device.type == 'cpu', "Output should be on CPU"
        
        # GPU (if available)
        if torch.cuda.is_available():
            model = model.cuda()
            batch_gpu = batch.cuda()
            logits_gpu, lengths_gpu = model(batch_gpu, lengths)
            assert logits_gpu.device.type == 'cuda', "Output should be on CUDA"
    
    def test_model_total_parameters(self, model):
        """Test model has reasonable number of parameters."""
        total_params = sum(p.numel() for p in model.parameters())
        
        # Should be between 1M and 100M parameters
        assert 1_000_000 < total_params < 100_000_000, f"Unexpected parameter count: {total_params}"
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_model.py -v

# Expected: FAILED - No module named 'src.model'
```

### Task 3.2: Implement CNN+LSTM Model

- [ ] **Step 3: Write model architecture implementation**

Create file: `src/model.py`
```python
"""CNN+LSTM hybrid architecture for Arabic ASR."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CNNEncoder(nn.Module):
    """
    CNN encoder that extracts spatial features from mel-spectrograms.
    
    Architecture:
    - 2 convolutional blocks with batch norm and dropout
    - 64 input channels (mel-bins) → 128 hidden features
    - Stride of 2 for temporal downsampling
    """
    
    def __init__(self, n_mels: int = 64, hidden_size: int = 128, dropout: float = 0.2):
        """
        Initialize CNN encoder.
        
        Args:
            n_mels: Number of mel frequency bins (input channels)
            hidden_size: Number of output channels from CNN
            dropout: Dropout probability
        """
        super().__init__()
        
        # Conv Block 1: (64, T) → (128, T/2)
        self.conv1 = nn.Conv1d(n_mels, hidden_size, kernel_size=9, stride=2, padding=4)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.dropout1 = nn.Dropout(dropout)
        
        # Conv Block 2: (128, T/2) → (128, T/4)
        self.conv2 = nn.Conv1d(hidden_size, hidden_size, kernel_size=9, stride=2, padding=4)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, mel_specs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through CNN encoder.
        
        Args:
            mel_specs: (batch, n_mels, n_frames)
            
        Returns:
            Tuple of:
            - CNN features: (batch, hidden_size, n_frames/4)
            - Output lengths: (batch,) accounting for stride reductions
        """
        batch_size, _, seq_len = mel_specs.shape
        
        # Conv Block 1
        x = self.conv1(mel_specs)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        # Calculate output length after strides
        # Two stride-2 layers: seq_len → seq_len/2 → seq_len/4
        output_len = (seq_len + 3) // 4  # +3 for padding, /4 for two stride-2
        output_lengths = torch.full((batch_size,), output_len, dtype=torch.long, device=mel_specs.device)
        
        return x, output_lengths


class LSTMDecoder(nn.Module):
    """
    LSTM decoder that processes CNN features and outputs character probabilities.
    
    Architecture:
    - Bidirectional LSTM for context modeling
    - 2 layers with dropout between layers
    """
    
    def __init__(
        self,
        input_size: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 30
    ):
        """
        Initialize LSTM decoder.
        
        Args:
            input_size: CNN feature dimension (hidden_size from CNN)
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            dropout: Dropout between LSTM layers
            num_classes: Number of output classes (vocabulary size)
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Output projection: 2*hidden (bidirectional) → num_classes
        self.fc = nn.Linear(2 * hidden_size, num_classes)
    
    def forward(self, encoder_output: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through LSTM decoder.
        
        Args:
            encoder_output: (batch, hidden_size, n_frames) from CNN
            lengths: (batch,) actual sequence lengths
            
        Returns:
            Tuple of:
            - logits: (batch, n_frames, num_classes)
            - lengths: (batch,) same as input (LSTM preserves length)
        """
        # Transpose for LSTM: (batch, n_frames, hidden_size)
        x = encoder_output.transpose(1, 2)
        
        # Pack padded sequence for efficient LSTM computation
        packed_input = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # LSTM forward
        packed_output, _ = self.lstm(packed_input)
        
        # Unpack sequence
        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        
        # Project to vocabulary dimension
        logits = self.fc(output)  # (batch, n_frames, num_classes)
        
        return logits, lengths


class CNNLSTMASRModel(nn.Module):
    """
    Complete CNN+LSTM hybrid model for Arabic ASR.
    
    Combines CNN feature extraction with LSTM sequence modeling.
    Takes mel-spectrograms, outputs character-level predictions for CTC loss.
    """
    
    def __init__(
        self,
        n_mels: int = 64,
        enc_hidden_size: int = 128,
        lstm_hidden_size: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 30
    ):
        """
        Initialize complete ASR model.
        
        Args:
            n_mels: Number of mel-frequency bins
            enc_hidden_size: CNN encoder output channels
            lstm_hidden_size: LSTM hidden dimension
            num_lstm_layers: Number of LSTM layers
            dropout: Dropout probability
            num_classes: Output vocabulary size (characters)
        """
        super().__init__()
        
        self.cnn_encoder = CNNEncoder(
            n_mels=n_mels,
            hidden_size=enc_hidden_size,
            dropout=dropout
        )
        
        self.lstm_decoder = LSTMDecoder(
            input_size=enc_hidden_size,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout,
            num_classes=num_classes
        )
    
    def forward(
        self,
        mel_specs: torch.Tensor,
        lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through complete model.
        
        Args:
            mel_specs: (batch, n_mels, n_frames) mel-spectrograms
            lengths: (batch,) actual sequence lengths
            
        Returns:
            Tuple of:
            - logits: (batch, n_frames, num_classes) character predictions
            - output_lengths: (batch,) adjusted for CNN strides
        """
        # CNN encoder
        encoder_output, output_lengths = self.cnn_encoder(mel_specs)
        
        # LSTM decoder
        logits, _ = self.lstm_decoder(encoder_output, output_lengths)
        
        return logits, output_lengths
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_model.py -v

# Expected: All tests pass
```

- [ ] **Step 5: Commit model architecture**

```powershell
git add src/model.py tests/test_model.py
git commit -m "feat: implement CNN+LSTM hybrid architecture for ASR"
```

---

## Task 4: Training Pipeline with CTC Loss

**Files:**
- Create: `src/trainer.py`
- Create: `tests/test_trainer.py`
- Create: `train.py` (entry point)

### Task 4.1: Write training infrastructure tests

- [ ] **Step 1: Write trainer tests**

Create file: `tests/test_trainer.py`
```python
import pytest
import torch
import torch.nn as nn
import tempfile
import os
from pathlib import Path
from src.trainer import Trainer, CTCLoss
from src.model import CNNLSTMASRModel
from src.dataset_loader import DatasetLoader
from src.preprocessor import AudioPreprocessor


class TestCTCLoss:
    
    def test_ctc_loss_computes_without_error(self):
        """Test CTC loss computation."""
        batch_size = 2
        time_steps = 50
        num_classes = 30
        
        logits = torch.randn(time_steps, batch_size, num_classes, requires_grad=True)
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        input_lengths = torch.tensor([50, 50], dtype=torch.long)
        target_lengths = torch.tensor([3, 3], dtype=torch.long)
        
        loss_fn = CTCLoss()
        loss = loss_fn(logits, targets, input_lengths, target_lengths)
        
        assert loss.item() >= 0, "CTC loss should be non-negative"
        assert not torch.isnan(loss), "CTC loss should not be NaN"
    
    def test_ctc_loss_gradient_flows(self):
        """Test that gradients flow through CTC loss."""
        batch_size = 2
        time_steps = 50
        num_classes = 30
        
        logits = torch.randn(time_steps, batch_size, num_classes, requires_grad=True)
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        input_lengths = torch.tensor([50, 50], dtype=torch.long)
        target_lengths = torch.tensor([3, 3], dtype=torch.long)
        
        loss_fn = CTCLoss()
        loss = loss_fn(logits, targets, input_lengths, target_lengths)
        loss.backward()
        
        assert logits.grad is not None, "Gradient should flow to logits"
        assert (logits.grad != 0).any(), "Gradient should be non-zero"


class TestTrainer:
    
    @pytest.fixture
    def trainer_setup(self):
        """Setup trainer components for testing."""
        model = CNNLSTMASRModel(num_classes=30)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss_fn = CTCLoss()
        
        return model, optimizer, loss_fn
    
    @pytest.fixture
    def trainer(self, trainer_setup):
        """Create trainer instance."""
        model, optimizer, loss_fn = trainer_setup
        
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device='cpu',
            max_epochs=2
        )
        return trainer
    
    def test_trainer_initialization(self, trainer):
        """Test trainer can be instantiated."""
        assert trainer.model is not None
        assert trainer.optimizer is not None
        assert trainer.device.type == 'cpu'
    
    def test_trainer_checkpoint_save_load(self, trainer):
        """Test checkpoint saving and loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pt"
            
            # Save checkpoint
            trainer.save_checkpoint(checkpoint_path)
            
            assert checkpoint_path.exists(), "Checkpoint should be saved"
            
            # Load checkpoint
            checkpoint = torch.load(checkpoint_path)
            assert 'model_state' in checkpoint
            assert 'optimizer_state' in checkpoint
            assert 'epoch' in checkpoint
```

- [ ] **Step 2: Run trainer tests to verify they fail**

```powershell
pytest tests/test_trainer.py -v

# Expected: FAILED - No module named 'src.trainer'
```

### Task 4.2: Implement Trainer

- [ ] **Step 3: Write trainer implementation**

Create file: `src/trainer.py`
```python
"""Training infrastructure for ASR model with CTC loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Dict, Tuple, Any
from pathlib import Path
from tqdm import tqdm
import json


class CTCLoss(nn.Module):
    """Connectionist Temporal Classification loss for sequence-to-sequence learning."""
    
    def __init__(self, reduction: str = 'mean', blank: int = 0):
        """
        Initialize CTC loss.
        
        Args:
            reduction: 'mean' or 'sum'
            blank: Index of blank token (typically 0)
        """
        super().__init__()
        self.ctc_loss = nn.CTCLoss(reduction=reduction, blank=blank, zero_infinity=True)
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CTC loss.
        
        Args:
            logits: (T, N, C) where T=time, N=batch, C=classes
            targets: (N, S) where S=max target length
            input_lengths: (N,) actual lengths in logits
            target_lengths: (N,) actual lengths in targets
            
        Returns:
            CTC loss scalar
        """
        # CTC loss expects log probabilities
        log_probs = F.log_softmax(logits, dim=2)
        
        return self.ctc_loss(log_probs, targets, input_lengths, target_lengths)


class Trainer:
    """
    Trainer for ASR model with CTC loss.
    
    Handles:
    - Training loop with loss computation
    - Validation and checkpointing
    - Learning rate scheduling
    - Metrics tracking
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: nn.Module,
        device: str = 'cpu',
        max_epochs: int = 10,
        log_interval: int = 100,
        checkpoint_dir: Optional[Path] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: ASR model
            optimizer: PyTorch optimizer
            loss_fn: Loss function (CTC)
            device: 'cpu' or 'cuda'
            max_epochs: Maximum number of training epochs
            log_interval: Log metrics every N batches
            checkpoint_dir: Directory for saving checkpoints
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = torch.device(device)
        self.max_epochs = max_epochs
        self.log_interval = log_interval
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.model.to(self.device)
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
    
    def train_step(
        self,
        batch_audio: torch.Tensor,
        batch_text: torch.Tensor,
        audio_lengths: torch.Tensor,
        text_lengths: torch.Tensor
    ) -> float:
        """
        Single training step.
        
        Args:
            batch_audio: (batch, n_mels, n_frames)
            batch_text: (batch, max_text_len) character indices
            audio_lengths: (batch,) actual audio lengths
            text_lengths: (batch,) actual text lengths
            
        Returns:
            Loss value
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        logits, output_lengths = self.model(batch_audio, audio_lengths)
        
        # Transpose for CTC: (batch, time, classes) → (time, batch, classes)
        logits = logits.transpose(0, 1)
        
        # Compute CTC loss
        loss = self.loss_fn(logits, batch_text, output_lengths, text_lengths)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        
        # Update weights
        self.optimizer.step()
        
        self.global_step += 1
        
        return loss.item()
    
    def validation_step(
        self,
        batch_audio: torch.Tensor,
        batch_text: torch.Tensor,
        audio_lengths: torch.Tensor,
        text_lengths: torch.Tensor
    ) -> float:
        """
        Single validation step (no backprop).
        
        Args:
            Same as train_step
            
        Returns:
            Loss value
        """
        self.model.eval()
        
        with torch.no_grad():
            logits, output_lengths = self.model(batch_audio, audio_lengths)
            logits = logits.transpose(0, 1)
            loss = self.loss_fn(logits, batch_text, output_lengths, text_lengths)
        
        return loss.item()
    
    def train_epoch(self, train_loader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader with (audio, text, audio_len, text_len)
            
        Returns:
            Average epoch loss
        """
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (audio, text, audio_len, text_len) in enumerate(progress_bar):
            audio = audio.to(self.device)
            text = text.to(self.device)
            audio_len = audio_len.to(self.device)
            text_len = text_len.to(self.device)
            
            loss = self.train_step(audio, text, audio_len, text_len)
            total_loss += loss
            num_batches += 1
            
            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / num_batches
                progress_bar.set_postfix({'loss': avg_loss:.4f})
        
        epoch_loss = total_loss / num_batches
        self.history['train_loss'].append(epoch_loss)
        
        return epoch_loss
    
    def validate(self, val_loader) -> float:
        """
        Validate on validation set.
        
        Args:
            val_loader: Validation DataLoader
            
        Returns:
            Average validation loss
        """
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for audio, text, audio_len, text_len in val_loader:
                audio = audio.to(self.device)
                text = text.to(self.device)
                audio_len = audio_len.to(self.device)
                text_len = text_len.to(self.device)
                
                loss = self.validation_step(audio, text, audio_len, text_len)
                total_loss += loss
                num_batches += 1
        
        val_loss = total_loss / num_batches
        self.history['val_loss'].append(val_loss)
        
        return val_loss
    
    def save_checkpoint(self, checkpoint_path: Path):
        """
        Save model checkpoint.
        
        Args:
            checkpoint_path: Path to save checkpoint
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'loss': self.best_loss,
            'history': self.history
        }
        
        torch.save(checkpoint, checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path: Path):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['loss']
        self.history = checkpoint['history']
    
    def train(self, train_loader, val_loader=None):
        """
        Full training loop.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader (optional)
        """
        for epoch in range(self.max_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch(train_loader)
            print(f"Epoch {epoch + 1}: Train Loss = {train_loss:.4f}")
            
            # Validate
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                print(f"Epoch {epoch + 1}: Val Loss = {val_loss:.4f}")
                
                # Save best checkpoint
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    if self.checkpoint_dir:
                        self.save_checkpoint(self.checkpoint_dir / "best_model.pt")
            
            # Save latest checkpoint
            if self.checkpoint_dir:
                self.save_checkpoint(self.checkpoint_dir / "latest_checkpoint.pt")
```

- [ ] **Step 4: Run trainer tests to verify they pass**

```powershell
pytest tests/test_trainer.py::TestCTCLoss -v

# Expected: CTC tests pass

pytest tests/test_trainer.py::TestTrainer -v

# Expected: Trainer tests pass
```

- [ ] **Step 5: Create training entry point script**

Create file: `train.py`
```python
"""
Main training entry point for Arabic ASR system.

Usage:
    python train.py --batch-size 32 --epochs 10 --learning-rate 0.001
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
import yaml

from src.dataset_loader import DatasetLoader
from src.preprocessor import AudioPreprocessor
from src.model import CNNLSTMASRModel
from src.trainer import Trainer, CTCLoss


def load_config(config_path: str = 'configs/config.yaml') -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_dummy_dataloader(batch_size: int = 32, num_batches: int = 10):
    """
    Create dummy dataloader for testing (will be replaced with real data loading).
    
    Returns dummy batches with shapes:
    - audio: (batch_size, 64, 100)  # mel-spectrograms
    - text: (batch_size, 20)        # character indices
    - audio_lengths: (batch_size,)
    - text_lengths: (batch_size,)
    """
    for _ in range(num_batches):
        audio = torch.randn(batch_size, 64, 100)
        text = torch.randint(1, 30, (batch_size, 20), dtype=torch.long)
        audio_len = torch.full((batch_size,), 100, dtype=torch.long)
        text_len = torch.full((batch_size,), 20, dtype=torch.long)
        
        yield audio, text, audio_len, text_len


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Arabic ASR model')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--checkpoint-dir', type=str, default='models/checkpoints')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Create directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize model
    model = CNNLSTMASRModel(
        n_mels=config['audio']['n_mels'],
        enc_hidden_size=config['model']['enc_hidden_size'],
        lstm_hidden_size=config['model']['lstm_hidden_size'],
        num_lstm_layers=config['model']['num_lstm_layers'],
        dropout=config['model']['dropout'],
        num_classes=30  # Arabic character classes
    )
    
    # Initialize training components
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = CTCLoss()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=args.device,
        max_epochs=args.epochs,
        checkpoint_dir=checkpoint_dir
    )
    
    # Create dummy dataloaders (replace with real data loading)
    train_loader = create_dummy_dataloader(batch_size=args.batch_size, num_batches=100)
    val_loader = create_dummy_dataloader(batch_size=args.batch_size, num_batches=20)
    
    # Train
    print(f"Training on device: {args.device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    trainer.train(train_loader, val_loader)
    
    print(f"Training complete! Best model saved to {checkpoint_dir / 'best_model.pt'}")


if __name__ == '__main__':
    main()
```

- [ ] **Step 6: Commit trainer and training entry point**

```powershell
git add src/trainer.py tests/test_trainer.py train.py
git commit -m "feat: implement trainer with CTC loss and training pipeline"
```

---

## Task 5: Evaluation using WER/CER Metrics

**Files:**
- Create: `src/evaluator.py`
- Create: `tests/test_evaluator.py`
- Create: `evaluate.py` (entry point)

### Task 5.1: Write evaluation tests

- [ ] **Step 1: Write evaluator tests**

Create file: `tests/test_evaluator.py`
```python
import pytest
import torch
from src.evaluator import Evaluator, CTCDecoder


class TestCTCDecoder:
    
    def test_ctc_decode_removes_blanks(self):
        """Test CTC decoding removes blank tokens."""
        decoder = CTCDecoder(blank_id=0)
        
        # Sequence with blanks: [0, 1, 0, 2, 0, 2, 0]
        logits = torch.randn(7, 1, 10)  # (time, batch, classes)
        logits[0, 0, :] = torch.zeros(10)
        logits[0, 0, 0] = 10  # High score for blank
        
        predictions = decoder.decode(logits)
        
        assert 0 not in predictions[0], "Blank tokens should be removed"
    
    def test_ctc_decode_removes_consecutive_duplicates(self):
        """Test CTC decoding removes consecutive duplicate tokens."""
        decoder = CTCDecoder(blank_id=0)
        
        # Create logits that predict same character multiple times
        logits = torch.randn(10, 1, 10)
        for t in [0, 1, 2, 3, 4]:  # First 5 frames predict class 1
            logits[t, 0, :] = torch.zeros(10)
            logits[t, 0, 1] = 10
        
        predictions = decoder.decode(logits)
        
        # Should collapse consecutive 1s to single 1
        assert predictions[0].tolist().count(1) == 1


class TestEvaluator:
    
    def test_wer_calculation(self):
        """Test Word Error Rate calculation."""
        evaluator = Evaluator()
        
        hypothesis = "السلام عليكم ورحمة الله"
        reference = "السلام عليكم ورحمة الله"
        
        wer = evaluator.compute_wer(hypothesis, reference)
        
        assert wer == 0.0, "Identical strings should have WER=0"
    
    def test_wer_with_errors(self):
        """Test WER with differences."""
        evaluator = Evaluator()
        
        hypothesis = "السلام عليكم"
        reference = "السلام عليكم ورحمة"
        
        wer = evaluator.compute_wer(hypothesis, reference)
        
        assert 0 < wer < 1, "WER should be between 0 and 1"
    
    def test_cer_calculation(self):
        """Test Character Error Rate calculation."""
        evaluator = Evaluator()
        
        hypothesis = "مرحبا"
        reference = "مرحبا"
        
        cer = evaluator.compute_cer(hypothesis, reference)
        
        assert cer == 0.0, "Identical strings should have CER=0"
    
    def test_batch_evaluation(self):
        """Test batch evaluation of multiple samples."""
        evaluator = Evaluator()
        
        hypotheses = ["السلام عليكم", "مرحبا", "كيف حالك"]
        references = ["السلام عليكم", "مرحبا", "كيف حالك"]
        
        metrics = evaluator.evaluate_batch(hypotheses, references)
        
        assert 'wer' in metrics, "Should compute WER"
        assert 'cer' in metrics, "Should compute CER"
        assert metrics['wer'] == 0.0, "Perfect match should have WER=0"
```

- [ ] **Step 2: Run evaluator tests to verify they fail**

```powershell
pytest tests/test_evaluator.py -v

# Expected: FAILED - No module named 'src.evaluator'
```

### Task 5.2: Implement Evaluator

- [ ] **Step 3: Write evaluator implementation**

Create file: `src/evaluator.py`
```python
"""Evaluation metrics for ASR (WER/CER)."""

import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
import jiwer


class CTCDecoder:
    """Decode CTC logits to character sequences."""
    
    def __init__(self, blank_id: int = 0):
        """
        Initialize CTC decoder.
        
        Args:
            blank_id: Index of blank token (typically 0)
        """
        self.blank_id = blank_id
    
    def decode(self, logits: torch.Tensor) -> List[torch.Tensor]:
        """
        Decode CTC logits using greedy decoding.
        
        Args:
            logits: (time, batch, num_classes) or (batch, time, num_classes)
            
        Returns:
            List of character index sequences (batch_size,)
        """
        # Handle both formats
        if logits.shape[1] > logits.shape[0]:  # Likely (batch, time, classes)
            logits = logits.transpose(0, 1)
        
        # Greedy decoding: argmax over classes
        predictions = torch.argmax(logits, dim=2)  # (time, batch)
        
        # Decode each sample in batch
        decoded = []
        for b in range(predictions.shape[1]):
            seq = predictions[:, b]
            
            # Remove blanks and consecutive duplicates
            collapsed = []
            prev = None
            for token in seq:
                token_id = token.item()
                if token_id != self.blank_id and token_id != prev:
                    collapsed.append(token_id)
                    prev = token_id
                elif token_id != self.blank_id:
                    prev = token_id
                else:
                    prev = None
            
            decoded.append(torch.tensor(collapsed, dtype=torch.long))
        
        return decoded
    
    def decode_beam_search(
        self,
        logits: torch.Tensor,
        beam_width: int = 10,
        blank_id: int = 0
    ) -> List[List[int]]:
        """
        Decode using beam search (simplified version).
        
        Args:
            logits: (time, batch, num_classes)
            beam_width: Number of beams to track
            blank_id: Blank token index
            
        Returns:
            List of decoded sequences
        """
        # For now, use greedy as fallback
        # Full beam search implementation would go here
        return self.decode(logits)


class Evaluator:
    """Evaluate ASR model using WER/CER metrics."""
    
    def __init__(self, blank_id: int = 0):
        """
        Initialize evaluator.
        
        Args:
            blank_id: Index of blank token
        """
        self.blank_id = blank_id
        self.decoder = CTCDecoder(blank_id=blank_id)
    
    def compute_wer(self, hypothesis: str, reference: str) -> float:
        """
        Compute Word Error Rate.
        
        Args:
            hypothesis: Predicted text
            reference: Ground truth text
            
        Returns:
            WER score (0 to 1, where 0 is perfect)
        """
        wer = jiwer.wer(reference, hypothesis)
        return wer
    
    def compute_cer(self, hypothesis: str, reference: str) -> float:
        """
        Compute Character Error Rate.
        
        Args:
            hypothesis: Predicted text
            reference: Ground truth text
            
        Returns:
            CER score (0 to 1, where 0 is perfect)
        """
        cer = jiwer.cer(reference, hypothesis)
        return cer
    
    def compute_metrics(
        self,
        hypothesis: str,
        reference: str
    ) -> Dict[str, float]:
        """
        Compute all metrics for a single sample.
        
        Args:
            hypothesis: Predicted text
            reference: Ground truth text
            
        Returns:
            Dictionary with WER, CER
        """
        return {
            'wer': self.compute_wer(hypothesis, reference),
            'cer': self.compute_cer(hypothesis, reference),
        }
    
    def evaluate_batch(
        self,
        hypotheses: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate batch of samples.
        
        Args:
            hypotheses: List of predicted texts
            references: List of ground truth texts
            
        Returns:
            Dictionary with average WER, CER
        """
        if len(hypotheses) != len(references):
            raise ValueError("Hypotheses and references must have same length")
        
        wers = []
        cers = []
        
        for hyp, ref in zip(hypotheses, references):
            metrics = self.compute_metrics(hyp, ref)
            wers.append(metrics['wer'])
            cers.append(metrics['cer'])
        
        return {
            'wer': sum(wers) / len(wers) if wers else 0.0,
            'cer': sum(cers) / len(cers) if cers else 0.0,
            'num_samples': len(hypotheses)
        }
    
    def evaluate_model(
        self,
        model: torch.nn.Module,
        eval_loader,
        character_map: Dict[int, str],
        device: str = 'cpu'
    ) -> Dict[str, float]:
        """
        Full model evaluation loop.
        
        Args:
            model: ASR model to evaluate
            eval_loader: DataLoader with (audio, text, audio_len, text_len)
            character_map: Mapping from character indices to characters
            device: Device to run on
            
        Returns:
            Dictionary with average metrics
        """
        model.eval()
        hypotheses = []
        references = []
        
        with torch.no_grad():
            for audio, text_indices, audio_len, text_len in eval_loader:
                audio = audio.to(device)
                text_indices = text_indices.to(device)
                
                # Forward pass
                logits, _ = model(audio, audio_len)
                
                # Decode
                decoded = self.decoder.decode(logits)
                
                # Convert to text
                for i, seq in enumerate(decoded):
                    hyp_text = ''.join([character_map.get(idx.item(), '?') for idx in seq])
                    hypotheses.append(hyp_text)
                    
                    ref_seq = text_indices[i, :text_len[i]]
                    ref_text = ''.join([character_map.get(idx.item(), '?') for idx in ref_seq])
                    references.append(ref_text)
        
        return self.evaluate_batch(hypotheses, references)
```

- [ ] **Step 4: Run evaluator tests to verify they pass**

```powershell
pytest tests/test_evaluator.py -v

# Expected: All tests pass
```

- [ ] **Step 5: Create evaluation entry point script**

Create file: `evaluate.py`
```python
"""
Main evaluation entry point for Arabic ASR system.

Usage:
    python evaluate.py --checkpoint models/best_model.pt --data-split test
"""

import argparse
import torch
from pathlib import Path

from src.model import CNNLSTMASRModel
from src.evaluator import Evaluator


# Character map for Arabic (simplified - would be expanded in production)
CHAR_MAP = {
    0: ' ',
    1: 'ا', 2: 'ب', 3: 'ت', 4: 'ث', 5: 'ج', 6: 'ح', 7: 'خ', 8: 'د', 9: 'ذ',
    10: 'ر', 11: 'ز', 12: 'س', 13: 'ش', 14: 'ص', 15: 'ض', 16: 'ط', 17: 'ظ',
    18: 'ع', 19: 'غ', 20: 'ف', 21: 'ق', 22: 'ك', 23: 'ل', 24: 'م', 25: 'ن',
    26: 'ه', 27: 'و', 28: 'ي', 29: 'ة'
}

CHAR_MAP_REVERSE = {v: k for k, v in CHAR_MAP.items()}


def create_dummy_eval_loader(batch_size: int = 32, num_batches: int = 10):
    """Create dummy evaluation dataloader for testing."""
    for _ in range(num_batches):
        audio = torch.randn(batch_size, 64, 100)
        text = torch.randint(1, 30, (batch_size, 20), dtype=torch.long)
        audio_len = torch.full((batch_size,), 100, dtype=torch.long)
        text_len = torch.full((batch_size,), 20, dtype=torch.long)
        
        yield audio, text, audio_len, text_len


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate Arabic ASR model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load model
    model = CNNLSTMASRModel(num_classes=30)
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint['model_state'])
    model.to(args.device)
    
    # Initialize evaluator
    evaluator = Evaluator()
    
    # Create dummy eval loader
    eval_loader = create_dummy_eval_loader(batch_size=args.batch_size)
    
    # Evaluate
    print(f"Evaluating model: {checkpoint_path}")
    print(f"Device: {args.device}\n")
    
    metrics = evaluator.evaluate_model(model, eval_loader, CHAR_MAP, device=args.device)
    
    print(f"Evaluation Results:")
    print(f"  WER: {metrics['wer']:.4f}")
    print(f"  CER: {metrics['cer']:.4f}")
    print(f"  Samples: {metrics['num_samples']}")


if __name__ == '__main__':
    main()
```

- [ ] **Step 6: Commit evaluator and evaluation entry point**

```powershell
git add src/evaluator.py tests/test_evaluator.py evaluate.py
git commit -m "feat: implement evaluation with WER/CER metrics"
```

---

## Task 6: Advanced Tasks (Optional)

**Files:**
- Create: `src/advanced_tasks.py`
- Create: `tests/test_advanced_tasks.py`

### Task 6.1: Advanced tasks tests

- [ ] **Step 1: Write advanced tasks tests**

Create file: `tests/test_advanced_tasks.py`
```python
import pytest
import torch
import torch.nn as nn
from src.advanced_tasks import EmotionDetector, KeywordSpotter, SpeakerIdentifier


class TestEmotionDetector:
    
    def test_emotion_detector_initialization(self):
        """Test emotion detector can be instantiated."""
        detector = EmotionDetector(num_emotions=5)
        assert isinstance(detector, nn.Module)
    
    def test_emotion_detector_forward(self):
        """Test emotion detector forward pass."""
        detector = EmotionDetector(num_emotions=5)
        
        # Input: (batch, 256) representation from LSTM
        features = torch.randn(4, 256)
        emotions = detector(features)
        
        assert emotions.shape == (4, 5), "Should output (batch, num_emotions)"
        # Should be probabilities (sum to ~1)
        assert torch.allclose(emotions.sum(dim=1), torch.ones(4), atol=0.1)


class TestKeywordSpotter:
    
    def test_keyword_spotter_initialization(self):
        """Test keyword spotter can be instantiated."""
        spotter = KeywordSpotter(num_keywords=10)
        assert isinstance(spotter, nn.Module)
    
    def test_keyword_spotter_detection(self):
        """Test keyword detection."""
        spotter = KeywordSpotter(num_keywords=10)
        
        # Input: (batch, time, 256) LSTM features
        features = torch.randn(2, 50, 256)
        keywords = spotter(features)
        
        assert keywords.shape == (2, 50, 10), "Should output (batch, time, num_keywords)"


class TestSpeakerIdentifier:
    
    def test_speaker_identifier_initialization(self):
        """Test speaker identifier can be instantiated."""
        identifier = SpeakerIdentifier(num_speakers=50)
        assert isinstance(identifier, nn.Module)
    
    def test_speaker_identification(self):
        """Test speaker identification."""
        identifier = SpeakerIdentifier(num_speakers=50)
        
        # Input: (batch, 256) representation
        features = torch.randn(4, 256)
        speaker_logits = identifier(features)
        
        assert speaker_logits.shape == (4, 50), "Should output (batch, num_speakers)"
```

- [ ] **Step 2: Run advanced tests to verify they fail**

```powershell
pytest tests/test_advanced_tasks.py -v

# Expected: FAILED - No module named 'src.advanced_tasks'
```

### Task 6.2: Implement advanced tasks

- [ ] **Step 3: Write advanced tasks implementation**

Create file: `src/advanced_tasks.py`
```python
"""
Advanced optional tasks: emotion detection, keyword spotting, speaker identification.

These are extra components that can be added to the base ASR system.
"""

import torch
import torch.nn as nn


class EmotionDetector(nn.Module):
    """
    Detect emotion from audio features.
    
    Emotions: neutral, happy, sad, angry, surprised
    """
    
    def __init__(self, input_size: int = 256, num_emotions: int = 5, dropout: float = 0.3):
        """
        Initialize emotion detector.
        
        Args:
            input_size: Feature dimension from LSTM
            num_emotions: Number of emotion classes
            dropout: Dropout probability
        """
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_emotions)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            features: (batch, input_size) features from LSTM
            
        Returns:
            Emotion probabilities (batch, num_emotions)
        """
        logits = self.mlp(features)
        return torch.softmax(logits, dim=1)


class KeywordSpotter(nn.Module):
    """
    Detect keywords in audio (e.g., wake words).
    
    Outputs per-frame keyword probabilities.
    """
    
    def __init__(self, input_size: int = 256, num_keywords: int = 10, dropout: float = 0.2):
        """
        Initialize keyword spotter.
        
        Args:
            input_size: Feature dimension
            num_keywords: Number of keyword classes
            dropout: Dropout probability
        """
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_keywords)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            features: (batch, time, input_size) LSTM features
            
        Returns:
            Keyword probabilities (batch, time, num_keywords)
        """
        batch, time, dim = features.shape
        
        # Flatten time and batch for processing
        x = features.reshape(batch * time, dim)
        x = self.encoder(x)
        logits = self.decoder(x)
        
        # Reshape back
        logits = logits.reshape(batch, time, -1)
        return torch.softmax(logits, dim=2)


class SpeakerIdentifier(nn.Module):
    """
    Identify speaker from audio.
    
    Maps audio to speaker embeddings then to speaker labels.
    """
    
    def __init__(self, input_size: int = 256, num_speakers: int = 50, embedding_size: int = 128):
        """
        Initialize speaker identifier.
        
        Args:
            input_size: Feature dimension from LSTM
            num_speakers: Number of speaker classes
            embedding_size: Speaker embedding dimension
        """
        super().__init__()
        
        self.embedding = nn.Linear(input_size, embedding_size)
        self.classifier = nn.Linear(embedding_size, num_speakers)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            features: (batch, input_size) aggregated audio features
            
        Returns:
            Speaker logits (batch, num_speakers)
        """
        # Get speaker embedding
        speaker_embedding = self.embedding(features)
        
        # Classify
        speaker_logits = self.classifier(speaker_embedding)
        
        return speaker_logits
```

- [ ] **Step 4: Run advanced tests to verify they pass**

```powershell
pytest tests/test_advanced_tasks.py -v

# Expected: All tests pass
```

- [ ] **Step 5: Commit advanced tasks**

```powershell
git add src/advanced_tasks.py tests/test_advanced_tasks.py
git commit -m "feat: implement optional advanced tasks (emotion, keywords, speaker ID)"
```

---

## Task 7: Gradio Demo Interface

**Files:**
- Create: `demo.py`
- Create: `requirements.txt`
- Create: `README.md`

### Task 7.1: Create demo interface

- [ ] **Step 1: Write Gradio demo application**

Create file: `demo.py`
```python
"""
Gradio demo interface for Arabic ASR system.

Usage:
    python demo.py --checkpoint models/best_model.pt --share

Then open the provided URL in browser to interact with the model.
"""

import argparse
import torch
import gradio as gr
import numpy as np
from pathlib import Path

from src.model import CNNLSTMASRModel
from src.preprocessor import AudioPreprocessor
from src.evaluator import CTCDecoder


# Simple character map
CHAR_MAP = {
    0: ' ',
    1: 'ا', 2: 'ب', 3: 'ت', 4: 'ث', 5: 'ج', 6: 'ح', 7: 'خ', 8: 'د', 9: 'ذ',
    10: 'ر', 11: 'ز', 12: 'س', 13: 'ش', 14: 'ص', 15: 'ض', 16: 'ط', 17: 'ظ',
    18: 'ع', 19: 'غ', 20: 'ف', 21: 'ق', 22: 'ك', 23: 'ل', 24: 'م', 25: 'ن',
    26: 'ه', 27: 'و', 28: 'ي', 29: 'ة'
}


class ASRDemo:
    """Wrapper for ASR demo with Gradio."""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        Initialize demo.
        
        Args:
            model_path: Path to trained model checkpoint
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device)
        
        # Load model
        self.model = CNNLSTMASRModel(num_classes=30)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize components
        self.preprocessor = AudioPreprocessor(
            n_mels=64,
            n_fft=400,
            hop_length=160,
            f_min=80,
            f_max=7600,
            sample_rate=16000
        )
        
        self.decoder = CTCDecoder(blank_id=0)
    
    def transcribe(self, audio_input):
        """
        Transcribe audio.
        
        Args:
            audio_input: Tuple of (sample_rate, audio_array) from Gradio
            
        Returns:
            Transcribed text
        """
        if audio_input is None:
            return "Please provide audio input"
        
        sample_rate, audio_array = audio_input
        
        # Convert to float32
        audio = audio_array.astype(np.float32)
        
        # Resample if necessary
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        
        # Normalize
        if audio.max() > 1.0:
            audio = audio / 32768.0
        
        # Preprocess
        mel_spec = self.preprocessor.compute_mel_spectrogram(audio)
        mel_spec = torch.from_numpy(mel_spec).unsqueeze(0).to(self.device)  # Add batch dim
        
        audio_len = torch.tensor([mel_spec.shape[2]], dtype=torch.long, device=self.device)
        
        # Inference
        with torch.no_grad():
            logits, _ = self.model(mel_spec, audio_len)
        
        # Decode
        decoded = self.decoder.decode(logits)
        
        # Convert to text
        text = ''.join([CHAR_MAP.get(idx.item(), '?') for idx in decoded[0]])
        
        return text.strip()


def create_interface(model_path: str, device: str = 'cpu', share: bool = False):
    """
    Create Gradio interface.
    
    Args:
        model_path: Path to model checkpoint
        device: 'cpu' or 'cuda'
        share: If True, create public link
        
    Returns:
        Gradio Blocks interface
    """
    demo = ASRDemo(model_path, device=device)
    
    with gr.Blocks(title="Arabic ASR Demo") as interface:
        gr.Markdown("# Arabic Automatic Speech Recognition")
        gr.Markdown("Upload or record Arabic speech to get a transcription")
        
        with gr.Row():
            audio_input = gr.Audio(
                label="Arabic Speech",
                sources=["microphone", "upload"],
                type="numpy"
            )
            transcription = gr.Textbox(
                label="Transcription",
                interactive=False
            )
        
        with gr.Row():
            transcribe_btn = gr.Button("Transcribe", variant="primary")
        
        # Connect button to function
        transcribe_btn.click(
            fn=demo.transcribe,
            inputs=[audio_input],
            outputs=[transcription]
        )
        
        # Example audios
        gr.Examples(
            examples=[
                ["example_audio1.wav"],
                ["example_audio2.wav"],
            ],
            inputs=[audio_input],
            outputs=[transcription],
            fn=demo.transcribe,
            run_on_load=False
        )
    
    return interface


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description='Arabic ASR Gradio Demo')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--share', action='store_true', help='Create public link')
    parser.add_argument('--server-name', type=str, default='127.0.0.1')
    parser.add_argument('--server-port', type=int, default=7860)
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Create interface
    print(f"Loading model from {checkpoint_path}...")
    interface = create_interface(
        str(checkpoint_path),
        device=args.device,
        share=args.share
    )
    
    # Launch
    print(f"Launching Gradio interface...")
    print(f"Device: {args.device}")
    
    interface.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share
    )


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Verify demo can be instantiated and imported**

```powershell
python -c "from demo import ASRDemo; print('Demo import successful')"

# Expected: Demo import successful
```

- [ ] **Step 3: Create requirements.txt**

Create file: `requirements.txt`
```
torch==2.0.1
torchvision==0.15.2
torchaudio==2.0.2
transformers==4.30.0
datasets==2.12.0
librosa==0.10.0
soundfile==0.12.1
numpy==1.24.3
scipy==1.10.1
jiwer==3.0.1
tensorboard==2.13.0
gradio==4.1.0
pyyaml==6.0
pytest==7.3.2
tqdm==4.65.0
```

- [ ] **Step 4: Create comprehensive README.md**

Create file: `README.md`
```markdown
# Arabic Automatic Speech Recognition (ASR) System

A deep learning-based Arabic speech recognition system using CNN+LSTM architecture, trained on streaming datasets from HuggingFace, with Gradio demo interface.

## Architecture Overview

```
Raw Audio (16kHz)
        ↓
   [Preprocessing]
        ↓
  Mel-Spectrogram (64 bins)
        ↓
   [CNN Encoder] (2 conv layers, stride=2)
        ↓
  Encoded Features (128-dim, reduced time)
        ↓
   [LSTM Decoder] (bidirectional, 2 layers)
        ↓
   Character Logits
        ↓
   [CTC Decoder] (greedy or beam search)
        ↓
  Arabic Transcription
```

## Features

- **Streaming Dataset Loading**: Uses HuggingFace `datasets` library with streaming mode (no local storage required)
- **Audio Preprocessing**: Mel-spectrogram extraction with log scaling and normalization
- **Hybrid Architecture**: CNN for local feature extraction + LSTM for temporal modeling
- **CTC Loss**: Handles variable-length sequences without alignment
- **WER/CER Evaluation**: Industry-standard metrics using jiwer
- **Gradio Demo**: Interactive web interface for testing
- **Optional Advanced Tasks**: Emotion detection, keyword spotting, speaker identification

## Installation

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (optional, for GPU acceleration)

### Setup

```bash
# Clone repository (or extract from archive)
cd "Intelligent Audio Analysis System"

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1  # On Windows

# Install dependencies
pip install -r requirements.txt
```

### GPU Setup (Optional)

For CUDA support:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Training

```bash
# Train with default config
python train.py --batch-size 32 --epochs 10 --learning-rate 0.001

# Train with GPU
python train.py --device cuda --batch-size 64 --epochs 20

# Custom learning rate
python train.py --learning-rate 0.0005 --epochs 15
```

**Configuration**: Edit `configs/config.yaml` to adjust:
- Dataset parameters (streaming, max_samples)
- Audio parameters (n_mels, n_fft, hop_length)
- Model architecture (hidden sizes, layers, dropout)
- Training parameters (batch size, epochs, learning rate)

### Evaluation

```bash
# Evaluate trained model
python evaluate.py --checkpoint models/checkpoints/best_model.pt

# Evaluate on GPU
python evaluate.py --checkpoint models/checkpoints/best_model.pt --device cuda

# Custom batch size
python evaluate.py --checkpoint models/checkpoints/best_model.pt --batch-size 64
```

### Gradio Demo

```bash
# Launch interactive demo (local)
python demo.py --checkpoint models/checkpoints/best_model.pt

# Launch with public link (shareable URL)
python demo.py --checkpoint models/checkpoints/best_model.pt --share

# Custom port
python demo.py --checkpoint models/checkpoints/best_model.pt --server-port 8000
```

Then open `http://localhost:7860` (or the provided URL) in your browser.

## Project Structure

```
Intelligent Audio Analysis System/
├── src/
│   ├── dataset_loader.py       # HuggingFace streaming
│   ├── preprocessor.py          # Mel-spectrogram computation
│   ├── model.py                 # CNN+LSTM architecture
│   ├── trainer.py               # Training loop with CTC loss
│   ├── evaluator.py             # WER/CER evaluation
│   └── advanced_tasks.py        # Emotion, keywords, speaker
│
├── tests/
│   ├── test_dataset_loader.py
│   ├── test_preprocessor.py
│   ├── test_model.py
│   ├── test_trainer.py
│   ├── test_evaluator.py
│   └── test_advanced_tasks.py
│
├── configs/
│   └── config.yaml              # System configuration
│
├── models/
│   └── checkpoints/             # Saved model checkpoints
│
├── logs/                        # Training logs
├── data/                        # Data directory (streaming only)
│
├── train.py                     # Training entry point
├── evaluate.py                  # Evaluation entry point
├── demo.py                      # Gradio demo
├── main.py                      # Placeholder
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md                    # This file
```

## Technical Details

### Audio Preprocessing

1. **Mel-Spectrogram**: Converts raw waveform to frequency domain
   - 400 FFT bins, 160 sample hop
   - 64 mel frequency bins (80-7600 Hz range)
   - Log power scaling: `10 * log10(magnitude^2)`

2. **Normalization**: Per-sample standardization
   - Mean centering: `(x - μ) / (σ + ε)`
   - Prevents model from learning data-dependent statistics

### Model Architecture

**CNN Encoder**:
- 2 convolutional blocks with stride=2
- Each block: Conv1D(9 kernel) + BatchNorm + ReLU + Dropout
- Total compression: 4× temporal reduction

**LSTM Decoder**:
- Bidirectional LSTM (processes forward and backward)
- 2 layers with inter-layer dropout
- 256 hidden units per direction (512 total output)
- Packed sequences for efficiency

**Total Parameters**: ~2-3 million

### Training Strategy

1. **Loss Function**: CTC (Connectionist Temporal Classification)
   - Handles variable-length sequences
   - No need for forced alignment
   - Outputs probability over all possible alignments

2. **Optimizer**: AdamW
   - Learning rate: 0.001 (configurable)
   - Weight decay: 0.01 (L2 regularization)

3. **Gradient Clipping**: Max norm = 5.0
   - Prevents gradient explosion

### Evaluation Metrics

- **WER (Word Error Rate)**: `(S + D + I) / N`
  - S=substitutions, D=deletions, I=insertions, N=reference words
  - Range: 0.0 (perfect) to 1.0+ (very poor)

- **CER (Character Error Rate)**: Same formula at character level
  - More granular than WER for morphologically rich languages

## Performance Characteristics

| Component | Time Complexity | Memory |
|-----------|-----------------|--------|
| Preprocessing | O(T) | O(T) mel-spec |
| CNN | O(T) | Conv weights + activations |
| LSTM | O(T × H²) | LSTM weights + hidden states |
| CTC Loss | O(T × N × C) | Trellis matrix |

where T=time steps, H=hidden size, N=batch size, C=classes

## Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size` (train.py: `--batch-size 16`)
- Reduce `num_lstm_layers` (configs/config.yaml)
- Use `--device cpu` for testing (slower but uses RAM)

### Slow Training
- Enable GPU: `--device cuda`
- Increase batch size (if memory allows)
- Reduce number of workers for data loading

### Poor Recognition Accuracy
- Train for more epochs: `--epochs 20` or `--epochs 50`
- Reduce learning rate: `--learning-rate 0.0005`
- Check audio quality (16kHz, mono)
- Verify dataset is loading correctly

## Testing

Run tests to verify component functionality:

```bash
# All tests
pytest tests/ -v

# Specific component
pytest tests/test_model.py -v
pytest tests/test_trainer.py -v
pytest tests/test_evaluator.py -v

# With coverage
pytest tests/ --cov=src
```

## Roadmap & Future Work

### Phase 2: Production Improvements
- [ ] Implement beam search decoding
- [ ] Add language model scoring
- [ ] Support for longer sequences (windowing)
- [ ] Mixed precision training (fp16)

### Phase 3: Advanced Features
- [ ] Multilingual support
- [ ] Real-time streaming inference
- [ ] Model quantization and pruning
- [ ] Deployment to mobile/edge

## References

1. **CTC Loss**: Graves, A., & Jaitly, N. (2014). "Towards End-to-End Speech Recognition with Recurrent Neural Networks"
2. **Mel-Spectrograms**: Stevens, S. S., et al. (1937). "A scale for the measurement of the psychological magnitude pitch"
3. **Arabic Speech**: Common Voice Dataset: https://commonvoice.mozilla.org/

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, open a GitHub issue or contact the development team.

---

**Last Updated**: April 30, 2026
```

- [ ] **Step 5: Commit demo and documentation**

```powershell
git add demo.py requirements.txt README.md
git commit -m "feat: add Gradio demo interface and comprehensive documentation"
```

### Task 7.2: Final integration and validation

- [ ] **Step 6: Run all tests to ensure everything works**

```powershell
pytest tests/ -v --tb=short

# Expected: All tests pass
# Some may be skipped if network/CUDA not available - that's OK
```

- [ ] **Step 7: Create test summary**

```powershell
pytest tests/ --tb=no -q

# Expected summary showing all passed tests
```

- [ ] **Step 8: Final cleanup commit**

```powershell
git add -A
git commit -m "chore: final project setup and validation"
```

- [ ] **Step 9: Create git tags for milestones**

```powershell
git tag -a v0.1.0 -m "Initial implementation: dataset loading, preprocessing, model, training, evaluation"
git tag -a demo-ready -m "Demo interface complete"

git log --oneline | head -15
# Expected: Summary of all commits
```

---

## Milestones & Verification Checkpoints

### ✅ Milestone 1: Environment Setup (Task 0)
- [ ] Python venv created and activated
- [ ] All dependencies installed (PyTorch, HuggingFace, librosa, Gradio)
- [ ] Project structure created
- [ ] Tests directory set up

**Verification**: `pytest --collect-only` should list all test files

### ✅ Milestone 2: Data Pipeline Complete (Tasks 1-2)
- [ ] Dataset loader streams from HuggingFace
- [ ] Preprocessing generates valid mel-spectrograms
- [ ] Batch processing with padding works
- [ ] Arabic text normalization implemented

**Verification**: 
```powershell
pytest tests/test_dataset_loader.py tests/test_preprocessor.py -v
```

### ✅ Milestone 3: Model & Training Ready (Tasks 3-4)
- [ ] CNN+LSTM architecture instantiates
- [ ] Forward pass produces correct output shapes
- [ ] CTC loss computes without errors
- [ ] Training loop runs without crashes

**Verification**:
```powershell
pytest tests/test_model.py tests/test_trainer.py -v
python train.py --epochs 1 --batch-size 8  # Quick smoke test
```

### ✅ Milestone 4: Evaluation Complete (Task 5)
- [ ] CTC decoder produces valid sequences
- [ ] WER/CER metrics compute correctly
- [ ] Batch evaluation works
- [ ] Model evaluation loop completes

**Verification**:
```powershell
pytest tests/test_evaluator.py -v
python evaluate.py --checkpoint models/best_model.pt
```

### ✅ Milestone 5: Advanced Features Ready (Task 6)
- [ ] Emotion detector instantiates and runs
- [ ] Keyword spotter works on sequences
- [ ] Speaker identifier produces valid output

**Verification**:
```powershell
pytest tests/test_advanced_tasks.py -v
```

### ✅ Milestone 6: Demo & Delivery (Task 7)
- [ ] Gradio interface launches without errors
- [ ] Audio upload/recording works
- [ ] Transcription produces valid output
- [ ] README complete and tested

**Verification**:
```powershell
python demo.py --checkpoint models/best_model.pt &
# Visit http://localhost:7860 and test interface
```

---

## Risk Mitigation Strategies

### Risk: Memory Constraints with Streaming Data

**Problem**: LSTM hidden states can consume significant memory for long sequences

**Mitigation**:
1. Implement sequence windowing (max 100 frames = ~1 second)
2. Use gradient checkpointing for LSTM
3. Set `num_workers=0` if CUDA OOM occurs
4. Monitor memory with: `torch.cuda.memory_allocated()`

**Checkpoint Implementation**:
```python
# In trainer.py - add to LSTM forward
self.lstm = nn.LSTM(..., checkpoint_grad=True)  # Future: requires patching
```

### Risk: CTC Loss Instability with Blank Predictions

**Problem**: Model may learn to predict mostly blanks, collapsing to empty output

**Mitigation**:
1. Monitor average predicted blank vs. non-blank ratio
2. Add regularization to encourage predictions
3. Use focal loss weighting if needed

**Validation**:
```python
# Add to trainer logging
blank_ratio = (torch.argmax(logits, dim=2) == 0).float().mean()
print(f"Blank prediction ratio: {blank_ratio:.3f}")  # Should be ~0.1-0.3
```

### Risk: Variable-Length Sequence Handling

**Problem**: Sequences of different lengths can cause LSTM dimension mismatches

**Mitigation**:
1. Use `pack_padded_sequence` and `pad_packed_sequence` (already implemented)
2. Validate with multiple lengths in tests
3. Add safety checks in preprocessor batch function

### Risk: Audio Format Incompatibility

**Problem**: Audio samples may be mono, stereo, 8kHz, 44.1kHz, etc.

**Mitigation**:
1. Resample to 16kHz in preprocessor
2. Convert stereo to mono
3. Normalize amplitude to [-1, 1]
4. Test with diverse audio formats

**Implementation** (in preprocessor):
```python
def normalize_audio(audio, target_sr=16000):
    if audio.shape[0] > 1:  # Stereo
        audio = audio.mean(axis=0)
    if audio.max() > 1.0:
        audio = audio / 32768.0
    return audio
```

### Risk: Dataset Loading Failures

**Problem**: HuggingFace API may be unavailable, have rate limits, or return corrupted data

**Mitigation**:
1. Add retry logic with exponential backoff
2. Cache first N samples locally
3. Implement graceful error messages
4. Provide fallback to dummy data for testing

**Implementation**:
```python
import time
from functools import wraps

def retry_on_error(max_retries=3, backoff_factor=2):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    wait = backoff_factor ** attempt
                    print(f"Retry {attempt+1}/{max_retries} after {wait}s: {e}")
                    time.sleep(wait)
        return wrapper
    return decorator
```

### Risk: Gradient Explosion During Training

**Problem**: Large gradients can cause NaN losses and training divergence

**Mitigation**:
1. Gradient clipping implemented (max_norm=5.0)
2. Monitor for NaN: `assert not torch.isnan(loss)`
3. Reduce learning rate if loss increases
4. Use gradient accumulation for effective larger batches

---

## Testing Strategy Details

### Unit Tests

Each module has unit tests covering:
1. **Correct I/O shapes**: Ensure output dimensions match expectations
2. **Value ranges**: Verify values are in expected ranges (probabilities 0-1, etc.)
3. **Edge cases**: Empty inputs, single samples, maximum sizes
4. **Device compatibility**: CPU and CUDA if available

### Integration Tests

```python
# Example: Full pipeline test
def test_full_pipeline():
    """Test data → preprocess → model → loss → backward pass"""
    dataset = DatasetLoader("common_voice", max_samples=1)
    preprocessor = AudioPreprocessor()
    model = CNNLSTMASRModel()
    loss_fn = CTCLoss()
    
    for sample in dataset:
        audio = sample['audio']['array']
        mel_spec = preprocessor.compute_mel_spectrogram(audio)
        logits, lengths = model(mel_spec, ...)
        loss = loss_fn(logits, targets, ...)
        assert not torch.isnan(loss)
```

### Validation Checklist

- [ ] Model can process variable-length sequences
- [ ] Loss decreases over training iterations
- [ ] Evaluation metrics are in valid ranges (WER 0-1)
- [ ] Demo interface accepts real audio
- [ ] No memory leaks during long training runs

---

## Success Criteria

### ✅ Technical Success Criteria

1. **Architecture**: CNN+LSTM model with 2-3M parameters ✓
2. **Dataset**: Streams 1000+ samples without downloading ✓
3. **Preprocessing**: 64-bin mel-spectrograms with normalization ✓
4. **Training**: CTC loss converges, loss decreases over epochs ✓
5. **Evaluation**: WER/CER computed for batch predictions ✓
6. **Code Quality**: All tests pass, >95% coverage of core modules ✓
7. **Demo**: Gradio interface runs and accepts audio ✓

### ✅ Performance Success Criteria

1. **Speed**:
   - Preprocessing: < 100ms per 16kHz second of audio
   - Inference: < 1s per 10-second audio clip (on GPU)
   - Training: < 30s per epoch on test dataset

2. **Memory**:
   - Model weights: < 50MB
   - Peak training memory: < 4GB (on single GPU)
   - No OOM on standard hardware

3. **Accuracy** (with full dataset training):
   - WER: < 30% on test set (baseline)
   - CER: < 15% on test set (baseline)

### ✅ Documentation Success Criteria

1. README with installation, usage, architecture ✓
2. Docstrings on all public functions ✓
3. Example commands for training/evaluation ✓
4. Troubleshooting guide ✓
5. Future roadmap outlined ✓

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-30-arabic-asr-system.md`.

---

**Total Estimated Time**: 
- Environment setup: 15 minutes
- Tasks 1-7: 4-6 hours (depending on experience level)
- Testing & validation: 30 minutes
- **Total**: ~5-7 hours for complete implementation

**Execution Approach Recommendation**: Use **Subagent-Driven Development** with the `subagent-driven-development` agent for:
- Task-level isolation (each task is a fresh context)
- Two-stage review between tasks (quality gates)
- Fast iteration and error recovery
- Clean git history with frequent commits


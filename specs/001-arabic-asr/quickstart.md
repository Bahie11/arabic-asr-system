# Quick Start: Arabic ASR System

**Date**: 2026-05-02  
**Reference**: `/specs/001-arabic-asr/plan.md`  
**Status**: Phase 1 Complete

---

## 5-Minute Setup

### Prerequisites
- Python 3.10+
- pip or conda
- 2GB free RAM (for streaming datasets)
- Optional: GPU with CUDA 11.8+ (for faster training)

### Installation

```bash
# Clone repository
git clone <repo-url>
cd Intelligent\ Audio\ Analysis\ System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import datasets; print('HuggingFace datasets OK')"
```

---

## Usage Examples

### 1. Load and Preview Dataset

```python
from src.dataset_loader import DatasetLoader

# Initialize loader
loader = DatasetLoader(
    dataset_name="mozilla-foundation/common_voice_13_0",
    language="ar",
    split="train",
    streaming=True,
    max_samples=100  # For testing
)

# Load dataset (streaming, no disk download)
dataset = loader.load_dataset()

# Preview samples
for i, sample in enumerate(dataset.take(3)):
    print(f"\nSample {i+1}:")
    print(f"  Audio shape: {sample['audio']['array'].shape}")
    print(f"  Text: {sample['sentence']}")
    print(f"  Duration: {len(sample['audio']['array']) / 16000:.2f}s")

# Get statistics
stats = loader.get_sample_statistics(num_samples=100)
print(f"\nDataset Stats:")
print(f"  Avg duration: {stats['avg_duration_seconds']:.2f}s")
print(f"  Max duration: {stats['max_duration_seconds']:.2f}s")
print(f"  Avg text length: {stats['avg_text_length']:.0f} chars")
```

### 2. Preprocess Audio

```python
import numpy as np
from src.preprocessor import AudioPreprocessor

# Initialize preprocessor
preprocessor = AudioPreprocessor(
    n_mels=80,
    n_fft=400,
    hop_length=160,
    sample_rate=16000
)

# Load sample audio
loader = DatasetLoader("mozilla-foundation/common_voice_13_0", "ar", "train", streaming=True)
dataset = loader.load_dataset()
sample = next(iter(dataset))

audio = np.array(sample['audio']['array'], dtype=np.float32)
text = sample['sentence']

# Compute mel-spectrogram
mel_spec = preprocessor.compute_mel_spectrogram(audio)
print(f"Mel-spectrogram shape: {mel_spec.shape}")
print(f"Normalized: mean={mel_spec.mean():.4f}, std={mel_spec.std():.4f}")

# Normalize text
normalized_text = preprocessor.normalize_arabic_text(text)
print(f"Original: {text}")
print(f"Normalized: {normalized_text}")

# Batch preprocessing
audios = [np.array(sample['audio']['array'], dtype=np.float32) for _, sample in zip(range(5), dataset)]
batch_mels, lengths = preprocessor.preprocess_batch(audios, pad=True)
print(f"Batch shape: {batch_mels.shape}")
```

### 3. Load Model

```python
import torch
from src.model import ArabicASR

# Initialize model
model = ArabicASR(n_mels=80, vocab_size=100)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Test forward pass
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Dummy input: batch_size=2, time=100, n_mels=80
dummy_input = torch.randn(2, 100, 80).to(device)
output = model(dummy_input)
print(f"Output shape: {output.shape}")  # (2, 100, 100)
print(f"Output dtype: {output.dtype}")
```

### 4. Training (Minimal Example)

```bash
# Full training script
python train.py

# Expected output:
# Epoch 1 - Loss: 45.3421
# Epoch 2 - Loss: 32.5123
# ...
# Early stopping triggered.
# Model saved to models/checkpoints/arabic_asr_best.pt
```

Or via Python:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.model import ArabicASR
from src.dataset_loader import DatasetLoader
from src.preprocessor import AudioPreprocessor
import numpy as np

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 1e-3

# Dataset preparation
loader = DatasetLoader(
    "mozilla-foundation/common_voice_13_0", "ar", "train", 
    streaming=True, max_samples=100
)
dataset = loader.load_dataset()
preprocessor = AudioPreprocessor(n_mels=80)

# Build vocabulary
vocab = set()
for _, sample in zip(range(50), dataset):
    text = preprocessor.normalize_arabic_text(sample["sentence"])
    vocab.update(text)
vocab = sorted(list(vocab))
char2idx = {c: i+1 for i, c in enumerate(vocab)}

# Reload dataset
dataset = loader.load_dataset()

# Model
model = ArabicASR(n_mels=80, vocab_size=len(char2idx)+1).to(DEVICE)
criterion = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# Mini training loop
model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    for i, sample in enumerate(dataset.take(10)):
        if i >= 10:
            break
        
        # Prepare sample
        audio = np.array(sample["audio"]["array"], dtype=np.float32)
        text = preprocessor.normalize_arabic_text(sample["sentence"])
        
        mel = preprocessor.compute_mel_spectrogram(audio)
        mel_tensor = torch.tensor(mel.T, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        # Targets
        target = torch.tensor([char2idx.get(c, 0) for c in text], dtype=torch.long)
        
        # Forward
        logits = model(mel_tensor)
        logits = logits.log_softmax(2).permute(1, 0, 2)
        
        # Loss
        input_lengths = torch.tensor([logits.shape[0]], dtype=torch.long)
        target_lengths = torch.tensor([len(target)], dtype=torch.long)
        loss = criterion(logits, target, input_lengths, target_lengths)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / 10
    print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
```

### 5. Evaluation

```bash
# Full evaluation script
python evaluate.py

# Expected output:
# WER: 0.2234
# CER: 0.0876
```

Or via Python:

```python
import torch
from src.model import ArabicASR
from src.dataset_loader import DatasetLoader
from src.preprocessor import AudioPreprocessor
from jiwer import wer, cer
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = ArabicASR(n_mels=80, vocab_size=100).to(DEVICE)
model.load_state_dict(torch.load("models/checkpoints/arabic_asr_best.pt", map_location=DEVICE))
model.eval()

# Vocabulary
vocab = ['ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ', 'ف', 'ق', 'ك', 'ل', 'م', 'ن', 'ه', 'و', 'ي', ' ']
char2idx = {c: i+1 for i, c in enumerate(vocab)}
idx2char = {i+1: c for i, c in enumerate(vocab)}

# Dataset
loader = DatasetLoader("mozilla-foundation/common_voice_13_0", "ar", "test", streaming=True, max_samples=50)
dataset = loader.load_dataset()
preprocessor = AudioPreprocessor(n_mels=80)

# Greedy decode
def greedy_decode(logits):
    pred = logits.argmax(-1).cpu().numpy()
    texts = []
    for seq in pred:
        prev = -1
        out = []
        for idx in seq:
            if idx != prev and idx != 0:
                out.append(idx2char.get(idx, ""))
            prev = idx
        texts.append("".join(out))
    return texts

# Evaluate
references = []
hypotheses = []
with torch.no_grad():
    for sample in dataset.take(20):
        audio = np.array(sample["audio"]["array"], dtype=np.float32)
        ref_text = sample["sentence"]
        
        mel = preprocessor.compute_mel_spectrogram(audio)
        mel_tensor = torch.tensor(mel.T, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        logits = model(mel_tensor)
        hyp_text = greedy_decode(logits)[0]
        
        references.append(ref_text)
        hypotheses.append(hyp_text)

wer_score = wer(references, hypotheses)
cer_score = cer(references, hypotheses)
print(f"WER: {wer_score:.4f}")
print(f"CER: {cer_score:.4f}")
```

### 6. Demo Interface

```bash
# Launch Gradio demo
python demo.py

# Output:
# Running on http://localhost:7860
# Click the link to open in browser
```

Use the microphone to record Arabic speech and get real-time transcription!

---

## File Structure Reference

```
.
├── src/
│   ├── dataset_loader.py     # Dataset streaming
│   ├── preprocessor.py       # Mel-spectrogram + text normalization
│   └── model.py              # CNN+LSTM architecture
├── configs/
│   └── config.yaml           # Hyperparameters (optional)
├── models/
│   └── checkpoints/
│       └── arabic_asr_best.pt
├── train.py                  # Training orchestration
├── evaluate.py               # Evaluation
├── demo.py                   # Gradio interface
├── requirements.txt
└── README.md
```

---

## Debugging

### Check Dataset Connectivity
```python
from src.dataset_loader import DatasetLoader

try:
    loader = DatasetLoader("mozilla-foundation/common_voice_13_0", "ar", "train", streaming=True)
    dataset = loader.load_dataset()
    sample = next(iter(dataset))
    print("✓ Dataset OK")
except Exception as e:
    print(f"✗ Dataset error: {e}")
```

### Check GPU Availability
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

### Profile Training
```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# ... training code ...

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

---

## Next Steps

1. **Run Training**: `python train.py`
2. **Evaluate Model**: `python evaluate.py`
3. **Try Demo**: `python demo.py`
4. **Check Results**: `tail -f logs/training.log`
5. **Read Documentation**: See `README.md` for architecture & results

---

## Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'datasets'` | Run `pip install -r requirements.txt` |
| `CUDA out of memory` | Reduce `BATCH_SIZE` or run on CPU |
| `Dataset connection timeout` | Check internet; retry with `max_samples` limit |
| `NaN loss during training` | Check CTC configuration; may need gradient clipping |
| `WER seems too high` | Verify dataset preprocessing; check vocabulary coverage |

---

## Performance Tips

- **Faster training**: Use GPU (`DEVICE="cuda"`); increase `BATCH_SIZE` to 32-64
- **Lower memory**: Reduce `BATCH_SIZE` to 4-8
- **Faster inference**: Use batch processing; consider quantization (future)
- **Better accuracy**: Train longer; use data augmentation (future)

---

Enjoy building Arabic ASR! 🎤✨

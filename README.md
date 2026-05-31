# 🕌 Deep Learning-Based Arabic Audio Understanding System

## Arabic Automatic Speech Recognition (ASR)

A custom end-to-end **Arabic Speech-to-Text** system using a hybrid **CNN + Bidirectional LSTM** architecture with **CTC loss**, trained on the local *cutclipse* dataset (32,716 recordings).

---

## Architecture

```
Input: Log-Mel Spectrogram
       (batch, time_frames, 80 mel bins)
           │
           ▼
┌─────────────────────────────────────────┐
│         CNN BLOCK  (Feature Extraction) │
│                                         │
│  Conv1D(80→256, k=3, pad=1)            │
│  BatchNorm1D → ReLU → Dropout(0.2)     │
│                                         │
│  Conv1D(256→256, k=3, pad=1)           │
│  BatchNorm1D → ReLU → Dropout(0.2)     │
│                                         │
│  NOTE: No pooling → time dim preserved  │
└─────────────────┬───────────────────────┘
                  │ (batch, time, 256)
                  ▼
┌─────────────────────────────────────────┐
│       BiLSTM BLOCK  (Temporal Context)  │
│                                         │
│  BiLSTM(256, hidden=256) × 2 layers    │
│  Dropout(0.3) between layers           │
│  Output: (batch, time, 512)            │
└─────────────────┬───────────────────────┘
                  │ (batch, time, 512)
                  ▼
┌─────────────────────────────────────────┐
│   Output Projection + Log-Softmax       │
│   Linear(512 → vocab_size)             │
│   → log_softmax(dim=-1)                │
└─────────────────┬───────────────────────┘
                  │ (batch, time, vocab_size)
                  ▼
         CTC Loss (blank=0)
              ↓
         Greedy Decode
              ↓
      Arabic Text Output
```

| Parameter | Value |
|-----------|-------|
| **Input** | Log-mel spectrogram, 80 bins, 25ms window, 10ms hop |
| **CNN filters** | 256, kernel=3, no pooling |
| **LSTM hidden** | 256 per direction (512 total) |
| **LSTM layers** | 2 bidirectional |
| **Output** | log-softmax over vocab (~32 Arabic chars + blank + space) |
| **Loss** | CTC (blank=index 0, zero_infinity=True) |
| **Total params** | ~2.9M (well under 50M limit) |

---

## Dataset

| Property | Value |
|----------|-------|
| **Name** | cutclipse Arabic speech corpus |
| **Format** | WAV files + `segments.csv` (ID, transcription) |
| **Total samples** | 32,716 |
| **Audio found** | ~25,403 WAV files matched (77.6%) |
| **Sample rate** | 16 kHz mono |
| **Max length** | 10 seconds (clipped) |
| **Train split** | 90% (~29,445 samples) |
| **Val split** | 10% (~3,271 samples) |
| **Vocabulary** | 32 tokens (30 Arabic chars + blank + space) |
| **File naming** | `ARA NORM XXXXX.wav` (5-digit zero-padded) |

### Text Normalization
- Remove tashkeel (diacritical marks): ً ٌ ٍ َ ِ ُ ْ ّ ـ
- Normalize character variants: أإ→ا, ى→ي, ة→ه, ؤ→و, ئ→ي
- Keep only Arabic characters + spaces

---

## Training Setup

| Hyperparameter | Value |
|----------------|-------|
| **Optimizer** | AdamW |
| **Learning rate** | 1e-3 |
| **Weight decay** | 1e-4 |
| **LR scheduler** | ReduceLROnPlateau (factor=0.5, patience=2) |
| **Min LR** | 1e-5 |
| **Batch size** | 16 |
| **Max epochs** | 30 |
| **Early stopping** | patience=5 |
| **Gradient clipping** | norm=5.0 |
| **Device** | CUDA (NVIDIA GeForce RTX 4050) |

---

## Experiment Results

*(Updated after training run)*

| Metric | Value |
|--------|-------|
| **Epochs Trained** | 19 (early stopping at patience=5) |
| **Best Val Loss (CTC)** | 0.9833 |
| **Val WER (full val set, greedy)** | 44.65% |
| **Val WER (eval set, greedy)** | 32.1% |
| **Val CER (eval set)** | **7.3%** |
| **Avg Inference Time** | 44.4 ms/sample (CUDA) |
| **Target WER** | < 25% |
| **Note** | Greedy decode used — beam search would reduce WER further |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install torch torchaudio librosa jiwer gradio datasets transformers pyyaml matplotlib
```

### 2. Train (Full)
```bash
python train.py --epochs 30 --batch-size 16
```

### 3. Train (Quick smoke test)
```bash
python train.py --max-samples 100 --epochs 5 --batch-size 8
```

### 4. Evaluate
```bash
python evaluate.py --checkpoint models/checkpoints/arabic_asr_best.pt
```

### 5. Demo (Gradio Web Interface)
```bash
python demo.py --checkpoint models/checkpoints/arabic_asr_best.pt
# Open http://localhost:7860
```

---

## Deliverables

| File | Description |
|------|-------------|
| `preprocessing.py` | Audio loading + log-mel spectrogram extraction (Step 2) |
| `src/model.py` | CNN + BiLSTM architecture (Step 3) |
| `train.py` | Full training pipeline: Steps 1-4 |
| `evaluate.py` | WER/CER evaluation (Step 5) |
| `demo.py` | Gradio real-time inference interface (Step 7) |
| `README.md` | This documentation |
| `models/checkpoints/arabic_asr_best.pt` | Trained model checkpoint (Step 4) |

---

## Project Structure

```
Intelligent Audio Analysis System/
├── dataset/
│   └── cutclipse dataset/
│       ├── segments.csv          # 32,716 entries: ID,Arabic text
│       └── ARA NORM XXXXX.wav    # 25,454 audio files
│
├── src/
│   ├── model.py                  # ArabicASR (CNN + BiLSTM)
│   ├── preprocessor.py           # AudioPreprocessor + CharacterVocabulary
│   ├── local_dataset_loader.py   # LocalDatasetLoader (CSV + WAV)
│   ├── constants.py              # SAMPLE_RATE, N_MELS, training constants
│   ├── data_structures.py        # AudioSample, TrainingBatch dataclasses
│   └── arabic_utils.py           # Arabic text utilities
│
├── models/
│   └── checkpoints/
│       └── arabic_asr_best.pt    # Best model (saved during training)
│
├── logs/
│   └── YYYYMMDD_HHMMSS/
│       ├── training_curves.png   # Loss/WER/LR curves
│       └── metrics.json          # Training metrics
│
├── preprocessing.py              # Deliverable 1: standalone preprocessor
├── train.py                      # Deliverable 3: training pipeline
├── evaluate.py                   # Deliverable 4: WER/CER evaluation
├── demo.py                       # Deliverable 5: Gradio demo
├── README.md                     # Deliverable 6: this file
├── configs/config.yaml           # Hyperparameters
└── requirements.txt              # Dependencies
```

---

## Model Selection Rationale

| Choice | Alternatives | Why Chosen |
|--------|-------------|------------|
| CNN + BiLSTM | Transformer, Whisper | Custom, lightweight, fast training |
| CTC Loss | Attention + seq2seq | No alignment labels needed |
| No MaxPool | Strided conv | Preserves time for clean CTC lengths |
| Local dataset | HuggingFace stream | Offline, reproducible, no bandwidth needed |
| Greedy decode | Beam search | Fast, no LM needed at MVP stage |

---

## OpenAI Whisper Baseline

To compare with a pretrained model baseline:

```python
import whisper
model = whisper.load_model("small")
result = model.transcribe("sample.wav", language="ar")
print(result["text"])
```

```bash
pip install openai-whisper
python -c "import whisper; m=whisper.load_model('small'); print(m.transcribe('sample.wav', language='ar')['text'])"
```

Whisper (small, 244M params) vs our custom model (2.9M params). Our model is 84× smaller and trains from scratch on domain-specific data.

---

## Step 6: Optional Advanced Extensions

### A. Emotion Detection
Add a classification head on top of CNN global average pooled features:
```python
class EmotionHead(nn.Module):
    def __init__(self, input_dim=256, n_classes=4):  # happy/angry/neutral/sad
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(input_dim, n_classes)
```

### B. Keyword Spotting
Binary classifier per keyword using attention + sigmoid:
```python
keywords = ["طوارئ", "موعد", "امتحان"]  # emergency, appointment, exam
```

### C. Speaker Identification
Use d-vectors from LSTM output:
```python
speaker_embedding = lstm_output.mean(dim=1)  # (batch, 512)
speaker_id = nn.Linear(512, n_speakers)(speaker_embedding)
```

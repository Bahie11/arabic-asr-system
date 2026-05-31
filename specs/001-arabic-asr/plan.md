# Implementation Plan: Deep Learning Arabic Audio Understanding System (ASR)

**Branch**: `001-arabic-asr` | **Date**: 2026-05-02 | **Spec**: `/specs/001-arabic-asr/spec.md`
**Input**: Feature specification from `/specs/001-arabic-asr/spec.md`

## Summary

Develop an end-to-end Arabic Automatic Speech Recognition (ASR) system using a hybrid CNN+LSTM neural network with CTC loss. The system will stream datasets directly from HuggingFace (no disk downloads), preprocess audio into normalized mel-spectrograms, train on 80% of Common Voice Arabic data, evaluate with WER/CER metrics, and provide an interactive Gradio demo interface.

## Technical Context

**Language/Version**: Python 3.10+  
**Primary Dependencies**: PyTorch (2.1.0), datasets (2.18.0), librosa (0.10.0), transformers (4.36.0), gradio (4.19.0)  
**Storage**: No persistent storage (streaming datasets, model checkpoints only)  
**Testing**: pytest (7.4.3)  
**Target Platform**: Linux/Windows/macOS (CPU/GPU compatible)  
**Project Type**: Deep Learning library + CLI + Web demo  
**Performance Goals**: WER < 0.25 on test set, inference < 100ms per sample, model < 50M parameters  
**Constraints**: Streaming datasets only (no disk cache), variable-length audio sequences, CTC loss stability  
**Scale/Scope**: ~10K training samples (per split), ~100-char Arabic vocabulary, 30-epoch training max

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

**Status**: ✅ PASS (No constitution violations - greenfield project)

- ✅ Core libraries self-contained and independently testable
- ✅ CLI entry points for training/evaluation (train.py, evaluate.py)
- ✅ TDD workflow will be followed for module implementation
- ✅ Integration tests planned for data pipeline and model inference
- ✅ Text I/O via stdout/stderr for logging and metrics
- ✅ Simple architecture without over-engineering

## Project Structure

### Documentation (this feature)

```text
specs/001-arabic-asr/
├── plan.md              # This file (PHASE 1)
├── spec.md              # Feature spec (COMPLETE)
├── research.md          # Phase 0: Technology decisions & best practices
├── data-model.md        # Phase 1: Entity/data structure
├── quickstart.md        # Phase 1: Quick start guide
└── contracts/           # Phase 1: Interface contracts
```

### Source Code (repository root)

```text
src/
├── __init__.py
├── dataset_loader.py    # HuggingFace streaming + preview
├── preprocessor.py      # Mel-spectrogram + Arabic text normalization
├── model.py             # CNN+LSTM architecture
├── trainer.py           # Training orchestration (future)
└── evaluator.py         # WER/CER metrics (future)

configs/
└── config.yaml          # Hyperparameters (sample rate, n_mels, batch_size, etc.)

models/
└── checkpoints/
    └── arabic_asr_best.pt

tests/
├── __init__.py
├── test_dataset_loader.py
├── test_preprocessor.py
└── test_model.py

logs/
├── training.log         # Training metrics per epoch
└── metrics.json         # Final evaluation results

train.py                 # Entry: Training orchestration
evaluate.py             # Entry: Model evaluation
demo.py                 # Entry: Gradio interface
main.py                 # Entry: High-level orchestration
requirements.txt        # Dependencies
README.md               # Documentation + results table
```

**Structure Decision**: Single monolithic project with modular components. The system is:
- **Cohesive**: All modules work toward Arabic ASR goal
- **Streaming-first**: No external storage dependencies
- **Testable**: Each module (loader, preprocessor, model) can be tested independently
- **Deployable**: Modules packable as library; demo as standalone interface

---

## Phase 0: Research & Technology Validation

**Objective**: Validate technology choices and resolve any technical unknowns.

### Research Tasks

#### T0-1: HuggingFace Streaming Best Practices
- **Question**: How to robustly handle streaming datasets without disk persistence?
- **Investigation**:
  - Load Common Voice Arabic v13.0 with `streaming=True`
  - Verify sample structure (audio arrays, text fields)
  - Test retry behavior on network failures
  - Confirm no accidental disk writes
- **Decision**: Use `datasets.load_dataset()` with `streaming=True`, implement retry wrapper for resilience
- **Rationale**: Native streaming support, official HuggingFace library, proven in production
- **Alternatives Considered**: Manual HTTP downloading (less reliable), local cache (violates requirements)

#### T0-2: CTC Loss Stability with Variable-Length Sequences
- **Question**: How to prevent CTC loss NaNs with batched variable-length audio?
- **Investigation**:
  - Test PyTorch `CTCLoss` with `zero_infinity=True`
  - Verify input/target length handling in batch processing
  - Check for numerical instability in gradient computation
- **Decision**: Use `CTCLoss(blank=0, zero_infinity=True)` with proper log_softmax
- **Rationale**: `zero_infinity=True` handles edge cases, log_softmax improves numerical stability
- **Alternatives Considered**: Sequence-level padding (adds latency), custom loss (over-engineering)

#### T0-3: Arabic Text Normalization Strategy
- **Question**: What normalization approach preserves phonetic information for ASR?
- **Investigation**:
  - Diacritical mark removal (tashkeel, shadda)
  - Character normalization (alef variants, taa marbuta)
  - Whitespace and punctuation handling
- **Decision**: Remove diacritics, normalize character variants, preserve core Arabic letters + spaces
- **Rationale**: Reduces vocabulary, improves generalization, standard in Arabic NLP
- **Alternatives Considered**: Keeping diacritics (increases vocab bloat), character-level encoding (unnecessary)

#### T0-4: Mel-Spectrogram Parameters for Arabic Audio
- **Question**: What are optimal STFT parameters for 16kHz Arabic speech?
- **Investigation**:
  - Window size: 25ms @ 16kHz = 400 samples
  - Hop length: 10ms @ 16kHz = 160 samples
  - Mel bins: 80 (standard for ASR)
  - Frequency range: 80-7600 Hz (filters noise, focuses on speech)
- **Decision**: n_fft=400, hop_length=160, n_mels=80, f_min=80, f_max=7600
- **Rationale**: Widely validated in ASR literature, balances time-frequency resolution
- **Alternatives Considered**: n_fft=512 (over-resolution), 64 bins (under-resolution)

#### T0-5: Model Architecture Validation
- **Question**: Is CNN+LSTM sufficient for Arabic ASR, or should we use Transformer?
- **Investigation**:
  - CNN+LSTM: ~25M parameters, ~100ms inference, proven ASR baseline
  - Transformer: ~50M+ parameters, slower inference on CPU
  - Hybrid vs. pure LSTM: CNN reduces time dimension, improves LSTM efficiency
- **Decision**: CNN+LSTM hybrid as specified
- **Rationale**: Proven performance, lower latency, CPU-friendly, good foundation for future Transformer upgrade
- **Alternatives Considered**: Transformer (overkill for this scale), pure LSTM (no CNN feature extraction)

### Artifacts Generated

- **research.md**: Consolidated findings and rationale for all technology choices

---

## Phase 1: Design & Contracts

**Objective**: Define data structures, interfaces, and contracts for module integration.

### 1.1 Data Model

#### Entity: AudioSample
```
AudioSample:
  - audio_array: ndarray[float32] # Raw waveform at 16kHz
  - sample_rate: int              # Always 16000 for normalization
  - transcription: str            # Raw text from dataset
  - normalized_text: str          # Processed text (lowercase, no diacritics)
  - speaker_id: Optional[str]     # For speaker-aware processing
  - duration_seconds: float       # Computed from audio_array length
```

#### Entity: MelSpectrogram
```
MelSpectrogram:
  - data: Tensor[float32]         # Shape (n_mels, time_steps), normalized
  - mean: float                   # Mean used for normalization (for inverse)
  - std: float                    # Std used for normalization
  - duration_frames: int          # Number of time frames
  - source_duration_seconds: float# Original audio duration
```

#### Entity: CharacterVocabulary
```
CharacterVocabulary:
  - char2idx: Dict[str, int]      # Character → index mapping (0=CTC blank)
  - idx2char: Dict[int, str]      # Index → character mapping
  - size: int                     # Total vocabulary size
  - special_tokens: Dict[str, int]# For padding, UNK, etc. if needed
```

### 1.2 Module Contracts

#### Contract: DatasetLoader
```python
class DatasetLoader:
  def load_dataset(split: str) -> Iterator[AudioSample]
    # Yields samples from HuggingFace in streaming mode
  def get_statistics(num_samples: int) -> Dict[str, float]
    # Returns dataset stats: avg_duration, text_length, etc.
```

#### Contract: AudioPreprocessor
```python
class AudioPreprocessor:
  def compute_mel_spectrogram(audio: ndarray) -> MelSpectrogram
    # Converts raw audio to normalized mel-spectrogram
  def normalize_arabic_text(text: str) -> str
    # Normalizes Arabic text (diacritics, variants, etc.)
  def preprocess_batch(audios: List) -> Tuple[Tensor, Tensor]
    # Batch processing with padding
```

#### Contract: ArabicASR (Model)
```python
class ArabicASR(nn.Module):
  def forward(mels: Tensor) -> Tensor
    # Input: (batch, time, n_mels)
    # Output: (batch, time, vocab_size) logits
```

#### Contract: Trainer
```python
def train_epoch(model, dataloader, criterion, optimizer) -> float
  # Returns average loss for epoch
def evaluate(model, dataloader) -> Dict[str, float]
  # Returns WER, CER, and other metrics
```

#### Contract: Evaluator
```python
def compute_wer(references: List[str], hypotheses: List[str]) -> float
def compute_cer(references: List[str], hypotheses: List[str]) -> float
def greedy_decode(logits: Tensor, idx2char: Dict) -> List[str]
  # Converts model logits to text
```

### 1.3 Quick Start

```python
# Load data
loader = DatasetLoader(
    dataset_name="mozilla-foundation/common_voice_13_0",
    language="ar",
    split="train",
    streaming=True
)
dataset = loader.load_dataset()

# Preprocess
preprocessor = AudioPreprocessor(n_mels=80, sample_rate=16000)
mel_spec = preprocessor.compute_mel_spectrogram(audio_array)

# Model
model = ArabicASR(n_mels=80, vocab_size=100)
logits = model(mel_spec.unsqueeze(0))  # Add batch dimension

# Train
trainer = Trainer(model, device="cuda")
trainer.train(train_loader, val_loader, epochs=30)

# Evaluate
evaluator = Evaluator(model)
metrics = evaluator.evaluate(test_loader)
print(f"WER: {metrics['wer']:.4f}")
```

### 1.4 Contract Testing Strategy

- **Unit Tests**: Dataset loader retrieves correct samples; preprocessor output has correct shape/normalization
- **Integration Tests**: End-to-end data pipeline (raw audio → model logits); training loop converges
- **Contract Tests**: Module interfaces match specifications (input/output types, dimensions)

### 1.5 Agent Context Update

Update `.github/copilot-instructions.md` to reference the plan file for context:
```yaml
---
PLAN_FILE: /specs/001-arabic-asr/plan.md
SPEC_FILE: /specs/001-arabic-asr/spec.md
RESEARCH_FILE: /specs/001-arabic-asr/research.md
---
```

### 1.6 Post-Design Constitution Check

**Status**: ✅ PASS (Design conforms to architecture decisions)

- ✅ Clear module boundaries and contracts
- ✅ Streaming-first data pipeline (no disk persistence)
- ✅ Testable interfaces (separable components)
- ✅ Simple, non-over-engineered design
- ✅ No framework lock-in (pure PyTorch)

---

## Execution Workflow

### Phase 0 Execution (Research)
1. ✅ Verify HuggingFace streaming capability
2. ✅ Validate CTC loss configuration
3. ✅ Confirm mel-spectrogram parameters
4. ✅ Document all findings in research.md

### Phase 1 Execution (Design & Contracts)
1. ✅ Create data-model.md with entity definitions
2. ✅ Document module contracts
3. ✅ Define quick-start workflow
4. ✅ Plan contract/integration tests
5. ✅ Update agent context file

### Phase 2 (Task Generation - handled by /speckit.tasks)
1. Generate actionable tasks with dependencies
2. Assign effort estimates and priorities

---

## Success Criteria

- ✅ Plan is unambiguous and executable
- ✅ All 7 project steps mapped to modules
- ✅ Technical decisions documented with rationale
- ✅ Module contracts clearly specified
- ✅ Test strategy defined
- ✅ Architecture diagram available (in README)
- ✅ Ready for Phase 2 task generation

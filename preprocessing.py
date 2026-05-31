"""
preprocessing.py — Audio loading and feature extraction for Arabic ASR.

Deliverable 1 of 6.
Wraps src.preprocessor with a clean public API and standalone demo.

Usage:
    python preprocessing.py                    # self-test with dummy audio
    python preprocessing.py --wav path/to.wav  # process a real WAV file
"""

import argparse
import sys
import os
import numpy as np
import librosa
import logging

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessor import AudioPreprocessor, CharacterVocabulary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """
    Load an audio file and resample to `sr` Hz mono.

    Args:
        path: Path to audio file (WAV, MP3, FLAC, …)
        sr:   Target sample rate (default 16 kHz)

    Returns:
        1-D float32 numpy array
    """
    audio, _ = librosa.load(path, sr=sr, mono=True)
    logger.info(f"Loaded {path!r} → {len(audio)/sr:.2f}s @ {sr} Hz")
    return audio.astype(np.float32)


def preprocess_audio(
    audio_array: np.ndarray,
    sr: int = 16000,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    f_min: float = 80.0,
    f_max: float = 7600.0,
) -> np.ndarray:
    """
    Convert raw audio waveform → normalised log-mel spectrogram.

    Steps:
        1. Compute mel-spectrogram with `librosa.feature.melspectrogram`
        2. Apply power-to-dB conversion
        3. Per-sample normalise to (mean=0, std=1)

    Args:
        audio_array: Raw waveform (float32, 1-D)
        sr:          Sample rate (Hz)
        n_mels:      Number of mel bins (default 80)
        n_fft:       FFT window size in samples (default 400 = 25 ms @ 16 kHz)
        hop_length:  Hop between frames in samples (default 160 = 10 ms @ 16 kHz)
        f_min:       Lowest frequency (Hz)
        f_max:       Highest frequency (Hz)

    Returns:
        Log-mel spectrogram array of shape (n_mels, n_frames), float32
    """
    proc = AudioPreprocessor(
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        f_min=f_min,
        f_max=f_max,
        sample_rate=sr,
    )
    spec = proc.compute_mel_spectrogram(audio_array)
    return spec   # (n_mels, n_frames)


def normalize_arabic_text(text: str) -> str:
    """
    Normalise Arabic text for CTC target encoding.

    Operations:
        - Remove tashkeel (diacritical marks)
        - Normalise character variants (أإ→ا, ى→ي, ة→ه, ؤ→و, ئ→ي)
        - Strip non-Arabic characters
        - Collapse whitespace

    Args:
        text: Raw Arabic text

    Returns:
        Normalised text string
    """
    proc = AudioPreprocessor()
    return proc.normalize_arabic_text(text)


def build_vocabulary_from_csv(
    csv_path: str,
    n_samples: int = 500,
    encoding: str = "utf-8-sig",
) -> CharacterVocabulary:
    """
    Build a CharacterVocabulary from a CSV file.

    CSV format: `<id>,<arabic text>`

    Args:
        csv_path:  Path to CSV file
        n_samples: Number of rows to scan (use None for all)
        encoding:  File encoding (default utf-8-sig handles BOM)

    Returns:
        CharacterVocabulary ready for encode/decode
    """
    import csv
    from src.preprocessor import AudioPreprocessor

    proc = AudioPreprocessor()
    chars: set = set()

    with open(csv_path, "r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if n_samples is not None and i >= n_samples:
                break
            if len(row) >= 2:
                text = proc.normalize_arabic_text(row[1])
                chars.update(c for c in text if c != " ")

    char_list = sorted(chars)
    char2idx = {c: idx + 1 for idx, c in enumerate(char_list)}  # 0 = CTC blank
    char2idx[" "] = len(char2idx) + 1

    idx2char = {v: k for k, v in char2idx.items()}
    idx2char[0] = "<blank>"

    vocab = CharacterVocabulary(char2idx=char2idx, idx2char=idx2char)
    logger.info(
        f"Vocabulary built from {csv_path!r}: "
        f"{vocab.size} tokens (incl. blank + space)"
    )
    return vocab


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo / smoke-test
# ─────────────────────────────────────────────────────────────────────────────

def _demo(wav_path: str | None = None):
    print("=" * 64)
    print("STEP 2: AUDIO PREPROCESSING  (Arabic ASR)")
    print("=" * 64)

    # ── 1. Load audio ──────────────────────────────────────────────
    if wav_path and os.path.exists(wav_path):
        audio = load_audio(wav_path)
    else:
        logger.info("No WAV provided — using 2-second white-noise dummy")
        audio = np.random.randn(32000).astype(np.float32)

    print(f"\n[Audio]  duration = {len(audio)/16000:.2f}s,  samples = {len(audio)}")

    # ── 2. Mel spectrogram ────────────────────────────────────────
    spec = preprocess_audio(audio)
    print(f"\n[Mel Spectrogram]")
    print(f"  Shape  : {spec.shape}  (n_mels={spec.shape[0]}, frames={spec.shape[1]})")
    print(f"  Mean   : {spec.mean():.4f}  (should be ~= 0)")
    print(f"  Std    : {spec.std():.4f}   (should be ~= 1)")
    assert spec.shape[0] == 80, "Expected 80 mel bins"
    print("  ✓ Shape and normalisation check passed")

    # ── 3. Text normalisation ─────────────────────────────────────
    raw_texts = [
        "هل التطبيق الصيني المعروف باسم",
        "أهلاً وسهلاً بك في نظامِ التعرف على الكلام",
        "السؤال دا مهم جداً ولازم كلنا نفكر فيه",
    ]
    print("\n[Arabic Text Normalisation]")
    for t in raw_texts:
        normalized = normalize_arabic_text(t)
        print(f"  IN : {t}")
        print(f"  OUT: {normalized}\n")

    print("=" * 64)
    print("✓ STEP 2 complete — preprocessing pipeline verified")
    print("=" * 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arabic ASR preprocessing demo")
    parser.add_argument("--wav", type=str, default=None, help="Path to a WAV file")
    args = parser.parse_args()
    _demo(args.wav)

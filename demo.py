#!/usr/bin/env python3
"""
demo.py — Gradio interface for Arabic ASR.

Supports two modes:
  1. PRETRAINED mode (default): uses Wav2Vec2-XLSR-53-Arabic + Whisper with a
     DROPDOWN of local dataset files.  No microphone.
  2. CHECKPOINT mode (--checkpoint): uses the locally-trained CNN+BiLSTM from
     train.py for single-file upload or dropdown.

Usage:
    python demo.py                                              # pretrained (recommended)
    python demo.py --checkpoint models/checkpoints/arabic_asr_best.pt  # local model
    python demo.py --share                                      # public Gradio link
"""

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.constants import SAMPLE_RATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_DIR = Path(__file__).parent / "dataset" / "cutclipse dataset"
AUDIO_EXTS  = {".wav", ".mp3", ".flac", ".ogg"}


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def scan_audio_files(root: Path, limit: int = 50) -> list[Path]:
    """Recursively find up to `limit` audio files under `root`."""
    files = [p for p in sorted(root.rglob("*"))
             if p.suffix.lower() in AUDIO_EXTS and p.is_file()]
    if files:
        logger.info(f"Found {len(files)} audio files in {root}")
    return files[:limit]


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1: Pretrained Wav2Vec2 + Whisper  (dropdown, no microphone)
# ─────────────────────────────────────────────────────────────────────────────

def _load_pretrained():
    """Load Wav2Vec2-XLSR-53-Arabic and Whisper-small."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    import whisper

    model_id = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
    logger.info(f"Loading Wav2Vec2 → {model_id}")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    w2v_model = Wav2Vec2ForCTC.from_pretrained(model_id).to(DEVICE)
    w2v_model.eval()

    logger.info("Loading Whisper-small …")
    wsp_model = whisper.load_model("small", device=DEVICE)

    logger.info("Models ready.")
    return processor, w2v_model, wsp_model


def _transcribe_w2v(audio: np.ndarray, processor, model) -> str:
    audio = audio[: 30 * SAMPLE_RATE]
    inputs = processor(audio, sampling_rate=SAMPLE_RATE,
                       return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values.to(DEVICE)).logits
    ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(ids)[0]


def _transcribe_whisper(audio: np.ndarray, model) -> str:
    audio = audio[: 30 * SAMPLE_RATE].astype(np.float32)
    result = model.transcribe(audio, language="ar", fp16=(DEVICE == "cuda"))
    return result["text"].strip()


def launch_pretrained(audio_files: list[Path], share: bool, port: int):
    """Gradio demo: dropdown over local dataset files → dual transcript."""
    import gradio as gr

    file_map   = {p.name: p for p in audio_files}
    file_names = list(file_map.keys())

    logger.info("Loading models for pretrained demo …")
    processor, w2v_model, wsp_model = _load_pretrained()

    def transcribe_file(filename: str):
        if not filename:
            return "", ""
        path  = file_map[filename]
        audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)

        w2v_text = _transcribe_w2v(audio, processor, w2v_model)
        wsp_text = _transcribe_whisper(audio, wsp_model)
        return w2v_text, wsp_text

    demo = gr.Interface(
        fn=transcribe_file,
        inputs=gr.Dropdown(
            choices=file_names,
            label="Select a sample audio file from the dataset",
            value=file_names[0] if file_names else None,
        ),
        outputs=[
            gr.Textbox(label="Wav2Vec2-XLSR-53-Arabic", rtl=True, lines=4),
            gr.Textbox(label="Whisper-small (Arabic)",   rtl=True, lines=4),
        ],
        title="🕌 Arabic ASR — Dataset Sample Tester",
        description=(
            "Pick any audio file from the training dataset and compare both pretrained models.  \n"
            "No microphone — uses existing recordings from `dataset/cutclipse dataset/`."
        ),
        article=(
            f"**Wav2Vec2**: `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`  \n"
            f"**Whisper**: `openai/whisper-small` (forced Arabic)  \n"
            f"**Device**: {DEVICE.upper()}"
            + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else "")
        ),
        flagging_mode="never",
        theme=gr.themes.Soft(),
    )

    _log_launch(port, share, mode="pretrained", n_files=len(file_names))
    demo.launch(server_name="0.0.0.0", server_port=port, share=share)


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2: Locally-trained CNN+BiLSTM checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def launch_checkpoint(checkpoint: str, audio_files: list[Path],
                      share: bool, port: int):
    """Gradio demo backed by the locally-trained CNN+BiLSTM checkpoint."""
    import gradio as gr
    from src.model import ArabicASR
    from src.preprocessor import AudioPreprocessor, CharacterVocabulary

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Run  python train.py  first."
        )

    ckpt      = torch.load(checkpoint, map_location=DEVICE)
    char2idx  = ckpt["char2idx"]
    idx2char  = {int(k): v for k, v in ckpt["idx2char"].items()}
    vocab_size = ckpt["vocab_size"]
    n_mels    = ckpt.get("n_mels", 80)
    epoch     = ckpt.get("epoch", "?")

    vocab = CharacterVocabulary(char2idx=char2idx, idx2char=idx2char)
    model = ArabicASR(n_mels=n_mels, vocab_size=vocab_size).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    preprocessor = AudioPreprocessor(
        n_mels=n_mels, n_fft=400, hop_length=160,
        f_min=80, f_max=7600, sample_rate=SAMPLE_RATE,
    )

    # Warm-up
    dummy = torch.randn(1, 100, n_mels).to(DEVICE)
    with torch.no_grad():
        _ = model(dummy)

    logger.info(f"CNN+BiLSTM checkpoint loaded (epoch={epoch}, vocab_size={vocab_size})")

    def _ctc_decode(logits: torch.Tensor) -> str:
        ids = logits.argmax(dim=-1).tolist()
        collapsed = [ids[0]]
        for t in ids[1:]:
            if t != collapsed[-1]:
                collapsed.append(t)
        no_blank = [t for t in collapsed if t != 0]
        return vocab.decode(torch.tensor(no_blank))

    file_map   = {p.name: p for p in audio_files}
    file_names = list(file_map.keys())

    def transcribe_dropdown(filename: str) -> str:
        if not filename:
            return ""
        path  = file_map[filename]
        audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        audio = audio[: 30 * SAMPLE_RATE]
        mel   = preprocessor.compute_mel_spectrogram(audio)
        mel_t = torch.from_numpy(mel).unsqueeze(0).permute(0, 2, 1).to(DEVICE)
        with torch.no_grad():
            logits = model(mel_t)
        return _ctc_decode(logits[0].cpu())

    demo = gr.Interface(
        fn=transcribe_dropdown,
        inputs=gr.Dropdown(
            choices=file_names,
            label="Select a sample audio file from the dataset",
            value=file_names[0] if file_names else None,
        ),
        outputs=gr.Textbox(label="CNN+BiLSTM Arabic Transcript", rtl=True, lines=4),
        title="🕌 Arabic ASR — Local CNN+BiLSTM Model",
        description=(
            "Uses the locally-trained CNN+BiLSTM model. "
            "Run `python train.py` first to improve accuracy."
        ),
        article=(
            f"**Checkpoint**: `{os.path.basename(checkpoint)}`  "
            f"(epoch={epoch}, vocab_size={vocab_size})  \n"
            f"**Device**: {DEVICE.upper()}"
        ),
        flagging_mode="never",
        theme=gr.themes.Soft(),
    )

    _log_launch(port, share, mode="checkpoint", n_files=len(file_names))
    demo.launch(server_name="0.0.0.0", server_port=port, share=share)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _log_launch(port: int, share: bool, mode: str, n_files: int):
    print(f"\n{'═'*64}")
    print("GRADIO DEMO LAUNCHING")
    print(f"  Mode     : {mode}")
    print(f"  Files    : {n_files} in dropdown")
    print(f"  URL      : http://localhost:{port}")
    print(f"  Share    : {share}")
    print(f"{'═'*64}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arabic ASR Gradio Demo")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to CNN+BiLSTM checkpoint. Omit to use pretrained Wav2Vec2+Whisper."
    )
    parser.add_argument("--dataset-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--n-dropdown",  type=int,  default=50,
                        help="Max files shown in dropdown (default 50)")
    parser.add_argument("--share",       action="store_true")
    parser.add_argument("--port",        type=int, default=7860)
    args = parser.parse_args()

    audio_files = scan_audio_files(Path(args.dataset_dir), limit=args.n_dropdown)
    if not audio_files:
        logger.error(f"No audio files found in {args.dataset_dir}")
        sys.exit(1)

    if args.checkpoint:
        launch_checkpoint(args.checkpoint, audio_files, args.share, args.port)
    else:
        launch_pretrained(audio_files, args.share, args.port)

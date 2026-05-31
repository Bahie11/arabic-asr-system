#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_pipeline.py
═══════════════════════════════════════════════════════════════════════════════
Arabic ASR Pipeline  —  Pretrained Model Edition

MODELS
  1. Wav2Vec2-XLSR-53-Arabic  (jonatasgrosman/wav2vec2-large-xlsr-53-arabic)
     Fine-tuned on Arabic speech → accurate output without any local training.
  2. Whisper-small             (openai/whisper-small)
     Multilingual model forced to Arabic → strong second baseline.

STEPS
  1. Load both pretrained models
  2. Scan dataset/ folder for all WAV/MP3/FLAC files
  3. Load ground-truth labels from segments.csv (matched by numeric ID)
  4. Run both models on first N files, display results table
  5. Compute WER + CER vs. ground-truth labels
  6. Save results to transcription_results.csv
  7. Launch Gradio demo with dropdown (NO microphone recording)

Usage:
    python asr_pipeline.py                    # full run, first 20 files
    python asr_pipeline.py --n-files 50      # first 50 files
    python asr_pipeline.py --demo-only       # skip inference, launch Gradio
    python asr_pipeline.py --no-gradio       # inference only, no Gradio
"""

import argparse
import csv
import logging
import os
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import librosa
import numpy as np
import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJECT_ROOT = Path(__file__).parent
DATASET_DIR  = PROJECT_ROOT / "dataset" / "cutclipse dataset"


# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM 1 — LOAD PRETRAINED WAV2VEC2-XLSR-53-ARABIC
# ═══════════════════════════════════════════════════════════════════════════════

def load_wav2vec2():
    """Load jonatasgrosman/wav2vec2-large-xlsr-53-arabic (fine-tuned on Arabic)."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    model_id = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
    logger.info(f"Loading Wav2Vec2 → {model_id}")

    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model     = Wav2Vec2ForCTC.from_pretrained(model_id).to(DEVICE)
    model.eval()

    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Wav2Vec2 loaded  ({total/1e6:.0f}M params) on {DEVICE}")
    return processor, model


def transcribe_wav2vec(audio_array: np.ndarray, processor, model,
                       sr: int = SAMPLE_RATE) -> str:
    """Transcribe a waveform with Wav2Vec2-XLSR-53-Arabic."""
    if sr != SAMPLE_RATE:
        audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=SAMPLE_RATE)

    # Clip to 30 s to avoid OOM on very long files
    audio_array = audio_array[: 30 * SAMPLE_RATE]

    inputs = processor(
        audio_array,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        logits = model(inputs.input_values.to(DEVICE)).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]


# ═══════════════════════════════════════════════════════════════════════════════
# WHISPER BASELINE
# ═══════════════════════════════════════════════════════════════════════════════

def load_whisper():
    """Load OpenAI Whisper-small."""
    import whisper
    logger.info("Loading Whisper-small …")
    model = whisper.load_model("small", device=DEVICE)
    logger.info(f"Whisper loaded on {DEVICE}")
    return model


def transcribe_whisper(audio_array: np.ndarray, whisper_model,
                       sr: int = SAMPLE_RATE) -> str:
    """Transcribe with Whisper forced to Arabic language."""
    import whisper

    if sr != SAMPLE_RATE:
        audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=SAMPLE_RATE)

    audio_array = audio_array[: 30 * SAMPLE_RATE]

    # Whisper expects float32, already at 16 kHz
    audio_fp32 = audio_array.astype(np.float32)
    result = whisper_model.transcribe(audio_fp32, language="ar", fp16=(DEVICE == "cuda"))
    return result["text"].strip()


# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM 2 — SCAN LOCAL DATASET FOLDER
# ═══════════════════════════════════════════════════════════════════════════════

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def scan_audio_files(root_dir: Path | str) -> list[Path]:
    """
    Recursively scan root_dir for audio files.
    Falls back to searching common alternative folder names if root_dir empty.
    """
    root_dir = Path(root_dir)
    audio_files: list[Path] = []

    # Try the provided path first, then common alternatives
    candidates = [root_dir, PROJECT_ROOT / "dataset", PROJECT_ROOT / "data",
                  PROJECT_ROOT / "audio", PROJECT_ROOT / "samples"]

    for d in candidates:
        if not d.exists():
            continue
        found = [
            p for p in d.rglob("*")
            if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()
        ]
        if found:
            audio_files = sorted(found)
            logger.info(f"Found {len(audio_files)} audio files in {d}")
            break

    if not audio_files:
        logger.warning("No audio files found in any searched directory.")

    return audio_files


# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM 3 — GROUND-TRUTH LABELS  (segments.csv)
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize_arabic(text: str) -> str:
    """Light normalization matching what the preprocessor does."""
    # Remove tashkeel
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]", "", text)
    # Normalize common variants
    for src, dst in [("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"),
                     ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")]:
        text = text.replace(src, dst)
    text = re.sub(r"[^\u0600-\u06FF\s]", "", text)
    return " ".join(text.split())


def load_ground_truth(dataset_dir: Path) -> dict[str, str]:
    """
    Load ground-truth transcripts from segments.csv (or any labels file).
    Returns: {audio_filename_stem: normalized_transcript}
    """
    gt: dict[str, str] = {}

    # Priority: segments.csv → metadata.csv / labels.csv → any .tsv/.csv with text column
    candidates = [
        dataset_dir / "segments.csv",
        dataset_dir / "metadata.csv",
        dataset_dir / "labels.csv",
    ] + list(dataset_dir.glob("*.tsv")) + list(dataset_dir.glob("*.csv"))

    for cand in candidates:
        if not cand.exists():
            continue
        try:
            with open(cand, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) < 2:
                        continue
                    sample_id = row[0].strip()
                    text      = row[1].strip()
                    # Key = "ARA NORM XXXXX" (zero-padded 5 digits)
                    try:
                        numeric = int(sample_id)
                        key = f"ARA NORM {numeric:05d}"
                    except ValueError:
                        key = sample_id
                    gt[key] = _normalize_arabic(text)
            logger.info(f"Loaded {len(gt)} ground-truth entries from {cand.name}")
            return gt
        except Exception as e:
            logger.warning(f"Could not parse {cand.name}: {e}")

    logger.warning("No ground-truth labels found — WER/CER will be skipped.")
    return gt


def lookup_ground_truth(audio_path: Path, gt: dict[str, str]) -> str | None:
    """Match an audio file path to its ground-truth transcript."""
    stem = audio_path.stem          # e.g. "ARA NORM 00022"
    return gt.get(stem)


# ═══════════════════════════════════════════════════════════════════════════════
# WER / CER
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    """Return (WER, CER) via jiwer. Returns (nan, nan) on failure."""
    from jiwer import wer as jiwer_wer, cer as jiwer_cer
    try:
        w = jiwer_wer(refs, hyps)
        c = jiwer_cer(refs, hyps)
        return w, c
    except Exception as e:
        logger.warning(f"jiwer error: {e}")
        return float("nan"), float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN INFERENCE LOOP  (Problems 2 + 3)
# ═══════════════════════════════════════════════════════════════════════════════

def run_inference(
    audio_files: list[Path],
    processor,
    w2v_model,
    whisper_model,
    gt: dict[str, str],
    n_files: int = 20,
) -> pd.DataFrame:
    """
    Run both models on up to n_files audio files.
    Prints per-file results and returns a DataFrame.
    """
    subset = audio_files[:n_files]
    results = []

    print(f"\n{'═'*72}")
    print(f"RUNNING INFERENCE  ({len(subset)} files,  device={DEVICE})")
    print(f"{'═'*72}\n")

    for i, path in enumerate(subset, 1):
        try:
            audio, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            logger.warning(f"Could not load {path.name}: {e}")
            continue

        duration = len(audio) / SAMPLE_RATE

        t0 = time.perf_counter()
        w2v_text = transcribe_wav2vec(audio, processor, w2v_model, sr=sr)
        w2v_ms   = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        wsp_text = transcribe_whisper(audio, whisper_model, sr=sr)
        wsp_ms   = (time.perf_counter() - t0) * 1000

        ref_text = lookup_ground_truth(path, gt)

        print(f"[{i:3d}/{len(subset)}] {path.name}  ({duration:.1f}s)")
        print(f"   Wav2Vec2  ({w2v_ms:5.0f}ms) : {w2v_text}")
        print(f"   Whisper   ({wsp_ms:5.0f}ms) : {wsp_text}")
        if ref_text:
            print(f"   Reference            : {ref_text}")
        print()

        row = {
            "file":               path.name,
            "duration_s":         round(duration, 2),
            "wav2vec2_transcript": w2v_text,
            "whisper_transcript":  wsp_text,
            "ground_truth":        ref_text or "",
            "wav2vec2_ms":         round(w2v_ms, 1),
            "whisper_ms":          round(wsp_ms, 1),
        }
        results.append(row)

    df = pd.DataFrame(results)

    # ── WER / CER comparison table ─────────────────────────────────────────
    has_gt = df["ground_truth"].str.strip().ne("").any()
    if has_gt:
        refs = df.loc[df["ground_truth"] != "", "ground_truth"].tolist()
        w2v_hyps = df.loc[df["ground_truth"] != "", "wav2vec2_transcript"].tolist()
        wsp_hyps = df.loc[df["ground_truth"] != "", "whisper_transcript"].tolist()

        w2v_wer, w2v_cer = compute_metrics(refs, w2v_hyps)
        wsp_wer, wsp_cer = compute_metrics(refs, wsp_hyps)

        print(f"\n{'─'*72}")
        print("EVALUATION RESULTS  (vs. ground-truth labels from segments.csv)")
        print(f"{'─'*72}")
        print(f"{'Model':<15} {'WER':>8} {'CER':>8} {'Avg ms':>10}")
        print(f"{'─'*15}  {'─'*8}  {'─'*8}  {'─'*10}")
        print(f"{'Wav2Vec2':<15} {w2v_wer*100:>7.1f}%  {w2v_cer*100:>7.1f}%  "
              f"{df['wav2vec2_ms'].mean():>9.0f}ms")
        print(f"{'Whisper-small':<15} {wsp_wer*100:>7.1f}%  {wsp_cer*100:>7.1f}%  "
              f"{df['whisper_ms'].mean():>9.0f}ms")
        print(f"{'─'*72}")

        df["wav2vec2_wer"] = df.apply(
            lambda r: compute_metrics([r["ground_truth"]], [r["wav2vec2_transcript"]])[0]
            if r["ground_truth"] else float("nan"),
            axis=1,
        ).round(3)
        df["whisper_wer"] = df.apply(
            lambda r: compute_metrics([r["ground_truth"]], [r["whisper_transcript"]])[0]
            if r["ground_truth"] else float("nan"),
            axis=1,
        ).round(3)
    else:
        print("\n[INFO] No ground-truth labels matched — WER/CER skipped.")

    # ── Save CSV ───────────────────────────────────────────────────────────
    out_path = PROJECT_ROOT / "transcription_results.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"Results saved → {out_path}")
    print(f"\nSaved to: {out_path}")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM 4 — GRADIO DEMO WITH DROPDOWN (NO MICROPHONE)
# ═══════════════════════════════════════════════════════════════════════════════

def launch_gradio(
    audio_files: list[Path],
    processor,
    w2v_model,
    whisper_model,
    share: bool = True,
    port: int = 7860,
):
    """
    Gradio interface: dropdown of local audio files → side-by-side transcripts.
    No microphone recording.
    """
    import gradio as gr

    # Only show max 50 files in the dropdown to keep it manageable
    dropdown_files = audio_files[:50]
    file_map       = {p.name: p for p in dropdown_files}
    file_names     = list(file_map.keys())

    def transcribe_file(filename: str) -> tuple[str, str, str]:
        if not filename:
            return "", "", ""
        path  = file_map[filename]
        audio, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)

        w2v_text = transcribe_wav2vec(audio, processor, w2v_model, sr=sr)
        wsp_text = transcribe_whisper(audio, whisper_model, sr=sr)

        # Determine ground-truth from segments.csv
        gt = load_ground_truth(DATASET_DIR)
        ref = lookup_ground_truth(path, gt) or "—"

        return w2v_text, wsp_text, ref

    demo = gr.Interface(
        fn=transcribe_file,
        inputs=gr.Dropdown(
            choices=file_names,
            label="Select a sample audio file from the dataset",
            value=file_names[0] if file_names else None,
        ),
        outputs=[
            gr.Textbox(label="🤖  Wav2Vec2-XLSR-53-Arabic Transcript", rtl=True, lines=3),
            gr.Textbox(label="🎙️  Whisper-small Arabic Transcript",    rtl=True, lines=3),
            gr.Textbox(label="📝  Ground-Truth Reference",              rtl=True, lines=3),
        ],
        title="🕌 Arabic ASR — Dataset Sample Tester",
        description=(
            "Pick any audio file from the local dataset to compare **Wav2Vec2-XLSR-53-Arabic** "
            "vs **Whisper-small**. No microphone needed — uses existing recordings."
        ),
        article=(
            "**Model 1**: `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` — "
            "pre-trained on 300h+ Arabic speech (CommonVoice, MGB, etc.)  \n"
            "**Model 2**: `openai/whisper-small` — multilingual, forced to Arabic  \n"
            f"**Device**: {'CUDA – ' + torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}"
        ),
        flagging_mode="never",
        theme=gr.themes.Soft(),
        css=".output-textbox textarea { direction: rtl !important; }",
    )

    print(f"\n{'═'*64}")
    print("GRADIO DEMO LAUNCHING")
    print(f"  Files in dropdown : {len(file_names)}")
    print(f"  URL               : http://localhost:{port}")
    print(f"  Share             : {share}")
    print(f"{'═'*64}\n")

    demo.launch(server_name="0.0.0.0", server_port=port, share=share)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Arabic ASR Pipeline (Wav2Vec2 + Whisper)")
    parser.add_argument("--dataset-dir",  type=str,  default=str(DATASET_DIR))
    parser.add_argument("--n-files",      type=int,  default=20,
                        help="Number of files to run inference on (default 20)")
    parser.add_argument("--no-gradio",    action="store_true", help="Skip Gradio launch")
    parser.add_argument("--demo-only",    action="store_true", help="Skip inference, launch Gradio")
    parser.add_argument("--share",        action="store_true", help="Create public Gradio link")
    parser.add_argument("--port",         type=int,  default=7860)
    args = parser.parse_args()

    print("\n" + "═"*64)
    print("ARABIC ASR PIPELINE  —  Pretrained Model Edition")
    print("═"*64)
    print(f"  Device  : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    print(f"  Dataset : {args.dataset_dir}")
    print(f"  Files   : {args.n_files}")
    print("═"*64 + "\n")

    # ── Step 1: Load models ─────────────────────────────────────────────────
    print("STEP 1: Loading pretrained models …")
    processor, w2v_model = load_wav2vec2()
    whisper_model        = load_whisper()

    # ── Step 2: Scan audio files ────────────────────────────────────────────
    print("\nSTEP 2: Scanning dataset folder …")
    audio_files = scan_audio_files(args.dataset_dir)
    if not audio_files:
        logger.error("No audio files found. Exiting.")
        sys.exit(1)

    # ── Step 3 (for inference path): Load ground-truth labels ───────────────
    print("\nSTEP 3: Loading ground-truth labels …")
    gt = load_ground_truth(Path(args.dataset_dir))

    df = pd.DataFrame()
    if not args.demo_only:
        # ── Step 2+3+4: Run inference + WER ─────────────────────────────────
        df = run_inference(
            audio_files, processor, w2v_model, whisper_model, gt,
            n_files=args.n_files,
        )
        print("\nFirst 5 rows of results table:")
        print(df[["file", "wav2vec2_transcript", "whisper_transcript", "ground_truth"]].head().to_string())

    # ── Step 5: Gradio demo ─────────────────────────────────────────────────
    if not args.no_gradio:
        print("\nSTEP 7: Launching Gradio demo …")
        launch_gradio(audio_files, processor, w2v_model, whisper_model,
                      share=args.share, port=args.port)


if __name__ == "__main__":
    main()

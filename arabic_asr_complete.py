#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arabic_asr_complete.py
═══════════════════════════════════════════════════════════════════════════════
Complete Arabic ASR Pipeline  —  7 Steps, No Microphone

STEP 1  Environment setup & imports
STEP 2  Scan local dataset (cutclipse dataset / segments.csv)
STEP 3  Load Whisper-small as zero-shot baseline
STEP 4  Fine-tune Wav2Vec2-XLSR-Arabic on local data using GPU (HF Trainer)
STEP 5  Inference function for fine-tuned Wav2Vec2
STEP 6  Full evaluation on validation set → WER / CER table + CSV
STEP 7  Gradio demo with dropdown (NO microphone)

Rules enforced:
  - No gr.Audio(source="microphone")
  - No HuggingFace streaming — local files only
  - freeze_feature_encoder() before fine-tuning
  - fp16=True  (RTX 4050)
  - load_best_model_at_end=True / metric = WER
  - Skip training if FINETUNED_PATH already contains a valid checkpoint

API compatibility:
  - transformers 5.x: freeze_feature_encoder (not freeze_feature_extractor)
  - transformers 5.x: no as_target_processor — use tokenizer directly
  - DataCollatorCTCWithPadding rebuilt for 5.x pad API

Usage:
    python arabic_asr_complete.py                # full run
    python arabic_asr_complete.py --eval-only    # skip training, just evaluate
    python arabic_asr_complete.py --no-gradio    # no Gradio at end
    python arabic_asr_complete.py --n-files 50   # limit val set to 50 files
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — ENVIRONMENT SETUP
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import csv
import glob
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
from jiwer import wer, cer
import gradio as gr

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16_000

# Project paths
PROJECT     = Path(r"D:\projects\Intelligent Audio Analysis System")
DATASET_DIR = PROJECT / "dataset" / "cutclipse dataset"
FINETUNED_PATH = str(PROJECT / "wav2vec2-finetuned" / "best")

# Base Wav2Vec2 model to fine-tune
W2V_MODEL_ID = "othrif/wav2vec2-large-xlsr-arabic"

print("=" * 64)
print("ARABIC ASR PIPELINE  —  Step 1: Environment")
print("=" * 64)
print(f"  Device      : {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU         : {torch.cuda.get_device_name(0)}")
print(f"  PyTorch     : {torch.__version__}")
import transformers
print(f"  Transformers: {transformers.__version__}")
print(f"  Dataset dir : {DATASET_DIR}")
print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — SCAN LOCAL DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 64)
print("STEP 2: Scanning local dataset")
print("=" * 64)

# ── 2a. Find all audio files ─────────────────────────────────────────────────
audio_files: list[Path] = []
for ext in ["*.wav", "*.mp3", "*.flac", "*.ogg"]:
    audio_files += [Path(p) for p in glob.glob(
        str(DATASET_DIR / "**" / ext), recursive=True
    )]
audio_files = sorted(audio_files)
print(f"Found {len(audio_files)} audio files in {DATASET_DIR}")

# Build a lookup: numeric_id → Path  (e.g. 22 → ARA NORM 00022.wav)
_wav_by_id: dict[int, Path] = {}
for p in audio_files:
    m = re.search(r"(\d+)", p.stem)
    if m:
        _wav_by_id[int(m.group(1))] = p


def _find_audio(sample_id: str) -> Optional[Path]:
    """Map a segments.csv ID string to the corresponding WAV file."""
    try:
        nid = int(sample_id)
    except ValueError:
        return None
    return _wav_by_id.get(nid)


# ── 2b. Load ground-truth labels (segments.csv) ──────────────────────────────
label_file: Optional[Path] = None

# Explicit check for segments.csv first
for candidate in [
    DATASET_DIR / "segments.csv",
    DATASET_DIR / "metadata.csv",
    DATASET_DIR / "labels.csv",
]:
    if candidate.exists():
        label_file = candidate
        break

# Generic search fallback
if label_file is None:
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.endswith((".tsv", ".csv", ".txt")) and any(
                kw in f.lower()
                for kw in ["transcript", "label", "meta", "segment", "text", "sentence"]
            ):
                label_file = Path(root) / f
                break
        if label_file:
            break

df_labels: Optional[pd.DataFrame] = None
if label_file:
    print(f"Found label file: {label_file}")
    sep = "\t" if str(label_file).endswith(".tsv") else ","
    df_labels = pd.read_csv(label_file, sep=sep, header=None,
                            encoding="utf-8-sig", dtype=str)
    # Assign column names based on number of columns
    if df_labels.shape[1] == 2:
        df_labels.columns = ["id", "sentence"]
    print(f"  Columns: {df_labels.columns.tolist()}")
    print(df_labels.head(3).to_string())
else:
    print("WARNING: No label file found. Inference-only mode (no WER).")

# ── 2c. Match audio → transcript pairs ───────────────────────────────────────
pairs: list[dict] = []

if df_labels is not None:
    for _, row in df_labels.iterrows():
        # ID-based match for segments.csv format
        sample_id = str(row.get("id", row.iloc[0])).strip()
        text      = str(row.get("sentence", row.iloc[-1])).strip()

        p = _find_audio(sample_id)
        if p is not None and text:
            pairs.append({"path": str(p), "sentence": text})

print(f"Matched {len(pairs)} audio-transcript pairs")
if pairs:
    for pair in pairs[:3]:
        print(f"  {os.path.basename(pair['path'])} => {pair['sentence'][:60]}")

# Fallback: audio-only (no WER)
if not pairs:
    pairs = [{"path": str(p), "sentence": ""} for p in audio_files]
    print(f"Using {len(pairs)} audio files without transcripts.")

# ── 2d. Train / Val split (90 / 10) ──────────────────────────────────────────
split       = max(1, int(len(pairs) * 0.9))
train_pairs = pairs[:split]
val_pairs   = pairs[split:]
print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")
print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — LOAD WHISPER-SMALL (BASELINE, NO RETRAINING)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 64)
print("STEP 3: Loading Whisper-small (zero-shot baseline)")
print("=" * 64)

whisper_processor = WhisperProcessor.from_pretrained("openai/whisper-small")
whisper_model     = (WhisperForConditionalGeneration
                     .from_pretrained("openai/whisper-small")
                     .to(DEVICE))
whisper_model.eval()
print("Whisper-small ready.\n")


def transcribe_whisper(audio_array: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    """Transcribe with Whisper forced to Arabic."""
    if sr != SAMPLE_RATE:
        audio_array = librosa.resample(audio_array, orig_sr=sr,
                                       target_sr=SAMPLE_RATE)
    audio_array = audio_array[: 30 * SAMPLE_RATE].astype(np.float32)
    inputs = whisper_processor(
        audio_array, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features.to(DEVICE)
    with torch.no_grad():
        ids = whisper_model.generate(
            inputs,
            language="ar",
            task="transcribe",
            forced_decoder_ids=None,
        )
    return whisper_processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — FINE-TUNE WAV2VEC2 ON LOCAL DATASET USING GPU
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 64)
print("STEP 4: Fine-tuning Wav2Vec2-XLSR-Arabic")
print("=" * 64)

# Parse CLI args early so training flags are available in Step 4
# (full _parse_args definition is below Step 6, but we call it here)
import sys as _sys
_psr = argparse.ArgumentParser(add_help=False)
_psr.add_argument("--n-files",          type=int,  default=None)
_psr.add_argument("--max-train-samples",type=int,  default=None)
_psr.add_argument("--eval-only",        action="store_true")
_psr.add_argument("--skip-training",    action="store_true")
_psr.add_argument("--no-gradio",        action="store_true")
_early_args, _ = _psr.parse_known_args()

has_transcripts = (
    bool(train_pairs)
    and bool(train_pairs[0].get("sentence", ""))
    and not _early_args.eval_only
    and not _early_args.skip_training
)

ft_processor: Optional[Wav2Vec2Processor] = None
ft_model:     Optional[Wav2Vec2ForCTC]    = None


def _normalize_text(text: str) -> str:
    """Light Arabic normalization for CTC targets."""
    # Remove diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]",
        "", text,
    )
    # Keep only Arabic chars + space
    text = re.sub(r"[^\u0600-\u06FF\s]", "", text)
    return " ".join(text.split()).strip()


# ── Check if fine-tuned model already saved ───────────────────────────────────
_ckpt_ready = (
    os.path.exists(FINETUNED_PATH)
    and os.path.exists(os.path.join(FINETUNED_PATH, "config.json"))
)

if _ckpt_ready:
    print(f"Fine-tuned model found at {FINETUNED_PATH}. Loading directly …")
    ft_processor = Wav2Vec2Processor.from_pretrained(FINETUNED_PATH)
    ft_model     = Wav2Vec2ForCTC.from_pretrained(FINETUNED_PATH).to(DEVICE)
    ft_model.eval()
    print("Fine-tuned model loaded.\n")

elif has_transcripts:
    # ── Load base model ───────────────────────────────────────────────────────
    print(f"Loading base model: {W2V_MODEL_ID}")
    ft_processor = Wav2Vec2Processor.from_pretrained(W2V_MODEL_ID)
    ft_model     = Wav2Vec2ForCTC.from_pretrained(
        W2V_MODEL_ID,
        ctc_loss_reduction="mean",
        pad_token_id=ft_processor.tokenizer.pad_token_id,
        ignore_mismatched_sizes=True,
    ).to(DEVICE)

    # Freeze CNN feature encoder (transformers 5.x API)
    if hasattr(ft_model, "freeze_feature_encoder"):
        ft_model.freeze_feature_encoder()
        print("Feature encoder frozen (freeze_feature_encoder).")
    elif hasattr(ft_model, "freeze_feature_extractor"):
        ft_model.freeze_feature_extractor()
        print("Feature encoder frozen (freeze_feature_extractor — legacy).")

    # ── Lazy audio dataset (avoids in-memory OOM for 22k+ files) ─────────────
    from torch.utils.data import Dataset as TorchDataset

    class ArabicSpeechDataset(TorchDataset):
        """Loads and processes audio on-the-fly; zero memory pre-allocation."""
        def __init__(self, samples: list[dict], proc: Wav2Vec2Processor):
            self.samples   = [s for s in samples if s.get("sentence", "")]
            self.processor = proc

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx: int) -> Optional[dict]:
            s = self.samples[idx]
            try:
                audio, _ = librosa.load(s["path"], sr=SAMPLE_RATE, mono=True)
            except Exception:
                return None
            audio = audio[: 30 * SAMPLE_RATE]
            text  = _normalize_text(s["sentence"])
            if not text:
                return None

            input_values = self.processor(
                audio, sampling_rate=SAMPLE_RATE
            ).input_values[0]
            labels = self.processor.tokenizer(text).input_ids
            return {"input_values": input_values, "labels": labels}

    # ── Data collator ─────────────────────────────────────────────────────────
    @dataclass
    class DataCollatorCTCWithPadding:
        """Pad input_values and labels to batch maximum lengths."""
        processor: Wav2Vec2Processor
        padding: Union[bool, str] = True

        def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
            # Filter None items that can arise from failed audio loads
            features = [f for f in features if f is not None]
            if not features:
                raise ValueError("Empty batch after filtering None items.")

            input_features = [{"input_values": f["input_values"]} for f in features]
            label_features = [{"input_ids":    f["labels"]}        for f in features]

            batch = self.processor.pad(
                input_features,
                padding=self.padding,
                return_tensors="pt",
            )
            labels_batch = self.processor.tokenizer.pad(
                label_features,
                padding=self.padding,
                return_tensors="pt",
            )
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch["attention_mask"].ne(1), -100
            )
            batch["labels"] = labels
            return batch

    data_collator = DataCollatorCTCWithPadding(processor=ft_processor, padding=True)

    # ── WER metric ────────────────────────────────────────────────────────────
    def _compute_metrics(pred):
        pred_ids  = np.argmax(pred.predictions, axis=-1)
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = ft_processor.tokenizer.pad_token_id

        pred_str  = ft_processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = ft_processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        score = wer(label_str, pred_str)
        print(f"  Eval WER: {score * 100:.2f}%")
        return {"wer": score}

    print(f"Building lazy datasets …")
    _train_data = train_pairs
    if _early_args.max_train_samples:
        _train_data = train_pairs[: _early_args.max_train_samples]
        print(f"  [--max-train-samples] Training limited to {len(_train_data)} samples")
    train_hf = ArabicSpeechDataset(_train_data, ft_processor)
    val_hf   = ArabicSpeechDataset(val_pairs,   ft_processor)
    print(f"  Train: {len(train_hf)}  |  Val: {len(val_hf)}")

    # ── TrainingArguments ─────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir                  = str(PROJECT / "wav2vec2-finetuned"),
        per_device_train_batch_size = 8,
        per_device_eval_batch_size  = 8,
        gradient_accumulation_steps = 2,
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        num_train_epochs            = 50,
        fp16                        = (DEVICE == "cuda"),
        learning_rate               = 3e-4,
        warmup_steps                = 500,
        weight_decay                = 0.005,
        save_total_limit            = 2,
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        logging_steps               = 10,
        report_to                   = "none",
        dataloader_num_workers      = 0,
        dataloader_pin_memory       = False,
    )

    trainer = Trainer(
        model           = ft_model,
        data_collator   = data_collator,
        args            = training_args,
        compute_metrics = _compute_metrics,
        train_dataset   = train_hf,
        eval_dataset    = val_hf,
    )

    print("Starting fine-tuning on GPU …")
    trainer.train()
    print("Fine-tuning complete!")

    # Save best model
    os.makedirs(FINETUNED_PATH, exist_ok=True)
    ft_model.save_pretrained(FINETUNED_PATH)
    ft_processor.save_pretrained(FINETUNED_PATH)
    print(f"Model saved to {FINETUNED_PATH}")
    ft_model.eval()

else:
    # No transcripts → load pretrained model as-is for inference
    print(f"No transcripts available. Loading pretrained {W2V_MODEL_ID} …")
    ft_processor = Wav2Vec2Processor.from_pretrained(W2V_MODEL_ID)
    ft_model     = Wav2Vec2ForCTC.from_pretrained(W2V_MODEL_ID).to(DEVICE)
    ft_model.eval()
    print("Pretrained model loaded (no fine-tuning performed).\n")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — INFERENCE FUNCTION FOR WAV2VEC2
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 64)
print("STEP 5: Wav2Vec2 inference function")
print("=" * 64)


def transcribe_wav2vec(audio_array: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    """Transcribe with fine-tuned (or pretrained) Wav2Vec2-XLSR-Arabic."""
    if sr != SAMPLE_RATE:
        audio_array = librosa.resample(audio_array, orig_sr=sr,
                                       target_sr=SAMPLE_RATE)
    audio_array = audio_array[: 30 * SAMPLE_RATE]

    inputs = ft_processor(
        audio_array,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        logits = ft_model(inputs.input_values.to(DEVICE)).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return ft_processor.batch_decode(pred_ids)[0].strip()


print("transcribe_wav2vec() ready.\n")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — FULL EVALUATION ON VALIDATION SET
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 64)
print("STEP 6: Evaluation on validation set")
print("=" * 64)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--n-files",          type=int,  default=None,
                   help="Limit val set to N files for fast evaluation")
    p.add_argument("--max-train-samples",type=int,  default=None,
                   help="Limit training set (e.g. 200 for a quick smoke test)")
    p.add_argument("--eval-only",        action="store_true",
                   help="Skip training, load existing model and evaluate")
    p.add_argument("--skip-training",    action="store_true",
                   help="Alias for --eval-only")
    p.add_argument("--no-gradio",        action="store_true")
    return p.parse_known_args()[0]


args = _parse_args()

_eval_set = val_pairs
if args.n_files:
    _eval_set = val_pairs[: args.n_files]

refs:      list[str] = []
w2v_hyps:  list[str] = []
wsp_hyps:  list[str] = []
result_rows: list[dict] = []

print(f"\nRunning inference on {len(_eval_set)} validation samples …\n")
print("=" * 75)

for i, sample in enumerate(_eval_set, 1):
    try:
        audio, sr = librosa.load(sample["path"], sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        print(f"[WARN] Could not load {sample['path']}: {e}")
        continue

    dur = len(audio) / SAMPLE_RATE

    t0       = time.time()
    w2v_text = transcribe_wav2vec(audio, sr)
    t1       = time.time()
    wsp_text = transcribe_whisper(audio, sr)
    t2       = time.time()

    ref = sample.get("sentence", "")
    refs.append(ref)
    w2v_hyps.append(w2v_text)
    wsp_hyps.append(wsp_text)

    result_rows.append({
        "file":         os.path.basename(sample["path"]),
        "duration_s":   round(dur, 1),
        "wav2vec2":     w2v_text,
        "whisper":      wsp_text,
        "reference":    ref,
        "wav2vec2_ms":  round((t1 - t0) * 1000),
        "whisper_ms":   round((t2 - t1) * 1000),
    })

    print(f"[{i:3d}/{len(_eval_set)}] {os.path.basename(sample['path'])}  ({dur:.1f}s)")
    print(f"  Wav2Vec2  ({result_rows[-1]['wav2vec2_ms']:>5}ms) : {w2v_text}")
    print(f"  Whisper   ({result_rows[-1]['whisper_ms']:>5}ms) : {wsp_text}")
    if ref:
        print(f"  Reference              : {ref}")
    print()

# ── Save CSV ──────────────────────────────────────────────────────────────────
df_results = pd.DataFrame(result_rows)
out_csv    = str(PROJECT / "transcription_results.csv")
df_results.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"Results saved to {out_csv}\n")

# ── WER / CER summary ─────────────────────────────────────────────────────────
_valid_refs = [(r, w, s) for r, w, s in zip(refs, w2v_hyps, wsp_hyps) if r.strip()]

if _valid_refs:
    _refs, _w2v, _wsp = zip(*_valid_refs)
    _refs = list(_refs);  _w2v = list(_w2v);  _wsp = list(_wsp)

    w2v_wer_score = wer(_refs, _w2v) * 100
    w2v_cer_score = cer(_refs, _w2v) * 100
    wsp_wer_score = wer(_refs, _wsp) * 100
    wsp_cer_score = cer(_refs, _wsp) * 100

    avg_w2v_ms = df_results["wav2vec2_ms"].mean()
    avg_wsp_ms = df_results["whisper_ms"].mean()

    print("=" * 56)
    print("           FINAL EVALUATION RESULTS")
    print("=" * 56)
    print(f"  {'Model':<26} {'WER':>7}  {'CER':>7}  {'Avg ms':>8}")
    print(f"  {'-'*26}  {'-'*7}  {'-'*7}  {'-'*8}")
    print(f"  {'Wav2Vec2 (fine-tuned)':<26} {w2v_wer_score:>6.1f}%  {w2v_cer_score:>6.1f}%  {avg_w2v_ms:>7.0f}ms")
    print(f"  {'Whisper-small':<26} {wsp_wer_score:>6.1f}%  {wsp_cer_score:>6.1f}%  {avg_wsp_ms:>7.0f}ms")
    print("=" * 56)

    TARGET_WER = 20.0
    if w2v_wer_score <= TARGET_WER:
        print(f"\n  ✓ TARGET ACHIEVED: Wav2Vec2 WER {w2v_wer_score:.1f}% <= {TARGET_WER}%")
    else:
        print(f"\n  ✗ WER {w2v_wer_score:.1f}% — above {TARGET_WER}% target.")
        print("    Consider: more epochs, data augmentation, or beam-search decode.")
else:
    print("No reference transcripts in validation set. WER/CER skipped.")

# ── Full results table ────────────────────────────────────────────────────────
print("\nFull Results Table:")
print(df_results[["file", "duration_s", "wav2vec2", "whisper", "reference"]].to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — GRADIO DEMO (LOCAL FILES DROPDOWN, NO MICROPHONE)
# ─────────────────────────────────────────────────────────────────────────────
if not args.no_gradio:
    print("\n" + "=" * 64)
    print("STEP 7: Launching Gradio demo")
    print("=" * 64)

    # Build lookup: filename → pair dict (for reference text)
    file_lookup: dict[str, dict] = {
        os.path.basename(p["path"]): p for p in pairs
    }
    dropdown_choices = list(file_lookup.keys())[:50]

    def run_demo(filename: str):
        if not filename or filename not in file_lookup:
            return "No file selected.", "No file selected.", "—"

        sample    = file_lookup[filename]
        audio, sr = librosa.load(sample["path"], sr=SAMPLE_RATE, mono=True)

        t0       = time.time()
        w2v_text = transcribe_wav2vec(audio, sr)
        t1       = time.time()
        wsp_text = transcribe_whisper(audio, sr)
        t2       = time.time()

        ref = sample.get("sentence", "") or "No reference available"

        w2v_result = f"{w2v_text}\n\n[{round((t1-t0)*1000)}ms]"
        wsp_result = f"{wsp_text}\n\n[{round((t2-t1)*1000)}ms]"
        return w2v_result, wsp_result, ref

    demo = gr.Interface(
        fn      = run_demo,
        inputs  = gr.Dropdown(
            choices = dropdown_choices,
            label   = "Select audio file from dataset",
            value   = dropdown_choices[0] if dropdown_choices else None,
        ),
        outputs = [
            gr.Textbox(label="Wav2Vec2 Arabic Transcript (fine-tuned)", rtl=True, lines=3),
            gr.Textbox(label="Whisper-small Transcript",                rtl=True, lines=3),
            gr.Textbox(label="Reference Transcript (ground truth)",     rtl=True, lines=3),
        ],
        title       = "Arabic ASR — Local Dataset Tester",
        description = (
            "Select any audio file from the local cutclipse dataset.  \n"
            "Both models transcribe it side-by-side.  **No microphone used.**"
        ),
        article = (
            f"**Wav2Vec2**: `{W2V_MODEL_ID}` — fine-tuned on local data  \n"
            f"**Whisper**: `openai/whisper-small` — zero-shot Arabic  \n"
            f"**Device**: {DEVICE.upper()}"
            + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else "")
        ),
        flagging_mode = "never",
        theme         = gr.themes.Soft(),
    )

    print(f"  Dropdown files : {len(dropdown_choices)}")
    print(f"  URL            : http://localhost:7860")
    demo.launch(share=True, inbrowser=True)

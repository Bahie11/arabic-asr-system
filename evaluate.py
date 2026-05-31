#!/usr/bin/env python3
"""
evaluate.py — Evaluation pipeline for Arabic ASR model.

STEP 5: Computes WER, CER, and inference time on a validation subset.

Deliverable 4 of 6.

Usage:
    python evaluate.py --checkpoint models/checkpoints/arabic_asr_best.pt
    python evaluate.py --checkpoint models/checkpoints/arabic_asr_best.pt --max-samples 200
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from src.model import ArabicASR
from src.preprocessor import AudioPreprocessor, CharacterVocabulary
from src.local_dataset_loader import LocalDatasetLoader
from src.constants import SAMPLE_RATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Decoding helpers
# ─────────────────────────────────────────────────────────────────────────────

def greedy_ctc_decode(logits: torch.Tensor, vocab: CharacterVocabulary) -> str:
    """
    Greedy CTC decoding for a single sequence.
    logits: (T, vocab_size)
    """
    ids = logits.argmax(dim=-1).tolist()
    # Collapse repeats
    collapsed = [ids[0]]
    for t in ids[1:]:
        if t != collapsed[-1]:
            collapsed.append(t)
    # Remove blanks (index 0)
    no_blank = [t for t in collapsed if t != 0]
    return vocab.decode(torch.tensor(no_blank))


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    checkpoint: str,
    dataset_path: str = "dataset/cutclipse dataset",
    max_samples: int | None = 500,
    device_str: str = "auto",
    max_audio_len: int = 160_000,
):
    print("\n" + "═" * 64)
    print("STEP 5: EVALUATION — WER / CER / Inference Time")
    print("═" * 64)

    # ── Device ─────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info(f"Device: {device}")

    # ── Load checkpoint ─────────────────────────────────────────────────────
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Run train.py first to produce a checkpoint."
        )

    ckpt = torch.load(checkpoint, map_location=device)
    char2idx  = ckpt["char2idx"]
    idx2char  = ckpt["idx2char"]
    vocab_size = ckpt["vocab_size"]
    n_mels    = ckpt.get("n_mels", 80)
    epoch     = ckpt.get("epoch", "?")

    # Rebuild idx2char with int keys (JSON serializes keys as strings)
    idx2char_int = {int(k): v for k, v in idx2char.items()}

    vocab = CharacterVocabulary(char2idx=char2idx, idx2char=idx2char_int)
    logger.info(
        f"Checkpoint: epoch={epoch}, vocab_size={vocab_size}, "
        f"val_loss={ckpt.get('val_loss', '?'):.4f}"
    )

    model = ArabicASR(n_mels=n_mels, vocab_size=vocab_size).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("Model loaded successfully.")

    # ── Dataset ─────────────────────────────────────────────────────────────
    loader = LocalDatasetLoader(
        dataset_path=dataset_path,
        max_samples=max_samples,
        csv_filename="segments.csv",
    )
    loader.load_dataset()

    preprocessor = AudioPreprocessor(
        n_mels=n_mels, n_fft=400, hop_length=160,
        f_min=80, f_max=7600, sample_rate=SAMPLE_RATE,
    )

    # ── Inference loop ───────────────────────────────────────────────────────
    all_refs:   list[str] = []
    all_hyps:   list[str] = []
    inf_times:  list[float] = []
    found = 0

    for item in loader.metadata:
        audio_path = loader._find_audio_file(item["id"])
        if audio_path is None:
            continue

        audio = loader._load_audio_file(audio_path)
        if audio is None:
            continue

        audio = audio[:max_audio_len]
        mel = preprocessor.compute_mel_spectrogram(audio)            # (n_mels, T)
        mel_t = torch.from_numpy(mel).unsqueeze(0).permute(0, 2, 1) # (1, T, n_mels)
        mel_t = mel_t.to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(mel_t)   # (1, T, vocab_size)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        inf_times.append(elapsed_ms)

        hyp = greedy_ctc_decode(logits[0].cpu(), vocab)
        ref = preprocessor.normalize_arabic_text(item.get("text", ""))

        all_refs.append(ref)
        all_hyps.append(hyp)
        found += 1

    if found == 0:
        logger.error("No audio files found. Check dataset path.")
        return

    # ── Metrics ─────────────────────────────────────────────────────────────
    from jiwer import wer as jiwer_wer, cer as jiwer_cer

    try:
        overall_wer = jiwer_wer(all_refs, all_hyps)
    except Exception:
        overall_wer = float("nan")

    try:
        overall_cer = jiwer_cer(all_refs, all_hyps)
    except Exception:
        overall_cer = float("nan")

    avg_inf  = float(np.mean(inf_times))
    std_inf  = float(np.std(inf_times))

    print("\n" + "─" * 64)
    print("EVALUATION RESULTS")
    print("─" * 64)
    print(f"  Samples evaluated  : {found}")
    print(f"  Word Error Rate    : {overall_wer:.4f}  ({overall_wer*100:.1f}%)")
    print(f"  Char Error Rate    : {overall_cer:.4f}  ({overall_cer*100:.1f}%)")
    print(f"  Avg inference time : {avg_inf:.1f} ms  (std={std_inf:.1f} ms)")
    print(f"  Target WER goal    : < 25.0%")
    print("─" * 64)

    # ── Sample predictions ──────────────────────────────────────────────────
    print("\nSAMPLE PREDICTIONS (first 5):")
    print("─" * 64)
    for i in range(min(5, len(all_refs))):
        print(f"  REF  : {all_refs[i]}")
        print(f"  PRED : {all_hyps[i]}")
        try:
            s_wer = jiwer_wer([all_refs[i]], [all_hyps[i]])
            s_cer = jiwer_cer([all_refs[i]], [all_hyps[i]])
            print(f"  WER={s_wer:.3f}  CER={s_cer:.3f}")
        except Exception:
            pass
        print()

    # ── Save results ─────────────────────────────────────────────────────────
    results = {
        "checkpoint":     checkpoint,
        "samples":        found,
        "wer":            overall_wer,
        "cer":            overall_cer,
        "avg_inf_ms":     avg_inf,
        "std_inf_ms":     std_inf,
        "target_wer_met": overall_wer < 0.25,
        "target_inf_met": avg_inf < 100.0,
    }

    out_path = os.path.join(
        os.path.dirname(checkpoint), "evaluation_results.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved → {out_path}")

    print("\n" + "═" * 64)
    print("✓ STEP 5 complete — evaluation finished")
    print("═" * 64)

    return results


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arabic ASR Evaluation")
    parser.add_argument(
        "--checkpoint", type=str,
        default="models/checkpoints/arabic_asr_best.pt",
        help="Path to trained model checkpoint"
    )
    parser.add_argument("--dataset-path", type=str,
                        default="dataset/cutclipse dataset")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    evaluate(
        checkpoint=args.checkpoint,
        dataset_path=args.dataset_path,
        max_samples=args.max_samples,
        device_str=args.device,
    )

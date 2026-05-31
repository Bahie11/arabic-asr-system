#!/usr/bin/env python3
"""
train.py — End-to-end training pipeline for Arabic ASR.

STEP 1: Dataset loading from local cutclipse dataset (WAV + segments.csv)
STEP 2: Audio preprocessing → log-mel spectrograms
STEP 3: CNN + BiLSTM model (n_mels=80, vocab from dataset)
STEP 4: Training with CTC loss, AdamW, ReduceLROnPlateau, early stopping

Deliverable 3 of 6.

Usage:
    python train.py                                    # default settings
    python train.py --epochs 30 --batch-size 16        # full run
    python train.py --max-samples 100 --epochs 2       # quick smoke-test
    python train.py --dataset-path "dataset/cutclipse dataset"
"""

import argparse
import os
import sys
import json
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from src.model import ArabicASR
from src.preprocessor import AudioPreprocessor, CharacterVocabulary
from src.local_dataset_loader import LocalDatasetLoader
from src.constants import SAMPLE_RATE

warnings.filterwarnings("ignore", category=UserWarning)

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 + 2: Dataset — loads audio + builds mel-spectrograms on the fly
# ═══════════════════════════════════════════════════════════════════════════════

class ArabicASRDataset(Dataset):
    """
    PyTorch Dataset for the cutclipse local Arabic speech corpus.

    Reads audio files listed in segments.csv, computes mel-spectrograms
    on-the-fly, and encodes transcriptions with a CharacterVocabulary.

    Args:
        loader:       LocalDatasetLoader with metadata already loaded
        preprocessor: AudioPreprocessor instance
        vocab:        CharacterVocabulary for text encoding
        max_audio_len: Max audio samples (clips longer audio, prevents OOM)
    """

    def __init__(
        self,
        loader: "LocalDatasetLoader",
        preprocessor: AudioPreprocessor,
        vocab: CharacterVocabulary,
        max_audio_len: int = 160_000,  # 10 s @ 16 kHz
    ):
        self.loader = loader
        self.preprocessor = preprocessor
        self.vocab = vocab
        self.max_audio_len = max_audio_len
        self.samples = list(loader.metadata)   # list of {id, text}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        audio_path = self.loader._find_audio_file(item["id"])

        if audio_path is None:
            # Return a minimal dummy sample so DataLoader doesn't crash
            logger.debug(f"Audio not found for id={item['id']}, using silence")
            audio = np.zeros(16000, dtype=np.float32)
        else:
            audio = self.loader._load_audio_file(audio_path)
            if audio is None:
                audio = np.zeros(16000, dtype=np.float32)

        # Clip to max length
        audio = audio[: self.max_audio_len]

        # Mel spectrogram  →  (n_mels, time_frames)
        mel = self.preprocessor.compute_mel_spectrogram(audio)  # np (n_mels, T)
        mel_tensor = torch.from_numpy(mel)  # (n_mels, T)

        # Text → indices
        text = item.get("text", "")
        normalized = self.preprocessor.normalize_arabic_text(text)
        encoded = self.vocab.encode(normalized)  # torch.LongTensor

        if len(encoded) == 0:
            encoded = torch.zeros(1, dtype=torch.long)

        return {
            "mel": mel_tensor,          # (n_mels, T) — variable T
            "mel_len": mel_tensor.shape[1],
            "text": encoded,            # (S,)
            "text_len": len(encoded),
            "raw_text": normalized,
        }


def collate_fn(batch):
    """Pad mel-spectrograms and texts to batch-maximum lengths."""
    n_mels = batch[0]["mel"].shape[0]
    max_mel = max(b["mel_len"] for b in batch)
    max_txt = max(b["text_len"] for b in batch)

    mel_batch   = torch.zeros(len(batch), n_mels, max_mel)
    txt_batch   = torch.zeros(len(batch), max_txt, dtype=torch.long)
    mel_lens    = torch.tensor([b["mel_len"] for b in batch], dtype=torch.long)
    txt_lens    = torch.tensor([b["text_len"] for b in batch], dtype=torch.long)
    raw_texts   = [b["raw_text"] for b in batch]

    for i, b in enumerate(batch):
        T = b["mel_len"]
        mel_batch[i, :, :T] = b["mel"]
        S = b["text_len"]
        txt_batch[i, :S] = b["text"]

    return {
        "mel":      mel_batch,    # (B, n_mels, T)
        "mel_len":  mel_lens,
        "text":     txt_batch,
        "text_len": txt_lens,
        "raw_text": raw_texts,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 + 4: Vocabulary builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_vocab(metadata, preprocessor, n_samples=500) -> CharacterVocabulary:
    """Build character vocabulary from dataset metadata."""
    chars: set = set()
    for i, item in enumerate(metadata):
        if i >= n_samples:
            break
        text = preprocessor.normalize_arabic_text(item.get("text", ""))
        chars.update(c for c in text if c != " ")

    char_list = sorted(chars)
    char2idx = {c: idx + 1 for idx, c in enumerate(char_list)}   # 0 = CTC blank
    char2idx[" "] = len(char2idx) + 1
    idx2char = {v: k for k, v in char2idx.items()}
    idx2char[0] = "<blank>"

    vocab = CharacterVocabulary(char2idx=char2idx, idx2char=idx2char)
    logger.info(f"Vocabulary: {vocab.size} tokens  (incl. blank + space)")
    return vocab


# ═══════════════════════════════════════════════════════════════════════════════
# Training helpers
# ═══════════════════════════════════════════════════════════════════════════════

def greedy_decode(logits: torch.Tensor, vocab: CharacterVocabulary) -> list[str]:
    """
    Greedy CTC decoding.
    logits: (B, T, vocab_size) — log-softmax output
    """
    pred_ids = logits.argmax(dim=-1)  # (B, T)
    results = []
    for seq in pred_ids:
        seq = seq.tolist()
        # collapse repeated tokens
        collapsed = [seq[0]]
        for tok in seq[1:]:
            if tok != collapsed[-1]:
                collapsed.append(tok)
        # remove blanks
        no_blank = [t for t in collapsed if t != 0]
        results.append(vocab.decode(torch.tensor(no_blank)))
    return results


def compute_wer(refs: list[str], hyps: list[str]) -> float:
    """Simple WER: word-level edit distance / word count."""
    from jiwer import wer as jiwer_wer
    if not refs or all(r == "" for r in refs):
        return 1.0
    try:
        return jiwer_wer(refs, hyps)
    except Exception:
        return 1.0


def save_training_curves(
    train_losses, val_losses, val_wers, lrs, save_path: str
):
    """Save training curves as PNG."""
    epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, train_losses, "b-o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, val_losses,   "r-o", markersize=3, label="Val Loss")
    axes[0].set_title("CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_wers, "g-o", markersize=3, label="Val WER")
    axes[1].set_title("Word Error Rate")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, lrs, "m-o", markersize=3, label="LR")
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_yscale("log")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()
    logger.info(f"Training curves saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main training loop
# ═══════════════════════════════════════════════════════════════════════════════

def train(
    dataset_path: str = "dataset/cutclipse dataset",
    config_path: str = "configs/config.yaml",
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    val_split: float = 0.2,
    max_samples: int | None = None,
    device_str: str = "auto",
    checkpoint_dir: str = "models/checkpoints",
    log_dir: str = "logs",
    vocab_samples: int = 500,
    max_audio_len: int = 160_000,
    num_workers: int = 0,
):
    # ── Device ─────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Directories ────────────────────────────────────────────────────────
    os.makedirs(checkpoint_dir, exist_ok=True)
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    run_log_dir = os.path.join(log_dir, run_ts)
    os.makedirs(run_log_dir, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Load dataset
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 64)
    print("STEP 1: DATASET LOADING")
    print("═" * 64)

    loader = LocalDatasetLoader(
        dataset_path=dataset_path,
        max_samples=max_samples,
        csv_filename="segments.csv",
    )
    loader.load_dataset()
    total_samples = len(loader)
    logger.info(f"Total samples in metadata: {total_samples:,}")

    # Preview
    logger.info("Preview of first 3 samples:")
    loader.preview_samples(n=3)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Preprocessing + Vocabulary
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 64)
    print("STEP 2: PREPROCESSING")
    print("═" * 64)

    preprocessor = AudioPreprocessor(
        n_mels=80,
        n_fft=400,
        hop_length=160,
        f_min=80,
        f_max=7600,
        sample_rate=SAMPLE_RATE,
    )
    vocab = build_vocab(loader.metadata, preprocessor, n_samples=vocab_samples)

    # ── Dataset split ──────────────────────────────────────────────────────
    full_ds = ArabicASRDataset(
        loader=loader,
        preprocessor=preprocessor,
        vocab=vocab,
        max_audio_len=max_audio_len,
    )
    n_val  = max(1, int(len(full_ds) * val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    logger.info(f"Train: {n_train}  |  Val: {n_val}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Quick spectrogram shape check
    sample_batch = next(iter(train_loader))
    logger.info(
        f"Batch mel shape : {sample_batch['mel'].shape}  "
        f"(B, n_mels={preprocessor.n_mels}, T)"
    )

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Model
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 64)
    print("STEP 3: MODEL ARCHITECTURE")
    print("═" * 64)

    model = ArabicASR(n_mels=80, vocab_size=vocab.size).to(device)
    total_p, trainable_p = model.count_parameters()
    logger.info(f"Vocab size         : {vocab.size}")
    logger.info(f"Total parameters   : {total_p:,}")
    logger.info(f"Trainable params   : {trainable_p:,}")
    assert total_p < 50_000_000, f"Model too large: {total_p:,}"

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4: Training
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 64)
    print("STEP 4: TRAINING")
    print("═" * 64)

    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    optimizer   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler   = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    best_val_loss   = float("inf")
    patience_ctr    = 0
    train_losses, val_losses, val_wers, lrs = [], [], [], []

    best_ckpt_path = os.path.join(checkpoint_dir, "arabic_asr_best.pt")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # ── Train ──────────────────────────────────────────────────────
        model.train()
        epoch_loss  = 0.0
        n_batches   = 0

        for batch in train_loader:
            mel       = batch["mel"].to(device)           # (B, n_mels, T)
            mel_len   = batch["mel_len"].to(device)        # (B,)
            targets   = batch["text"].to(device)           # (B, S)
            tgt_len   = batch["text_len"].to(device)       # (B,)

            # Model expects (B, T, n_mels)
            mel_t = mel.permute(0, 2, 1)                  # (B, T, n_mels)

            optimizer.zero_grad()
            logits = model(mel_t, mel_len)                 # (B, T, vocab)
            logits_ctc = logits.permute(1, 0, 2)           # (T, B, vocab) for CTC

            # CTC needs input_lengths ≡ time dimension after model
            # No pooling → ctc_input_lengths == mel_len
            loss = ctc_loss_fn(logits_ctc, targets, mel_len, tgt_len)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches  += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # ── Validate ───────────────────────────────────────────────────
        model.eval()
        val_loss_total = 0.0
        val_n          = 0
        all_refs, all_hyps = [], []

        with torch.no_grad():
            for batch in val_loader:
                mel     = batch["mel"].to(device)
                mel_len = batch["mel_len"].to(device)
                targets = batch["text"].to(device)
                tgt_len = batch["text_len"].to(device)

                mel_t  = mel.permute(0, 2, 1)
                logits = model(mel_t, mel_len)

                logits_ctc = logits.permute(1, 0, 2)
                loss = ctc_loss_fn(logits_ctc, targets, mel_len, tgt_len)

                if torch.isfinite(loss):
                    val_loss_total += loss.item()
                    val_n          += 1

                # Greedy decode for WER
                hyps = greedy_decode(logits.cpu(), vocab)
                refs = batch["raw_text"]
                all_refs.extend(refs)
                all_hyps.extend(hyps)

        avg_val_loss = val_loss_total / max(val_n, 1)
        epoch_wer    = compute_wer(all_refs, all_hyps)
        current_lr   = optimizer.param_groups[0]["lr"]

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_wers.append(epoch_wer)
        lrs.append(current_lr)

        elapsed = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={avg_train_loss:.4f}  "
            f"val_loss={avg_val_loss:.4f}  "
            f"val_WER={epoch_wer:.4f}  "
            f"lr={current_lr:.2e}  "
            f"({elapsed:.1f}s)"
        )

        scheduler.step(avg_val_loss)

        # ── Checkpoint ─────────────────────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_ctr  = 0
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimizer.state_dict(),
                    "val_loss":    avg_val_loss,
                    "val_wer":     epoch_wer,
                    "vocab_size":  vocab.size,
                    "char2idx":    vocab.char2idx,
                    "idx2char":    vocab.idx2char,
                    "n_mels":      80,
                },
                best_ckpt_path,
            )
            logger.info(f"  ✓ Best model saved → {best_ckpt_path}")
        else:
            patience_ctr += 1
            if patience_ctr >= early_stopping_patience:
                logger.info(
                    f"Early stopping triggered after {epoch} epochs "
                    f"(patience={early_stopping_patience})"
                )
                break

    # ── Post-training ──────────────────────────────────────────────────────
    print("\n" + "═" * 64)
    print("TRAINING COMPLETE")
    print("═" * 64)
    logger.info(f"Best val loss : {best_val_loss:.4f}")
    logger.info(f"Best val WER  : {min(val_wers):.4f}")
    logger.info(f"Checkpoint    : {best_ckpt_path}")

    # Save training curves
    curves_path = os.path.join(run_log_dir, "training_curves.png")
    save_training_curves(train_losses, val_losses, val_wers, lrs, curves_path)

    # Save metrics JSON
    metrics = {
        "train_losses":    train_losses,
        "val_losses":      val_losses,
        "val_wers":        val_wers,
        "best_val_loss":   best_val_loss,
        "best_val_wer":    min(val_wers),
        "epochs_trained":  len(train_losses),
        "vocab_size":      vocab.size,
        "total_params":    total_p,
        "device":          str(device),
    }
    metrics_path = os.path.join(run_log_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics       : {metrics_path}")

    logger.info("\n" + "═" * 64)
    logger.info("SUMMARY")
    logger.info("═" * 64)
    logger.info(f"  Dataset path    : {dataset_path}")
    logger.info(f"  Samples trained : {n_train}")
    logger.info(f"  Samples val     : {n_val}")
    logger.info(f"  Vocab size      : {vocab.size}")
    logger.info(f"  Model params    : {total_p:,}")
    logger.info(f"  Best val loss   : {best_val_loss:.4f}")
    logger.info(f"  Best val WER    : {min(val_wers):.4f}")
    logger.info(f"  Checkpoint      : {best_ckpt_path}")
    logger.info(f"  Curves saved    : {curves_path}")

    return best_ckpt_path, metrics


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arabic ASR Training")
    parser.add_argument("--dataset-path", type=str,
                        default="dataset/cutclipse dataset")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    train(
        dataset_path=args.dataset_path,
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        max_samples=args.max_samples,
        device_str=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        num_workers=args.num_workers,
    )

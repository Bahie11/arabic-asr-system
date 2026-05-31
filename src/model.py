"""
CNN + Bidirectional LSTM Hybrid Model for Arabic ASR with CTC Loss.

Architecture:
- Input: Log-mel spectrogram (batch, time, n_mels=80)
- CNN Block: 2x Conv1D (256 filters, kernel=3, ReLU, BatchNorm, Dropout=0.2)
  NOTE: No max-pooling — time dimension preserved so CTC input_lengths = mel frame count
- LSTM Block: 2x Bidirectional LSTM (256 units, dropout=0.3) → 512 features
- Output: Linear(512 → vocab_size)  [log_softmax applied for CTC]

Parameters: ~10M  (target: <50M)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class ArabicASR(nn.Module):
    """
    CNN + BiLSTM model for Arabic Automatic Speech Recognition.
    Uses CTC (Connectionist Temporal Classification) loss for training.
    Time dimension is NOT reduced by pooling → input_lengths == mel frame lengths.
    """

    def __init__(
        self,
        n_mels: int = 80,
        vocab_size: int = 101,
        cnn_filters: int = 256,
        cnn_kernel: int = 3,
        cnn_dropout: float = 0.2,
        lstm_units: int = 256,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.3,
    ):
        """
        Args:
            n_mels:      Number of mel frequency bins (input feature size)
            vocab_size:  Output vocabulary size (including CTC blank at index 0)
            cnn_filters: Number of Conv1D filters
            cnn_kernel:  CNN kernel size
            cnn_dropout: Dropout rate after each CNN layer
            lstm_units:  LSTM hidden size (output = lstm_units * 2 for BiLSTM)
            lstm_layers: Number of BiLSTM layers
            lstm_dropout:Dropout between LSTM layers
        """
        super().__init__()

        self.n_mels = n_mels
        self.vocab_size = vocab_size
        self.cnn_filters = cnn_filters
        self.lstm_units = lstm_units
        self.lstm_layers = lstm_layers

        # ── CNN Block ──────────────────────────────────────────────────────────
        # Input:  (batch, n_mels, time)
        # Output: (batch, cnn_filters, time)   ← time UNCHANGED (no pooling)
        self.cnn = nn.Sequential(
            nn.Conv1d(n_mels, cnn_filters, kernel_size=cnn_kernel,
                      padding=cnn_kernel // 2),
            nn.BatchNorm1d(cnn_filters),
            nn.ReLU(),
            nn.Dropout(cnn_dropout),

            nn.Conv1d(cnn_filters, cnn_filters, kernel_size=cnn_kernel,
                      padding=cnn_kernel // 2),
            nn.BatchNorm1d(cnn_filters),
            nn.ReLU(),
            nn.Dropout(cnn_dropout),
        )

        # ── LSTM Block ─────────────────────────────────────────────────────────
        # Input:  (batch, time, cnn_filters)
        # Output: (batch, time, lstm_units * 2)
        self.lstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_units,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )

        # ── Output Projection ─────────────────────────────────────────────────
        self.fc = nn.Linear(lstm_units * 2, vocab_size)

        # ── CTC Loss (attached for convenience) ───────────────────────────────
        self.ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

        self._init_weights()

    # ── Weight initialisation ────────────────────────────────────────────────
    def _init_weights(self):
        """Xavier uniform for Conv1D; orthogonal for LSTM recurrent weights."""
        for module in self.cnn:
            if isinstance(module, nn.Conv1d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        for name, param in self.lstm.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    # ── Forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        x: torch.Tensor,
        input_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:             Mel-spectrogram (batch, time, n_mels)
            input_lengths: Actual frame counts per sample — NOT modified (no pooling).
                           Kept for API compatibility; pass to CTCLoss directly.
        Returns:
            Log-softmax logits (batch, time, vocab_size)
        """
        # (batch, time, n_mels) → (batch, n_mels, time)
        x = x.permute(0, 2, 1)

        # CNN: (batch, n_mels, time) → (batch, cnn_filters, time)
        x = self.cnn(x)

        # (batch, cnn_filters, time) → (batch, time, cnn_filters)
        x = x.permute(0, 2, 1)

        # LSTM: (batch, time, cnn_filters) → (batch, time, lstm_units*2)
        x, _ = self.lstm(x)

        # Output: (batch, time, vocab_size)
        x = self.fc(x)

        # Log-softmax for CTC
        x = F.log_softmax(x, dim=-1)

        return x

    # ── CTC Loss helper ──────────────────────────────────────────────────────
    def compute_ctc_loss(
        self,
        x: torch.Tensor,
        input_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convenience wrapper: run forward + CTC loss in one call.

        Args:
            x:              Mel-spectrograms (batch, time, n_mels)
            input_lengths:  Frame counts per sample (batch,)
            targets:        Encoded targets (batch, max_target_len) or 1-D concatenated
            target_lengths: Target lengths (batch,)
        Returns:
            Scalar CTC loss
        """
        logits = self.forward(x, input_lengths)                   # (B, T, V)
        logits_ctc = logits.permute(1, 0, 2)                      # (T, B, V)
        loss = self.ctc_loss(logits_ctc, targets.long(),
                             input_lengths, target_lengths)
        return loss

    # ── Utilities ────────────────────────────────────────────────────────────
    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def freeze_backbone(self):
        """Freeze CNN + LSTM (useful for fine-tuning output layer only)."""
        for param in list(self.cnn.parameters()) + list(self.lstm.parameters()):
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True


def create_model(config: dict) -> "ArabicASR":
    """
    Factory: create ArabicASR from a config dict.

    Expected keys (all optional, fall back to defaults):
        audio.n_mels, model.vocab_size, model.cnn_filters, model.cnn_kernel,
        model.cnn_dropout, model.lstm_units, model.lstm_layers, model.lstm_dropout
    """
    mc = config.get("model", {})
    model = ArabicASR(
        n_mels=config.get("audio", {}).get("n_mels", 80),
        vocab_size=mc.get("vocab_size", 101),
        cnn_filters=mc.get("cnn_filters", 256),
        cnn_kernel=mc.get("cnn_kernel", 3),
        cnn_dropout=mc.get("cnn_dropout", 0.2),
        lstm_units=mc.get("lstm_units", 256),
        lstm_layers=mc.get("lstm_layers", 2),
        lstm_dropout=mc.get("lstm_dropout", 0.3),
    )
    total, trainable = model.count_parameters()
    logger.info(f"Model created — {total:,} total params, {trainable:,} trainable")
    return model


# ── Quick self-test ──────────────────────────────────────────────────────────
def _smoke_test():
    print("=" * 60)
    print("MODEL ARCHITECTURE SMOKE TEST")
    print("=" * 60)

    model = ArabicASR(n_mels=80, vocab_size=101)
    total, trainable = model.count_parameters()
    print(f"\nArchitecture:\n{model}")
    print(f"\nTotal parameters    : {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    assert total < 50_000_000, f"Model too large! {total:,} params"

    # Forward pass
    B, T, M = 2, 200, 80
    dummy_input = torch.randn(B, T, M)
    input_lengths = torch.tensor([T, T - 30])

    logits = model(dummy_input, input_lengths)
    print(f"\nInput  shape : {dummy_input.shape}  (batch, time, n_mels)")
    print(f"Output shape : {logits.shape}  (batch, time, vocab_size)")
    assert logits.shape == (B, T, 101)

    # Check input_lengths NOT changed (no pooling)
    assert logits.shape[1] == T, "Time dim changed — pooling is active!"

    # CTC Loss
    target_lengths = torch.tensor([15, 12])
    targets = torch.randint(1, 100, (B, 15))
    loss = model.compute_ctc_loss(dummy_input, input_lengths, targets, target_lengths)
    print(f"CTC Loss     : {loss.item():.4f}")
    assert not torch.isnan(loss), "CTC loss is NaN!"

    print("\n✓ Smoke test passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _smoke_test()

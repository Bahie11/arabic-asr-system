"""
Evaluation module for Arabic ASR model with WER and CER metrics.
"""

import torch
import numpy as np
import logging
from typing import List, Dict, Tuple
from jiwer import wer as compute_wer, cer as compute_cer
from src.data_structures import EvaluationMetrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate Arabic ASR model performance."""
    
    def __init__(self, model, device: torch.device):
        """
        Initialize evaluator.
        
        Args:
            model: ArabicASR model
            device: Device (cuda or cpu)
        """
        self.model = model
        self.device = device
    
    def decode_predictions(self, logits: torch.Tensor, input_lengths: torch.Tensor) -> List[str]:
        """
        Decode model logits to text (greedy CTC decoding).
        
        Args:
            logits: Model output logits (batch_size, time_steps, vocab_size)
            input_lengths: Length of each sequence before padding (batch_size,)
        
        Returns:
            List of decoded strings
        """
        # Get predicted indices (argmax)
        predicted_indices = torch.argmax(logits, dim=-1)  # (batch_size, time_steps)
        
        predictions = []
        for i in range(predicted_indices.shape[0]):
            seq_len = input_lengths[i].item()
            indices = predicted_indices[i, :seq_len].cpu().numpy()
            
            # Remove CTC blank tokens (index 0)
            indices = [idx for idx in indices if idx != 0]
            
            # Convert to string (would need vocab to convert indices to characters)
            predictions.append(str(indices))
        
        return predictions
    
    def evaluate_batch(
        self,
        batch,
        vocab
    ) -> Dict[str, float]:
        """
        Evaluate a single batch.
        
        Args:
            batch: TrainingBatch object
            vocab: CharacterVocabulary for decoding
        
        Returns:
            Dictionary with metrics
        """
        self.model.eval()
        
        with torch.no_grad():
            # Move to device
            mel_specs = batch.mel_spectrograms.to(self.device)
            input_lengths = batch.input_lengths.to(self.device)
            
            # Forward pass
            logits = self.model(mel_specs, input_lengths)
            
            # Decode predictions
            batch_size = mel_specs.shape[0]
            predicted_texts = []
            
            for i in range(batch_size):
                # Greedy CTC decoding
                pred_indices = torch.argmax(logits[i], dim=-1)
                # Remove CTC blank and duplicates
                decoded = vocab.decode(pred_indices)
                predicted_texts.append(decoded)
            
            # Reference texts
            reference_texts = batch.target_texts
            
            # Compute metrics
            try:
                batch_wer = compute_wer(reference_texts, predicted_texts)
                batch_cer = compute_cer(reference_texts, predicted_texts)
            except Exception as e:
                logger.warning(f"Error computing WER/CER: {e}")
                batch_wer = 1.0
                batch_cer = 1.0
        
        return {
            'wer': batch_wer,
            'cer': batch_cer,
            'predictions': predicted_texts,
            'references': reference_texts
        }
    
    def evaluate_dataset(
        self,
        dataloader,
        vocab,
        max_batches: int = None
    ) -> EvaluationMetrics:
        """
        Evaluate model on entire dataset.
        
        Args:
            dataloader: Evaluation dataloader
            vocab: CharacterVocabulary for decoding
            max_batches: Maximum batches to evaluate (None for all)
        
        Returns:
            EvaluationMetrics object
        """
        self.model.eval()
        
        all_predictions = []
        all_references = []
        total_wer = 0.0
        total_cer = 0.0
        num_batches = 0
        total_samples = 0
        inference_times = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches and batch_idx >= max_batches:
                    break
                
                # Move to device
                mel_specs = batch.mel_spectrograms.to(self.device)
                input_lengths = batch.input_lengths.to(self.device)
                
                # Measure inference time
                import time
                start_time = time.time()
                
                # Forward pass
                logits = self.model(mel_specs, input_lengths)
                
                inference_time = (time.time() - start_time) / mel_specs.shape[0]
                inference_times.append(inference_time * 1000)  # Convert to ms
                
                # Decode predictions
                batch_size = mel_specs.shape[0]
                predicted_texts = []
                
                for i in range(batch_size):
                    # Greedy CTC decoding
                    pred_indices = torch.argmax(logits[i], dim=-1)
                    decoded = vocab.decode(pred_indices)
                    predicted_texts.append(decoded)
                
                # Reference texts
                reference_texts = batch.target_texts
                
                all_predictions.extend(predicted_texts)
                all_references.extend(reference_texts)
                
                # Compute batch metrics
                try:
                    batch_wer = compute_wer(reference_texts, predicted_texts)
                    batch_cer = compute_cer(reference_texts, predicted_texts)
                except Exception as e:
                    batch_wer = 1.0
                    batch_cer = 1.0
                
                total_wer += batch_wer
                total_cer += batch_cer
                num_batches += 1
                total_samples += batch_size
                
                logger.info(f"Batch {batch_idx + 1}: WER={batch_wer:.4f}, CER={batch_cer:.4f}")
        
        # Compute overall metrics
        avg_wer = total_wer / num_batches if num_batches > 0 else 1.0
        avg_cer = total_cer / num_batches if num_batches > 0 else 1.0
        avg_inference_time = np.mean(inference_times) if inference_times else 0.0
        
        metrics = EvaluationMetrics(
            wer=avg_wer,
            cer=avg_cer,
            inference_time_ms=avg_inference_time,
            num_samples=total_samples,
            predictions=all_predictions,
            references=all_references
        )
        
        return metrics
    
    def compare_predictions(
        self,
        predictions: List[str],
        references: List[str],
        num_samples: int = 5
    ) -> str:
        """
        Create human-readable comparison of predictions vs references.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            num_samples: Number of samples to display
        
        Returns:
            Formatted comparison string
        """
        comparison = "\n" + "=" * 80 + "\n"
        comparison += "PREDICTION vs REFERENCE COMPARISON\n"
        comparison += "=" * 80 + "\n\n"
        
        for i in range(min(num_samples, len(predictions))):
            comparison += f"Sample {i + 1}:\n"
            comparison += f"  Reference: {references[i]}\n"
            comparison += f"  Predicted: {predictions[i]}\n"
            
            # Compute sample-level metrics
            try:
                sample_wer = compute_wer([references[i]], [predictions[i]])
                sample_cer = compute_cer([references[i]], [predictions[i]])
                comparison += f"  WER: {sample_wer:.4f}, CER: {sample_cer:.4f}\n"
            except:
                pass
            
            comparison += "\n"
        
        return comparison


def main():
    """Test evaluator."""
    print("Evaluator module loaded successfully")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()

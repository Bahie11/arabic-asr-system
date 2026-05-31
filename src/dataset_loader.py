"""Dataset loading module for streaming Arabic speech data from HuggingFace."""

import logging
import time
from datasets import load_dataset
from typing import Optional, Iterator, Dict, Any, List
import numpy as np
from src.data_structures import AudioSample
from src.utils import compute_data_statistics

logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Loads Arabic speech datasets from HuggingFace in streaming mode.
    
    Streaming allows processing large datasets without downloading to disk.
    Supports retry logic and error handling for network issues.
    """
    
    def __init__(
        self,
        dataset_name: str = "mozilla-foundation/common_voice_13_0",
        language: str = "ar",
        split: str = "train",
        streaming: bool = True,
        max_samples: Optional[int] = None,
        timeout: int = 30,
        max_retries: int = 3
    ):
        """
        Initialize dataset loader.
        
        Args:
            dataset_name: HuggingFace dataset identifier
            language: Language code (e.g., 'ar' for Arabic)
            split: Dataset split (train/validation/test)
            streaming: If True, stream data without downloading
            max_samples: Maximum number of samples to load
            timeout: Timeout in seconds for dataset operations
            max_retries: Maximum retries on network failure
        """
        self.dataset_name = dataset_name
        self.language = language
        self.split = split
        self.streaming = streaming
        self.max_samples = max_samples
        self.timeout = timeout
        self.max_retries = max_retries
        self._dataset = None
        self._sample_count = 0
    
    def load_dataset(self) -> Iterator[Dict[str, Any]]:
        """
        Load dataset in streaming mode with retry logic.
        
        Returns:
            Iterator over dataset samples
        """
        for attempt in range(self.max_retries):
            try:
                logger.info(
                    f"Loading {self.dataset_name} ({self.language}/{self.split}) "
                    f"- streaming={self.streaming} - attempt {attempt+1}/{self.max_retries}"
                )
                
                # Load dataset from HuggingFace
                dataset = load_dataset(
                    self.dataset_name,
                    self.language,
                    split=self.split,
                    streaming=self.streaming,
                    trust_remote_code=True,
                    timeout=self.timeout
                )
                
                self._dataset = dataset
                logger.info(f"Dataset loaded successfully")
                
                # Apply max_samples limit if specified
                if self.max_samples is not None:
                    dataset = dataset.take(self.max_samples)
                
                return dataset
                
            except Exception as e:
                logger.warning(f"Attempt {attempt+1} failed: {e}")
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.info(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to load dataset after {self.max_retries} attempts")
                    raise
    
    def get_sample_statistics(self, num_samples: int = 10) -> Dict[str, Any]:
        """
        Get statistics about dataset samples (duration, text length).
        
        Args:
            num_samples: Number of samples to analyze
            
        Returns:
            Dictionary with statistics
        """
        dataset = self.load_dataset()
        
        durations = []
        text_lengths = []
        
        for i, sample in enumerate(dataset):
            if i >= num_samples:
                break
            
            audio_data = sample['audio']['array']
            duration = len(audio_data) / sample['audio']['sampling_rate']
            durations.append(duration)
            text_lengths.append(len(sample['sentence']))
        
        return {
            'avg_duration_seconds': sum(durations) / len(durations) if durations else 0,
            'max_duration_seconds': max(durations) if durations else 0,
            'min_duration_seconds': min(durations) if durations else 0,
            'avg_text_length': sum(text_lengths) / len(text_lengths) if text_lengths else 0,
            'num_samples_analyzed': len(durations)
        }
    
    def get_sample(self, index: int) -> AudioSample:
        """
        Get sample by index from dataset.
        
        Args:
            index: Sample index
        
        Returns:
            AudioSample object
        """
        dataset = self.load_dataset()
        sample = next(iter(dataset.skip(index)))
        
        audio = np.array(sample['audio']['array'], dtype=np.float32)
        duration = len(audio) / 16000.0
        
        return AudioSample(
            audio_array=audio,
            sample_rate=sample['audio']['sampling_rate'],
            transcription=sample['sentence'],
            duration_seconds=duration,
            source_dataset=self.dataset_name
        )
    
    def preview_samples(self, n: int = 5) -> List[AudioSample]:
        """
        Preview first N samples from dataset.
        
        Args:
            n: Number of samples to preview
        
        Returns:
            List of AudioSample objects
        """
        dataset = self.load_dataset()
        samples = []
        
        for i, sample in enumerate(dataset.take(n)):
            audio = np.array(sample['audio']['array'], dtype=np.float32)
            duration = len(audio) / 16000.0
            
            audio_sample = AudioSample(
                audio_array=audio,
                sample_rate=sample['audio']['sampling_rate'],
                transcription=sample['sentence'],
                duration_seconds=duration,
                source_dataset=self.dataset_name
            )
            samples.append(audio_sample)
            
            logger.info(
                f"Sample {i+1}: duration={duration:.2f}s, "
                f"text_len={len(sample['sentence'])}, "
                f"text={sample['sentence'][:50]}..."
            )
        
        return samples
    
    def get_batch(self, batch_size: int, start_idx: int = 0) -> List[AudioSample]:
        """
        Get batch of samples starting from index.
        
        Args:
            batch_size: Number of samples in batch
            start_idx: Starting index
        
        Returns:
            List of AudioSample objects
        """
        dataset = self.load_dataset()
        batch = []
        
        for i, sample in enumerate(dataset.skip(start_idx).take(batch_size)):
            audio = np.array(sample['audio']['array'], dtype=np.float32)
            duration = len(audio) / 16000.0
            
            audio_sample = AudioSample(
                audio_array=audio,
                sample_rate=sample['audio']['sampling_rate'],
                transcription=sample['sentence'],
                duration_seconds=duration,
                source_dataset=self.dataset_name
            )
            batch.append(audio_sample)
        
        return batch
    
    def __iter__(self):
        """Make dataset iterable for epoch iteration."""
        dataset = self.load_dataset()
        for sample in dataset:
            audio = np.array(sample['audio']['array'], dtype=np.float32)
            duration = len(audio) / 16000.0
            
            yield AudioSample(
                audio_array=audio,
                sample_rate=sample['audio']['sampling_rate'],
                transcription=sample['sentence'],
                duration_seconds=duration,
                source_dataset=self.dataset_name
            )


def main():
    """Test dataset loading."""
    loader = DatasetLoader(
        dataset_name="mozilla-foundation/common_voice_13_0",
        language="ar",
        split="train",
        streaming=True,
        max_samples=50
    )
    
    print("=" * 60)
    print("DATASET LOADING TEST")
    print("=" * 60)
    
    # Get statistics
    print("\nGetting dataset statistics...")
    stats = loader.get_sample_statistics(num_samples=10)
    print(f"Statistics: {stats}")
    
    # Preview samples
    print(f"\nPreviewing 3 samples...")
    samples = loader.preview_samples(n=3)
    
    print(f"\nLoaded {len(samples)} samples successfully!")
    for i, sample in enumerate(samples):
        print(f"  Sample {i+1}: {sample.duration_seconds:.2f}s, text: {sample.transcription[:50]}...")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()

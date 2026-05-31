import pytest
from src.dataset_loader import DatasetLoader


class TestDatasetLoader:
    
    def test_load_streaming_dataset_returns_iterable(self):
        """Test that dataset loader returns a streaming dataset."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=10
        )
        
        dataset = loader.load_dataset()
        
        # Check it's iterable
        assert hasattr(dataset, '__iter__'), "Dataset should be iterable"
        
        # Check we can get first sample
        first_sample = next(iter(dataset))
        assert 'audio' in first_sample, "Sample should contain 'audio' key"
        assert 'sentence' in first_sample, "Sample should contain 'sentence' key"
        assert isinstance(first_sample['audio']['array'], object), "Audio should have array"

    def test_dataset_respects_max_samples_limit(self):
        """Test that dataset respects max_samples parameter."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=5
        )
        
        dataset = loader.load_dataset()
        samples = list(dataset)
        
        assert len(samples) <= 5, "Should not exceed max_samples limit"

    def test_dataset_preserves_audio_sample_rate(self):
        """Test that audio sample rate is preserved."""
        loader = DatasetLoader(
            dataset_name="mozilla-foundation/common_voice_16_0",
            language="ar",
            split="train",
            streaming=True,
            max_samples=1
        )
        
        dataset = loader.load_dataset()
        first_sample = next(iter(dataset))
        
        assert first_sample['audio']['sampling_rate'] == 16000, "Sample rate should be 16000"

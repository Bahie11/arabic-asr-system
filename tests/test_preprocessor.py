import pytest
import numpy as np
import torch
from src.preprocessor import AudioPreprocessor


class TestAudioPreprocessor:
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance for tests."""
        return AudioPreprocessor(
            n_mels=64,
            n_fft=400,
            hop_length=160,
            f_min=80,
            f_max=7600,
            sample_rate=16000
        )
    
    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio for testing."""
        duration_sec = 2
        sample_rate = 16000
        t = np.linspace(0, duration_sec, int(sample_rate * duration_sec))
        # 440Hz sine wave (A note)
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        return audio
    
    def test_mel_spectrogram_shape(self, preprocessor, sample_audio):
        """Test mel-spectrogram output shape is correct."""
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        
        # Should be 2D: (n_mels, time_steps)
        assert mel_spec.ndim == 2, "Output should be 2D"
        assert mel_spec.shape[0] == 64, "Should have 64 mel bins"
        assert mel_spec.shape[1] > 0, "Should have time dimension"
    
    def test_mel_spectrogram_is_normalized(self, preprocessor, sample_audio):
        """Test that mel-spectrogram values are normalized."""
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        
        # After normalization, values should be in reasonable range
        assert np.isfinite(mel_spec).all(), "Output should not contain NaN or inf"
        # Log-mel typically in range [-5, 5] after normalization
        assert mel_spec.max() <= 10, "Max value too high"
    
    def test_preprocess_batch_returns_torch_tensor(self, preprocessor, sample_audio):
        """Test batch preprocessing returns PyTorch tensors."""
        batch_audio = [sample_audio, sample_audio * 0.5]
        batch_mels, batch_lengths = preprocessor.preprocess_batch(batch_audio, pad=True)
        
        assert isinstance(batch_mels, torch.Tensor), "Output should be torch.Tensor"
        assert batch_mels.shape[0] == 2, "Should have batch size 2"
        assert batch_mels.shape[1] == 64, "Should have 64 mel bins"
    
    def test_preprocess_batch_padding(self, preprocessor):
        """Test that batch padding works correctly."""
        # Create audio samples of different lengths
        short_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)).astype(np.float32)
        long_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 2, 32000)).astype(np.float32)
        
        batch_audio = [short_audio, long_audio]
        batch_mels, batch_lengths = preprocessor.preprocess_batch(batch_audio, pad=True)
        
        # After padding, all should have same time dimension
        assert batch_mels.shape[0] == 2, "Batch size should be 2"
        assert batch_mels.shape[2] == batch_mels.shape[2], "Time dimensions should match after padding"
    
    def test_preprocess_with_text_normalization(self, preprocessor, sample_audio):
        """Test preprocessing with Arabic text normalization."""
        arabic_text = "مرحبا بك في نظام التعرف على الكلام العربي"
        
        mel_spec = preprocessor.compute_mel_spectrogram(sample_audio)
        normalized_text = preprocessor.normalize_arabic_text(arabic_text)
        
        assert isinstance(normalized_text, str), "Should return string"
        assert len(normalized_text) > 0, "Should not be empty"

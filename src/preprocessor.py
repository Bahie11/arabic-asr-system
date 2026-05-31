"""Audio preprocessing module for mel-spectrogram computation and normalization."""

import numpy as np
import torch
import librosa
import re
import logging
from typing import List, Tuple, Optional, Dict
from src.data_structures import MelSpectrogram, CharacterVocabulary, TrainingBatch, AudioSample
from src.constants import ARABIC_CHARS, CTC_BLANK

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """
    Preprocesses raw audio into mel-spectrograms with normalization.
    
    Handles:
    - Mel-spectrogram computation with log scaling
    - Per-sample normalization (mean/std)
    - Batch processing with padding for variable-length sequences
    - Arabic text normalization for CTC targets
    """
    
    def __init__(
        self,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        f_min: float = 80,
        f_max: float = 7600,
        sample_rate: int = 16000
    ):
        """
        Initialize preprocessor with audio parameters.
        
        Args:
            n_mels: Number of mel frequency bins
            n_fft: FFT window size
            hop_length: Number of samples between frames
            f_min: Minimum frequency (Hz)
            f_max: Maximum frequency (Hz)
            sample_rate: Audio sample rate (Hz)
        """
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max
        self.sample_rate = sample_rate
    
    def compute_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Compute log-normalized mel-spectrogram from raw audio.
        
        Args:
            audio: Raw audio waveform (1D numpy array, float32)
            
        Returns:
            Mel-spectrogram (n_mels, n_frames) normalized to ~[-3, 3]
        """
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.f_min,
            fmax=self.f_max,
            power=2.0
        )
        
        # Log scaling
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize per sample (mean=0, std=1)
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-9)
        
        return mel_spec.astype(np.float32)
    
    def preprocess_batch(
        self,
        audio_list: List[np.ndarray],
        pad: bool = True,
        max_length: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess batch of audio samples into mel-spectrograms.
        
        Args:
            audio_list: List of raw audio waveforms
            pad: If True, pad all to same length; else keep variable length
            max_length: Maximum sequence length (in frames). If None, use batch max.
            
        Returns:
            Tuple of:
            - Mel-spectrogram batch (batch_size, n_mels, n_frames)
            - Sequence lengths (batch_size,)
        """
        mel_specs = []
        lengths = []
        
        for audio in audio_list:
            mel_spec = self.compute_mel_spectrogram(audio)
            mel_specs.append(mel_spec)
            lengths.append(mel_spec.shape[1])  # Time dimension
        
        # Determine max length
        if max_length is None:
            max_length = max(lengths)
        
        if pad:
            # Pad all to max_length
            padded_mels = np.zeros((len(mel_specs), self.n_mels, max_length), dtype=np.float32)
            for i, mel_spec in enumerate(mel_specs):
                padded_mels[i, :, :mel_spec.shape[1]] = mel_spec
            
            batch_tensor = torch.from_numpy(padded_mels)
        else:
            # Return as list of tensors (variable length)
            batch_tensor = [torch.from_numpy(mel_spec) for mel_spec in mel_specs]
        
        lengths_tensor = torch.tensor(lengths, dtype=torch.long)
        
        return batch_tensor, lengths_tensor
    
    def normalize_arabic_text(self, text: str) -> str:
        """
        Normalize Arabic text for CTC target processing.
        
        Args:
            text: Raw Arabic text
            
        Returns:
            Normalized text (lowercase, diacritics removed, normalized characters)
        """
        # Remove diacritical marks (tashkeel)
        arabic_diacritics = re.compile(
            r"""
            ّ    | # Tashdid
            َ    | # Fatha
            ً    | # Fathatan
            ُ    | # Damma
            ٌ    | # Dammatan
            ِ    | # Kasra
            ٍ    | # Kasratan
            ْ    | # Sukun
            ـ     # Tatweel
            """,
            re.VERBOSE
        )
        text = re.sub(arabic_diacritics, '', text)
        
        # Normalize character variations
        replacements = {
            'أ': 'ا',  # Alef with Madda → Alef
            'إ': 'ا',  # Alef with Hamza below → Alef
            'ى': 'ي',  # Alef Maksura → Yaa
            'ة': 'ه',  # Taa Marbuta → Haa
            'ؤ': 'و',  # Waw with Hamza → Waw
            'ئ': 'ي',  # Yaa with Hamza → Yaa
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove punctuation and extra whitespace
        text = re.sub(r'[^\u0600-\u06FF\s]', '', text)  # Keep only Arabic and spaces
        text = ' '.join(text.split())  # Normalize spaces
        
        return text.strip().lower()


class CharacterVocabulary:
    """Character-level vocabulary for Arabic ASR with CTC blank token."""
    
    @classmethod
    def from_dataset(cls, dataset_iterator, n_samples: int = 1000) -> 'CharacterVocabulary':
        """
        Build vocabulary from dataset samples.
        
        Args:
            dataset_iterator: Iterator over dataset samples with 'sentence' key
            n_samples: Number of samples to analyze
        
        Returns:
            CharacterVocabulary instance
        """
        chars = set()
        
        for i, sample in enumerate(dataset_iterator):
            if i >= n_samples:
                break
            
            text = sample.get('sentence', '')
            preprocessor = AudioPreprocessor()
            normalized_text = preprocessor.normalize_arabic_text(text)
            chars.update(normalized_text)
        
        # Remove spaces from character set, handle separately
        chars.discard(' ')
        
        # Create char2idx and idx2char mappings
        char_list = sorted(list(chars))
        char2idx = {char: idx + 1 for idx, char in enumerate(char_list)}  # +1 to leave 0 for CTC blank
        char2idx[' '] = len(char2idx) + 1  # Space at end
        
        idx2char = {idx: char for char, idx in char2idx.items()}
        idx2char[CTC_BLANK] = '<blank>'
        
        logger.info(f"Built vocabulary from {min(i+1, n_samples)} samples with {len(char2idx)} characters")
        
        return cls(char2idx=char2idx, idx2char=idx2char)
    
    def __init__(self, char2idx: Dict[str, int], idx2char: Dict[int, str]):
        """Initialize vocabulary with mappings."""
        self.char2idx = char2idx
        self.idx2char = idx2char
    
    @property
    def size(self) -> int:
        """Get vocabulary size including CTC blank."""
        return len(self.idx2char)
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to character indices."""
        indices = [self.char2idx.get(c, self.char2idx.get(' ', 0)) for c in text]
        return torch.tensor(indices, dtype=torch.long)
    
    def decode(self, indices: torch.Tensor) -> str:
        """Decode indices to text."""
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        text = ''.join(self.idx2char.get(idx, '') for idx in indices if idx != CTC_BLANK)
        return text


def preprocess_audio_samples(
    audio_samples: List[AudioSample],
    vocabulary: CharacterVocabulary,
    preprocessor: AudioPreprocessor,
    max_frames: Optional[int] = None,
) -> TrainingBatch:
    """
    Preprocess batch of AudioSample objects into TrainingBatch.
    
    Args:
        audio_samples: List of AudioSample objects
        vocabulary: CharacterVocabulary for encoding targets
        preprocessor: AudioPreprocessor for mel-spectrogram computation
        max_frames: Maximum frames (for padding). If None, use batch max.
    
    Returns:
        TrainingBatch with mel-spectrograms, lengths, and encoded targets
    """
    # Process audio to mel-spectrograms
    mel_specs = []
    input_lengths = []
    
    for sample in audio_samples:
        mel_spec = preprocessor.compute_mel_spectrogram(sample.audio_array)
        mel_specs.append(mel_spec)
        input_lengths.append(mel_spec.shape[1])
    
    # Determine max frames
    if max_frames is None:
        max_frames = max(input_lengths)
    
    # Pad mel-spectrograms
    batch_size = len(audio_samples)
    padded_mels = np.zeros((batch_size, preprocessor.n_mels, max_frames), dtype=np.float32)
    
    for i, mel_spec in enumerate(mel_specs):
        padded_mels[i, :, :mel_spec.shape[1]] = mel_spec
    
    mel_batch_tensor = torch.from_numpy(padded_mels)
    input_lengths_tensor = torch.tensor(input_lengths, dtype=torch.long)
    
    # Encode targets
    target_texts = []
    target_indices_list = []
    target_lengths = []
    
    for sample in audio_samples:
        # Normalize and encode text
        normalized_text = preprocessor.normalize_arabic_text(sample.transcription)
        target_texts.append(normalized_text)
        
        # Encode to indices
        encoded = vocabulary.encode(normalized_text)
        target_indices_list.append(encoded)
        target_lengths.append(len(encoded))
    
    # Pad target indices
    max_target_len = max(target_lengths) if target_lengths else 1
    target_indices_padded = np.zeros((batch_size, max_target_len), dtype=np.int64)
    
    for i, indices in enumerate(target_indices_list):
        target_indices_padded[i, :len(indices)] = indices.numpy()
    
    target_indices_tensor = torch.from_numpy(target_indices_padded)
    target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)
    
    # Create TrainingBatch
    batch = TrainingBatch(
        mel_spectrograms=mel_batch_tensor,
        input_lengths=input_lengths_tensor,
        target_texts=target_texts,
        target_indices=target_indices_tensor,
        target_lengths=target_lengths_tensor
    )
    
    return batch


def main():
    """Test audio preprocessing."""
    import sys
    sys.path.insert(0, '/mnt/d/projects/Intelligent Audio Analysis System')
    
    # Test AudioPreprocessor
    print("=" * 60)
    print("AUDIO PREPROCESSING TEST")
    print("=" * 60)
    
    preprocessor = AudioPreprocessor(n_mels=80, n_fft=400, hop_length=160)
    
    # Create dummy audio
    dummy_audio = np.random.randn(16000).astype(np.float32)  # 1 second at 16kHz
    
    # Compute mel-spectrogram
    mel_spec = preprocessor.compute_mel_spectrogram(dummy_audio)
    print(f"\nMel-spectrogram shape: {mel_spec.shape}")
    print(f"Mel-spectrogram stats: mean={mel_spec.mean():.4f}, std={mel_spec.std():.4f}")
    
    # Test text normalization
    test_text = "أهلا وسهلا بك في نظام التعرف على الكلام العربي"
    normalized = preprocessor.normalize_arabic_text(test_text)
    print(f"\nOriginal text: {test_text}")
    print(f"Normalized text: {normalized}")
    
    # Test batch processing
    batch_audio = [np.random.randn(16000).astype(np.float32) for _ in range(3)]
    batch_tensor, lengths = preprocessor.preprocess_batch(batch_audio)
    print(f"\nBatch tensor shape: {batch_tensor.shape}")
    print(f"Batch lengths: {lengths}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()

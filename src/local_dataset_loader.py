"""Local dataset loader for Arabic ASR with CSV metadata."""
import os
import csv
import numpy as np
import librosa
from typing import Optional, Dict, List, Any
from dataclasses import dataclass

from src.constants import SAMPLE_RATE
from src.data_structures import AudioSample


class LocalDatasetLoader:
    """Load Arabic speech data from local directory with CSV metadata."""
    
    def __init__(
        self,
        dataset_path: str,
        max_samples: Optional[int] = None,
        csv_filename: str = "segments.csv"
    ):
        """Initialize local dataset loader.
        
        Args:
            dataset_path: Path to directory containing audio files and metadata CSV
            max_samples: Maximum number of samples to load (None = all)
            csv_filename: Name of CSV metadata file
        """
        self.dataset_path = dataset_path
        self.max_samples = max_samples
        self.csv_filename = csv_filename
        self.metadata = []  # List of {'id': ..., 'text': ...}
        self.current_idx = 0
        self._load_metadata()
    
    def _load_metadata(self):
        """Load metadata from CSV file."""
        csv_path = os.path.join(self.dataset_path, self.csv_filename)
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        print(f"Loading metadata from: {csv_path}")
        
        self.metadata = []
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    self.metadata.append({
                        'id': row[0].strip(),
                        'text': row[1].strip()
                    })
        
        # Limit samples if requested
        if self.max_samples:
            self.metadata = self.metadata[:self.max_samples]
        
        print(f"[OK] Loaded {len(self.metadata)} metadata entries")
    
    def _find_audio_file(self, sample_id: str) -> Optional[str]:
        """Find audio file path for given sample ID."""
        # Normalise to bare integer string, then try all zero-pad widths
        try:
            numeric_id = int(sample_id)
        except (ValueError, TypeError):
            return None

        for pad in [5, 4, 6]:
            padded = str(numeric_id).zfill(pad)
            pattern = f"ARA NORM {padded}.wav"
            audio_path = os.path.join(self.dataset_path, pattern)
            if os.path.exists(audio_path):
                return audio_path

        return None
    
    def _load_audio_file(self, audio_path: str) -> Optional[np.ndarray]:
        """Load a single audio file."""
        try:
            # Load audio with librosa, resample to SAMPLE_RATE
            audio_array, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )
            return audio_array
        except Exception as e:
            print(f"✗ Failed to load audio {os.path.basename(audio_path)}: {e}")
            return None
    
    def load_dataset(self):
        """Load and verify dataset."""
        print(f"\nLoading local Arabic ASR dataset")
        print(f"  Path: {self.dataset_path}")
        print(f"  Samples: {len(self.metadata)}")
        
        # Verify some files exist
        valid_samples = 0
        for item in self.metadata[:10]:  # Check first 10
            audio_path = self._find_audio_file(item['id'])
            if audio_path and os.path.exists(audio_path):
                valid_samples += 1
        
        if valid_samples == 0:
            print(f"[WARN] Could not find any audio files. Check naming pattern.")
        else:
            print(f"[OK] Found {valid_samples}/10 audio files in first batch")
        
        return self.metadata
    
    def get_sample_statistics(self, num_samples: int = 100) -> Dict[str, Any]:
        """Compute statistics on dataset samples."""
        durations = []
        text_lengths = []
        files_found = 0
        
        for item in self.metadata[:num_samples]:
            audio_path = self._find_audio_file(item['id'])
            if audio_path:
                try:
                    audio_array = self._load_audio_file(audio_path)
                    if audio_array is not None:
                        duration = len(audio_array) / SAMPLE_RATE
                        durations.append(duration)
                        files_found += 1
                except Exception as e:
                    pass
            
            if item.get('text'):
                text_lengths.append(len(item['text']))
        
        stats = {
            "avg_duration": np.mean(durations) if durations else 0,
            "max_duration": np.max(durations) if durations else 0,
            "min_duration": np.min(durations) if durations else 0,
            "avg_text_length": np.mean(text_lengths) if text_lengths else 0,
            "num_samples_analyzed": len(durations),
            "files_found_ratio": files_found / min(num_samples, len(self.metadata))
        }
        
        return stats
    
    def preview_samples(self, n: int = 5):
        """Display first N samples from dataset."""
        print(f"\n{'='*70}")
        print(f"Local Dataset Preview ({n} samples)")
        print(f"{'='*70}\n")
        
        for i, item in enumerate(self.metadata[:n]):
            print(f"Sample {i+1}:")
            print(f"  ID: {item['id']}")
            print(f"  Text: {item.get('text', 'N/A')[:80]}...")
            
            audio_path = self._find_audio_file(item['id'])
            if audio_path:
                try:
                    audio_array = self._load_audio_file(audio_path)
                    if audio_array is not None:
                        duration = len(audio_array) / SAMPLE_RATE
                        print(f"  Duration: {duration:.2f}s")
                        print(f"  Audio shape: {audio_array.shape}")
                    else:
                        print(f"  Duration: Failed to load audio")
                except Exception as e:
                    print(f"  Duration: Error - {e}")
            else:
                print(f"  Audio file: Not found")
            print()
    
    def get_batch(self, batch_size: int, start_idx: int = 0) -> List[AudioSample]:
        """Get a batch of samples."""
        batch = []
        
        for idx in range(start_idx, min(start_idx + batch_size, len(self.metadata))):
            try:
                item = self.metadata[idx]
                audio_path = self._find_audio_file(item['id'])
                
                if audio_path and os.path.exists(audio_path):
                    audio_array = self._load_audio_file(audio_path)
                    if audio_array is not None:
                        text = item.get('text', '')
                        duration = len(audio_array) / SAMPLE_RATE
                        
                        batch.append(AudioSample(
                            audio_array=audio_array,
                            sampling_rate=SAMPLE_RATE,
                            text=text,
                            duration_seconds=duration
                        ))
            except Exception as e:
                print(f"⚠ Warning: Failed to load sample {start_idx + idx}: {e}")
                continue
        
        return batch
    
    def __iter__(self):
        """Iterate through dataset."""
        self.current_idx = 0
        for item in self.metadata:
            try:
                audio_path = self._find_audio_file(item['id'])
                if audio_path and os.path.exists(audio_path):
                    audio_array = self._load_audio_file(audio_path)
                    if audio_array is not None:
                        text = item.get('text', '')
                        duration = len(audio_array) / SAMPLE_RATE
                        
                        yield AudioSample(
                            audio_array=audio_array,
                            sampling_rate=SAMPLE_RATE,
                            text=text,
                            duration_seconds=duration
                        )
                        self.current_idx += 1
            except Exception as e:
                print(f"⚠ Warning: Failed to load sample {self.current_idx}: {e}")
                continue
    
    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.metadata)

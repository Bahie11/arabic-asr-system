"""
Constants and configurations for Arabic ASR system.
"""

# CTC Loss
CTC_BLANK = 0

# Audio
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
F_MIN = 80
F_MAX = 7600

# Arabic Characters (100 chars + CTC blank)
ARABIC_CHARS = [
    'ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د', 'ذ', 'ر',
    'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ', 'ف',
    'ق', 'ك', 'ل', 'م', 'ن', 'ه', 'و', 'ي', 'ء', 'ى',
    'ة', 'ئ', 'ؤ', 'ٔ', 'ٕ', 'ً', 'ٌ', 'ٍ', 'َ', 'ِ',
    'ُ', 'ْ', 'ّ', 'ـ', 'ۃ', 'ؤ', 'ئ', 'ۂ', 'ۆ', 'ۇ',
    'ۉ', 'ۊ', 'ۋ', 'ی', 'ۍ', 'ێ', 'ۏ', 'ې', 'ۑ', 'ے',
    'ۓ', 'َ', 'ُ', 'ِ', 'ً', 'ٌ', 'ٍ', 'ّ', 'ْ', ' ',
    '،', '؛', ':', '؟', '!', '.', '-', '(', ')', '[',
    ']', '{', '}', '\'', '"', '/', '\\', '@', '#', '$',
    '%', '^', '&', '*', '+', '=', '<', '>', '~', '|'
]

# Model
MAX_PARAMETERS = 50000000
VOCAB_SIZE = len(ARABIC_CHARS) + 1  # +1 for CTC blank

# Training
MAX_EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 5.0

# Early Stopping
EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 0.0001

# Scheduler
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
MIN_LR = 1e-5

# Device
DEVICE = "cuda"  # Will be set to CPU if CUDA not available

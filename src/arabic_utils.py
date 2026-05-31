"""
Arabic text normalization and utilities.
"""

import re
from typing import Dict

# Diacritical marks (tashkeel) to remove
ARABIC_DIACRITICS = re.compile(
    r"""
    ّ    | # Tashdid
    َ    | # Fatha
    ً    | # Fathatan
    ُ    | # Damma
    ٌ    | # Dammatan
    ِ    | # Kasra
    ٍ    | # Kasratan
    ْ    | # Sukun
    ـ    | # Tatweel
    ٰ      # Alef Superscript
    """,
    re.VERBOSE
)

# Character normalizations (variants → standard form)
CHARACTER_NORMALIZATIONS: Dict[str, str] = {
    'أ': 'ا',  # Alef with Madda → Alef
    'إ': 'ا',  # Alef with Hamza below → Alef
    'آ': 'ا',  # Alef with Madda above → Alef
    'ى': 'ي',  # Alef Maksura → Yaa
    'ة': 'ه',  # Taa Marbuta → Haa
    'ؤ': 'و',  # Waw with Hamza → Waw
    'ئ': 'ي',  # Yaa with Hamza → Yaa
}


def remove_diacritics(text: str) -> str:
    """
    Remove Arabic diacritical marks from text.
    
    Args:
        text: Input Arabic text
    
    Returns:
        Text without diacritics
    """
    return re.sub(ARABIC_DIACRITICS, '', text)


def normalize_characters(text: str) -> str:
    """
    Normalize Arabic character variants to standard forms.
    
    Args:
        text: Input Arabic text
    
    Returns:
        Normalized text
    """
    for old_char, new_char in CHARACTER_NORMALIZATIONS.items():
        text = text.replace(old_char, new_char)
    return text


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace: collapse multiple spaces to single space, strip.
    
    Args:
        text: Input text
    
    Returns:
        Normalized text
    """
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespace
    return text.strip()


def remove_non_arabic(text: str, keep_spaces: bool = True) -> str:
    """
    Remove non-Arabic characters (keep only Arabic letters and optionally spaces).
    
    Args:
        text: Input text
        keep_spaces: Whether to keep spaces
    
    Returns:
        Text with only Arabic characters
    """
    if keep_spaces:
        # Keep Arabic characters (Unicode range 0600-06FF) and spaces
        pattern = r'[^\u0600-\u06FF\s]'
    else:
        # Keep only Arabic characters
        pattern = r'[^\u0600-\u06FF]'
    
    return re.sub(pattern, '', text)


def normalize_arabic_text(text: str) -> str:
    """
    Full normalization pipeline for Arabic text.
    
    Steps:
    1. Remove diacritics
    2. Normalize character variants
    3. Remove non-Arabic characters (keep spaces)
    4. Normalize whitespace
    5. Convert to lowercase
    
    Args:
        text: Input Arabic text
    
    Returns:
        Fully normalized text
    """
    # Remove diacritics
    text = remove_diacritics(text)
    
    # Normalize character variants
    text = normalize_characters(text)
    
    # Remove non-Arabic characters (keep spaces)
    text = remove_non_arabic(text, keep_spaces=True)
    
    # Normalize whitespace
    text = normalize_whitespace(text)
    
    # Convert to lowercase (if applicable)
    text = text.lower()
    
    return text


def is_arabic_text(text: str) -> bool:
    """
    Check if text contains mostly Arabic characters.
    
    Args:
        text: Input text
    
    Returns:
        True if text is mostly Arabic
    """
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    total_chars = len(text)
    return arabic_chars / total_chars > 0.5 if total_chars > 0 else False


def split_arabic_text_into_words(text: str) -> list:
    """
    Split Arabic text into words (by space).
    
    Args:
        text: Input Arabic text
    
    Returns:
        List of words
    """
    return text.split()

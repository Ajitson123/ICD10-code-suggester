import re

abbrev_map = {
    r'\bc/o\b': 'complains of',
    r'\bh/o\b': 'history of',
    r'\bb/l\b': 'bilateral',
    r'\bpt\b': 'patient',
    r'\bbp\b': 'blood pressure',
    r'\bfreq\b': 'frequency',
    r'\bcp\b': 'chest pain',
    r'\bsob\b': 'shortness of breath',
    r'\bho\b': 'history of',
    r'\bwk\b': 'week',
    r'\bx(\d+)d\b': r'since \1 days',
    r'\bx(\d+)wk\b': r'since \1 weeks',
}

def expand_note(note):
    """Expand common clinical abbreviations to full text."""
    text = note.lower()
    for pattern, replacement in abbrev_map.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text
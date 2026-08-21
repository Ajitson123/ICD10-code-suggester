import re
def split_symptoms(note_text):
    """Split a clinical note into individual symptoms phrases."""
    text = note_text.strip().lower()
    text = re.sub(r'\bwith\b','|', text, flags=re.IGNORECASE)
    text = re.sub(r'\band\b','|', text, flags=re.IGNORECASE)
    text = text.replace('+', '|')
    text = text.replace(',', '|')
    phrases = [phrase.strip() for phrase in text.split('|')]
    phrases = [phrase for phrase in phrases if len(phrase) > 2]
    phrases = [phrase for phrase in phrases if not phrase.lower().startswith('no')]
    return phrases
if __name__ == "__main__":
    test_note = [
        "nasal congestion with sore throat and fever",
        "patient complaint of fever since 3 days, chills, no rash, and headache",
        "patient complaint of cough with yellow sputum since 5 days, mild chest pain, and shortness of breath",
    ]
    for note in test_note:
        print(f"Original Note: {note}")
        print(f"Split Symptoms: {split_symptoms(note)}")
        print("-" * 50)
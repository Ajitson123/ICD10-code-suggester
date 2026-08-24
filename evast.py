import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from expand_abbrev import expand_note

model = SentenceTransformer('cambridgeltl/SapBERT-from-PubMedBERT-fulltext')

with open('icd10s_embeddings_st.pkl', 'rb') as f:
    icd10_v = pickle.load(f)
eval_v = pd.read_csv('eval_notes.csv')

def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1).flatten()
    vec2 = np.array(vec2).flatten()
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
def normalize_code(code):
    if '.' in code:
        left, right = code.split('.')
        right = right.rstrip('0')
        code = left + '.' + right
    return code

top1_correct = 0
top3_correct = 0
top5_correct = 0
total = len(eval_v)
results = []

for index, row in eval_v.iterrows():
    note = row['note_text']
    true_icd10 = row['true_icd_code']

    expanded_note = expand_note(note)
    note_embedding = model.encode(expanded_note)

    similarities = {}
    for _, icd_row in icd10_v.iterrows():
        icd_code = icd_row['icd_code']
        embedding = icd_row['embedding']
        sim = cosine_similarity(note_embedding, embedding)
        similarities[icd_code] = sim

    sorted_sims = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    top5 = sorted_sims[:5]
    top5_codes = [code for code, _ in top5]

    true_norm = normalize_code(true_icd10)
    top5_norm = [normalize_code(code) for code in top5_codes]

    is_top1 = top5_norm[0] == true_norm
    is_top3 = true_norm in top5_norm[:3]
    is_top5 = true_norm in top5_norm

    if is_top1:
        top1_correct += 1
    if is_top3:
        top3_correct += 1
    if is_top5:
        top5_correct += 1

    results.append({
        'note': note, 'expanded': expanded_note, 'true_icd10': true_icd10,
        'predicted_icd10_top1': top5_codes[0], 'correct_top1': is_top1,
    })

    print(f'note: {note}')
    print(f'expanded: {expanded_note}')
    print(f'true_icd10: {true_icd10} | predicted: {top5_codes[0]} | match: {is_top1}')
    print("-" * 50)

print(f'\n=== Accuracy Results ===')
print(f'Top-1 Accuracy: {top1_correct}/{total} = {top1_correct/total*100:.2f}%')
print(f'Top-3 Accuracy: {top3_correct}/{total} = {top3_correct/total*100:.2f}%')
print(f'Top-5 Accuracy: {top5_correct}/{total} = {top5_correct/total*100:.2f}%')

pd.DataFrame(results).to_csv('eval_results_abbrev.csv', index=False)
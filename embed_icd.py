import pandas as pd
import numpy as np
from transformers import AutoTokenizer, TFAutoModel
import tensorflow as tf
import pickle
v = pd.read_csv('icd10_expanded_cleaned.csv')
tokenizer = AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')
model = TFAutoModel.from_pretrained('emilyalsentzer/Bio_ClinicalBERT', from_pt=True)
def embed_icd10(icd10_expansion):
    """Embed the ICD-10 code using Bio_ClinicalBERT"""
    inputs = tokenizer(icd10_expansion, return_tensors='tf', padding=True, truncation=True)
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :].numpy()
    return embeddings
print('embedding', len(v), 'icd-10 codes...')
embeddings = []
for i, desc in enumerate(v['description']):
    embedding = embed_icd10(desc)
    embeddings.append(embedding)
    if (i + 1) % 100 == 0:
        print(f'Processed {i + 1}/{len(v)} ICD-10 codes')
v['embedding'] = embeddings
with open('icd10_embeddings.pkl', 'wb') as f:
    pickle.dump(v, f)
print('Embeddings saved to icd10_embeddings.pkl')
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
import mysql.connector
from transformers import AutoTokenizer, TFAutoModel
with open('icd10_embeddings.pkl', 'rb') as f:
    v = pickle.load(f)
tokenizer = AutoTokenizer.from_pretrained('emilyalsentzer/Bio_ClinicalBERT')
model = TFAutoModel.from_pretrained('emilyalsentzer/Bio_ClinicalBERT', from_pt=True)
def embed_icd10(icd_code):
    """Embed the ICD-10 code using Bio_ClinicalBERT"""
    inputs = tokenizer(icd_code, return_tensors='tf', padding=True, truncation=True)
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :].numpy().squeeze()
    return embeddings
def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors"""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
conn = mysql.connector.connect(
    host='localhost',
    user='root',
    password='pass@123',
    database='icd_project'
)
cursor = conn.cursor()
cursor.execute('SELECT id, patient_id, note FROM notes')
notes = cursor.fetchall()
cursor.close()
conn.close()
print(f"Loaded {len(notes)} notes from the database.")
for note_id, patient_id, note in notes:
    note_embedding = embed_icd10(note)
    similarities = []
    for i, row in v.iterrows():
        icd_code = row['icd_code']
        icd_embedding = row['embedding']
        similarity = cosine_similarity(note_embedding.flatten(), icd_embedding.flatten())
        similarities.append((icd_code, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_matches = similarities[:5]
    print(f"\nNote ID: {note_id}, Patient ID: {patient_id}")
    print(f"Note: {note}")
    print("Top 5 ICD-10 code matches:")
    for icd_code, similarity in top_matches:
        print(f"ICD-10 Code: {icd_code}, Similarity: {similarity:.4f}")
    print("-" * 50) 
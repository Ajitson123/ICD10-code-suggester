import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer
model =  SentenceTransformer('cambridgeltl/SapBERT-from-PubMedBERT-fulltext')
v = pd.read_csv('icd10_expanded_cleaned.csv')
print('embedding', len(v), 'icd-10 codes...')
embeddings = model.encode(v['description'].tolist(), show_progress_bar=True)
v['embedding'] = list(embeddings)
with open('icd10s_embeddings_st.pkl', 'wb') as f:
    pickle.dump(v, f)
print('Embeddings saved to icd10s_embeddings_st.pkl')
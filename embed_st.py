import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer
model =  SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')
v = pd.read_csv('icd10_expanded_cleaned.csv')
print('embedding', len(v), 'icd-10 codes...')
embeddings = model.encode(v['description'].tolist(), show_progress_bar=True)
v['embedding'] = list(embeddings)
with open('icd10_embeddings_st.pkl', 'wb') as f:
    pickle.dump(v, f)
print('Embeddings saved to icd10_embeddings_st.pkl')
# ICD-10 Code Suggestion from Clinical Notes

A tool that suggests ICD-10 diagnostic codes from free-text clinical notes using biomedical sentence embeddings, built by a BHMS-trained clinician self-teaching health data science.

## Why this project

Manual ICD-10 coding is slow and error-prone. This project explores whether embedding-based semantic search can suggest accurate codes directly from real-world clinical note language — including the abbreviated, terse style doctors actually write in (`c/o fever x3d`, `h/o vomiting`), not just clean textbook phrasing.

## Approach

1. Encode all ICD-10 reference descriptions into dense vector embeddings
2. Encode incoming clinical notes the same way
3. Rank ICD-10 codes by cosine similarity to the note
4. Return top-1 / top-3 / top-5 suggestions

## Results (on a 10-note clinician-labeled eval set)

| Approach | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| Raw ClinicalBERT (baseline) | 10% | 20% | 20% |
| + Sentence-transformers (biomedical) | 30% | 40% | 50% |
| + Abbreviation expansion | 30% | 50% | 50% |
| Phrase-splitting (tested, reverted) | 10% | 30–40% | 50–60% |

**Key finding:** Swapping raw ClinicalBERT for a sentence-similarity-tuned biomedical model (`pritamdeka/S-PubMedBert-MS-MARCO`) tripled top-1 accuracy — raw ClinicalBERT wasn't trained for sentence-level retrieval and collapsed most notes toward a narrow set of generic codes.

**Negative result:** Splitting notes into individual symptom phrases and taking the best-scoring code across phrases was tested as a fix for multi-symptom note dilution. It *reduced* top-1 accuracy — short, low-specificity phrases (e.g. "mild", "chills") systematically out-scored longer, more diagnostic phrases under max-aggregation. Reverted in favor of whole-note embedding.

## Tech stack
- Python, MySQL (patient/notes/prediction schema)
- `sentence-transformers` (`pritamdeka/S-PubMedBert-MS-MARCO`)
- Bio_ClinicalBERT (baseline reference)

## Next steps
- Test SapBERT (purpose-built for medical term/code matching)
- Two-stage retrieval: bi-encoder candidate generation + cross-encoder reranking
- Expand eval set beyond 10 notes for more stable accuracy estimates

## Author
Built by [your name], a BHMS graduate transitioning into health data science, using real clinical judgment to construct the ground-truth evaluation set.

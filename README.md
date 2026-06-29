# 🧠 Smart MCQ Solver Challenge

> **IITM Deep Learning & GenAI Term 2 2026** — A multi-milestone Kaggle competition project that progresses from classical NLP baselines to fine-tuned transformer models for automated multiple-choice question answering.

---

## 📁 Project Structure

```
dl-genai-t22026/
├── notebooks/
│   └── milestone1.ipynb        # Milestone 1 — NLP Foundation & Semantic Similarity
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Text cleaning, tokenization, missing data handling
│   ├── embeddings.py           # TF-IDF & Word2Vec embedding generation
│   └── similarity.py           # Cosine similarity, mAP@K evaluation, submission formatting
├── models/                     # Saved models (Word2Vec, etc.)
├── reports/                    # Analysis reports & visualisations
├── requirements.txt
└── README.md
```

## 🚀 Milestones

| # | Milestone | Status | Due Date |
|---|-----------|--------|----------|
| 1 | NLP Foundation & Semantic Similarity | ✅ Complete | Jun 30, 2026 |
| 2 | Enter the Transformers | ⬜ Pending | Jul 1, 2026 |
| 3 | Context Augmentation with RAG Pipelines | ⬜ Pending | Jul 8, 2026 |
| 4 | Formulating MCQ Task & Fine-Tuning | ⬜ Pending | Jul 15, 2026 |
| 5 | Ensembling | ⬜ Pending | Jul 21, 2026 |
| 6 | Final Submission & Presentation | ⬜ Pending | Jul 26, 2026 |

---

## 📦 Milestone 1: NLP Foundation & Semantic Similarity

### What's Covered

1. **Text Cleaning & Tokenization** — Lowercasing, URL/HTML removal, stop-word filtering, lemmatization via NLTK.
2. **Missing Data Handling** — NaN text fields filled with empty strings to prevent pipeline errors.
3. **TF-IDF Embeddings** — Sparse bag-of-words representation with unigram + bigram support.
4. **Word2Vec Embeddings** — Dense 100-d sentence embeddings via averaged word vectors (Skip-Gram).
5. **Cosine Similarity** — Measuring semantic similarity between a prompt and each answer option.
6. **mAP@3 Evaluation** — Mean Average Precision at K=3, the competition metric.
7. **Test Prediction & Submission** — Generate a Kaggle-format `submission.csv`.

### How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Open the notebook (Kaggle or locally)
jupyter notebook notebooks/milestone1.ipynb
```

> **Note:** The notebook uses Kaggle paths (`/kaggle/input/...`) by default.  
> To run locally, update the data paths in the "Load Data" cell.

---

## 🏆 Competition

**[Smart MCQ Solver Challenge](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)** on Kaggle.

- **Task:** Given a question prompt and 5 answer options (A–E), predict the top-3 most likely correct answers.
- **Metric:** mAP@3 (Mean Average Precision at 3).
- **Submission Format:** `id, prediction` where prediction is space-separated top-3 labels (e.g., `A C B`).

---

## 📝 License

This project is for academic purposes as part of the IITM BS Degree programme.
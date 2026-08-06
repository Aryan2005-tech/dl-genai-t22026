# Smart MCQ Solver Challenge

IITM Deep Learning and GenAI Term 2 2026 -- A multi-milestone Kaggle competition project that progresses from classical NLP baselines to fine-tuned transformer models and ensemble methods for automated multiple-choice question answering.

## Project Structure

```
dl-genai-t22026/
├── notebooks/
│   ├── dl-23f3001584-notebook-t22026.ipynb   # Main notebook (all milestones)
│   └── milestone1.ipynb                      # Milestone 1 standalone
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Text cleaning, tokenization, lemmatization
│   ├── metrics.py             # MAP@3, accuracy, top-3 accuracy, submission formatting
│   ├── bilstm_model.py        # BiLSTM with cross-attention model architecture
│   ├── datasets.py            # PyTorch Dataset classes for BiLSTM and transformer models
│   ├── training.py            # Training and evaluation loops for BiLSTM
│   ├── deberta.py             # DeBERTa/RoBERTa tokenization, metrics, trainer setup
│   ├── ensemble.py            # Weighted rank fusion ensemble
│   └── rag.py                 # RAG pipeline: FAISS retrieval, prompt building, LLM parsing
├── models/                    # Saved model checkpoints (gitignored)
├── reports/                   # Analysis reports and visualisations
├── requirements.txt
└── README.md
```

## Milestones

| Milestone | Description |
|-----------|-------------|
| 1 | NLP Foundation and Semantic Similarity (TF-IDF, Word2Vec, cosine similarity) |
| 2 | BiLSTM with Cross-Attention trained from scratch |
| 3 | RAG pipeline with FAISS retrieval and fine-tuned Qwen LLM |
| 4 | DeBERTa/RoBERTa fine-tuning for multiple-choice classification |
| 5 | Weighted rank fusion ensemble of all three models |
| 6 | Final submission and model selection |

## Models

1. BiLSTM with Cross-Attention -- Custom model with shared embeddings, bidirectional LSTM encoders, multi-head cross-attention between prompt and options, and a feed-forward classifier.

2. DeBERTa/RoBERTa Fine-Tuning -- Pre-trained transformer fine-tuned using HuggingFace AutoModelForMultipleChoice with early stopping.

3. LLM + RAG (Retrieval-Augmented Generation) -- Sentence-transformer retrieval over training data with FAISS, few-shot prompting, and a fine-tuned Qwen 0.5B model with LoRA.

4. Ensemble -- Weighted rank fusion combining predictions from all three models, with weights proportional to each model's validation MAP@3.

## Competition

Smart MCQ Solver Challenge on Kaggle.

- Task: Given a question prompt and 5 answer options (A to E), predict the top-3 most likely correct answers.
- Metric: MAP@3 (Mean Average Precision at 3).
- Submission format: id, prediction where prediction is space-separated top-3 labels (e.g. A C B).

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Open the main notebook (Kaggle or locally)
jupyter notebook notebooks/dl-23f3001584-notebook-t22026.ipynb
```

The notebook uses Kaggle paths (/kaggle/input/...) by default. To run locally, update the data paths in the Load Data cell.

## License

This project is for academic purposes as part of the IITM BS Degree programme.
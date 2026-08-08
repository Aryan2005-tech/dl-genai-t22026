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
│   ├── rag.py                 # RAG pipeline: FAISS retrieval, prompt building, LLM parsing
│   └── inference.py           # Inference wrapper for deployment
├── models/
│   ├── Bilstm/                # BiLSTM model weights and vocabulary
│   ├── Deberta/               # DeBERTa configuration files
│   └── Qwen/                  # Qwen LoRA adapter configuration and tokenizer
├── app.py                     # Streamlit web application
├── reports/                   # Analysis reports and visualisations
├── requirements.txt
└── README.md
```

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

## Deployment

The project includes a Streamlit web application (`app.py`) that provides an interactive interface for the fine-tuned DeBERTa-v3 model. On startup, the app automatically downloads the fine-tuned DeBERTa v5 model weights from Weights and Biases.

To run the app locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

For cloud deployment (Streamlit Cloud or Hugging Face Spaces), set the `WANDB_API_KEY` environment variable or secret so the app can download the model weights on first boot.

## How to Run

```bash
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py

# Or open the main notebook (Kaggle or locally)
jupyter notebook notebooks/dl-23f3001584-notebook-t22026.ipynb
```

The notebook uses Kaggle paths (/kaggle/input/...) by default. To run locally, update the data paths in the Load Data cell.

## License

This project is for academic purposes as part of the IITM BS Degree programme.
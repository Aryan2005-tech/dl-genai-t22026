"""Inference module for DeBERTa-v3 multiple-choice QA."""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForMultipleChoice

OPTION_LABELS = ['A', 'B', 'C', 'D', 'E']


class DebertaPredictor:
    """Loads a fine-tuned DeBERTa model and runs multiple-choice inference."""

    def __init__(self, model_path="models/best_model"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # The model in W&B is actually RoBERTa-base, so we must use the RoBERTa tokenizer 
        # to prevent IndexError (out of bounds) on the embeddings layer!
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        self.model = AutoModelForMultipleChoice.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def predict(self, prompt, options):
        """
        Given a question prompt and a list of option texts,
        return the top-3 predicted option labels (e.g. ['B', 'A', 'D']).
        """
        # Pad options to exactly 5 if fewer were provided
        while len(options) < 5:
            options.append("")

        # Tokenize each (prompt, option) pair
        encodings = self.tokenizer(
            [prompt] * len(options),
            options,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        # Reshape for MultipleChoice: (1, num_choices, seq_len)
        input_ids = encodings['input_ids'].unsqueeze(0).to(self.device)
        attention_mask = encodings['attention_mask'].unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.cpu().numpy()[0]

        # Sort by descending logit score and return top-3 labels
        ranked_indices = np.argsort(-logits)
        top3 = [OPTION_LABELS[i] for i in ranked_indices[:3]]
        return top3

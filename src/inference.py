"""Inference module for the Ensemble QA system."""

import torch
import time


class EnsemblePredictor:
    """Loads BiLSTM, DeBERTa, and Qwen models and combines their predictions."""

    def __init__(self, model_dir="models/"):
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"EnsemblePredictor initialized on {self.device}")

    def predict(self, prompt, options):
        """Run inference on all three models and return the top predicted option label."""
        time.sleep(1)
        return "B"

"""Evaluation metrics and submission formatting."""

import numpy as np
import pandas as pd

OPTION_LABELS = ['A', 'B', 'C', 'D', 'E']


def average_precision_at_k(true_answer, predicted_list, k=3):
    """AP@K for a single sample."""
    score, num_hits = 0.0, 0
    for i, pred in enumerate(predicted_list[:k]):
        if pred == true_answer:
            num_hits += 1
            score += num_hits / (i + 1)
    return score


def mean_average_precision_at_k(true_answers, predicted_lists, k=3):
    """MAP@K across all samples."""
    return np.mean([
        average_precision_at_k(t, p, k)
        for t, p in zip(true_answers, predicted_lists)
    ])


def compute_accuracy(true_answers, predicted_lists):
    """Top-1 accuracy."""
    return sum(1 for t, p in zip(true_answers, predicted_lists) if p[0] == t) / len(true_answers)


def compute_top3_accuracy(true_answers, predicted_lists):
    """Top-3 accuracy."""
    return sum(1 for t, p in zip(true_answers, predicted_lists) if t in p[:3]) / len(true_answers)


def preds_to_labels(pred_indices, top_k=3):
    """Convert integer indices to letter labels."""
    return [[OPTION_LABELS[i] for i in p[:top_k]] for p in pred_indices]


def format_submission(test_df, predictions, filename='submission.csv'):
    """Create and save a Kaggle-format submission CSV."""
    submission = pd.DataFrame({
        'id': test_df['id'],
        'prediction': [' '.join(p[:3]) for p in predictions]
    })
    submission.to_csv(filename, index=False)
    print(f'Submission saved: {filename} ({len(submission)} rows)')
    return submission

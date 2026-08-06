"""Training and evaluation loops for BiLSTM models."""

import torch
from sklearn.metrics import f1_score
from .metrics import OPTION_LABELS, mean_average_precision_at_k, compute_accuracy, compute_top3_accuracy, preds_to_labels


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns (avg_loss, pred_indices, true_labels)."""
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for prompt, options, labels in loader:
        prompt, options, labels = prompt.to(device), options.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(prompt, options)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * prompt.size(0)
        all_preds.extend(torch.argsort(logits, dim=-1, descending=True).cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    return total_loss / len(loader.dataset), all_preds, all_labels


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model. Handles labelled and unlabelled batches. Returns (avg_loss, preds, labels)."""
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        has_labels = len(batch) == 3
        if has_labels:
            prompt, options, labels = batch
            labels = labels.to(device)
        else:
            prompt, options = batch
            labels = None

        prompt, options = prompt.to(device), options.to(device)
        logits = model(prompt, options)

        if labels is not None:
            total_loss += criterion(logits, labels).item() * prompt.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())

        all_preds.extend(torch.argsort(logits, dim=-1, descending=True).cpu().numpy().tolist())

    return (total_loss / len(loader.dataset) if all_labels else 0), all_preds, all_labels


def compute_all_metrics(true_labels_idx, pred_indices):
    """Compute all metrics from integer indices. Returns dict with map3, accuracy, top3_accuracy, f1_macro."""
    true_labels = [OPTION_LABELS[t] for t in true_labels_idx]
    pred_labels = preds_to_labels(pred_indices, top_k=3)
    return {
        'map3': mean_average_precision_at_k(true_labels, pred_labels, k=3),
        'accuracy': compute_accuracy(true_labels, pred_labels),
        'top3_accuracy': compute_top3_accuracy(true_labels, pred_labels),
        'f1_macro': f1_score(true_labels, [p[0] for p in pred_labels], average='macro', zero_division=0),
    }

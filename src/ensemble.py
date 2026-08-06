"""Weighted rank fusion ensemble for combining model predictions."""

OPTION_LABELS = ['A', 'B', 'C', 'D', 'E']


def weighted_rank_fusion(bilstm_pred_indices, deberta_pred_indices, rag_pred_labels, weights):
    """Combine predictions from BiLSTM, DeBERTa, and RAG using weighted rank scores."""
    ensemble_predictions = []
    for i in range(len(bilstm_pred_indices)):
        option_scores = {opt: 0.0 for opt in OPTION_LABELS}

        for rank, label in enumerate(OPTION_LABELS[idx] for idx in bilstm_pred_indices[i]):
            option_scores[label] += weights['bilstm'] * (5 - rank)

        for rank, label in enumerate(OPTION_LABELS[idx] for idx in deberta_pred_indices[i]):
            option_scores[label] += weights['deberta'] * (5 - rank)

        for rank, label in enumerate(rag_pred_labels[i][:3]):
            option_scores[label] += weights['rag'] * (3 - rank)

        sorted_options = sorted(option_scores.items(), key=lambda x: x[1], reverse=True)
        ensemble_predictions.append([opt for opt, _ in sorted_options[:3]])

    return ensemble_predictions

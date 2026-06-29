import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse

OPTION_LABELS = ["A", "B", "C", "D", "E"]


def compute_cosine_similarities(prompt_embeddings, option_embeddings, option_labels=None):
    option_labels = option_labels or OPTION_LABELS
    n_samples = (
        prompt_embeddings.shape[0]
        if hasattr(prompt_embeddings, "shape")
        else len(prompt_embeddings)
    )

    sim_dict = {}
    for label in option_labels:
        if label not in option_embeddings:
            continue
        opt_emb = option_embeddings[label]
        sims = []
        for i in range(n_samples):
            p_vec = prompt_embeddings[i]
            o_vec = opt_emb[i]

            if issparse(p_vec):
                p_2d = p_vec
                o_2d = o_vec
            else:
                p_2d = np.asarray(p_vec).reshape(1, -1)
                o_2d = np.asarray(o_vec).reshape(1, -1)

            if np.linalg.norm(p_2d.toarray() if issparse(p_2d) else p_2d) == 0 or \
               np.linalg.norm(o_2d.toarray() if issparse(o_2d) else o_2d) == 0:
                sims.append(0.0)
            else:
                sims.append(cosine_similarity(p_2d, o_2d)[0][0])

        sim_dict[f"sim_{label}"] = sims

    return pd.DataFrame(sim_dict)


def get_top_k_predictions(sim_df, k=3, option_labels=None):
    option_labels = option_labels or OPTION_LABELS
    predictions = []
    for _, row in sim_df.iterrows():
        scores = {lbl: row[f"sim_{lbl}"] for lbl in option_labels if f"sim_{lbl}" in row.index}
        sorted_labels = sorted(scores, key=scores.get, reverse=True)
        predictions.append(sorted_labels[:k])
    return predictions


def average_precision_at_k(true_answer, predicted_list, k=3):
    score = 0.0
    num_hits = 0
    for i, pred in enumerate(predicted_list[:k]):
        if pred == true_answer:
            num_hits += 1
            score += num_hits / (i + 1)
    return score


def mean_average_precision_at_k(true_answers, predicted_lists, k=3):
    ap_scores = [
        average_precision_at_k(true, preds, k)
        for true, preds in zip(true_answers, predicted_lists)
    ]
    return float(np.mean(ap_scores))


def format_submission(test_df, predictions):
    submission = pd.DataFrame({
        "id": test_df["id"],
        "prediction": [" ".join(preds) for preds in predictions],
    })
    return submission

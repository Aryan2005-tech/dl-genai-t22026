"""RAG pipeline: FAISS retrieval, prompt building, LLM response parsing."""

import numpy as np

OPTION_LABELS = ['A', 'B', 'C', 'D', 'E']


def build_retrieval_index(train_data, retriever):
    """Build a FAISS index from training data. Returns (index, texts, embeddings)."""
    import faiss

    train_texts = []
    for _, row in train_data.iterrows():
        combined = str(row['prompt'])
        for opt in OPTION_LABELS:
            combined += f" {opt}) {str(row[opt])}"
        train_texts.append(combined)

    embeddings = retriever.encode(train_texts, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, train_texts, embeddings


def retrieve_similar_questions(query_text, retriever, index, train_data, top_k=5):
    """Retrieve top-k similar training questions for a query."""
    query_emb = retriever.encode([query_text], normalize_embeddings=True).astype(np.float32)
    scores, indices = index.search(query_emb, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        row = train_data.iloc[idx]
        results.append({
            'prompt': str(row['prompt']),
            'options': {opt: str(row[opt]) for opt in OPTION_LABELS},
            'answer': str(row['answer']),
            'similarity_score': float(score),
        })
    return results


def build_prompt(question_row, retrieved_examples, num_examples=5):
    """Build a few-shot prompt with retrieved examples for the LLM."""
    parts = [
        "You are an expert MCQ solver. Given a question with 5 options (A-E), "
        "you must predict the top 3 most likely correct answers ranked by confidence.\n"
    ]
    if retrieved_examples:
        parts.append("Here are some similar questions with their correct answers for reference:\n")
        for i, ex in enumerate(retrieved_examples[:num_examples]):
            parts.append(f"Example {i+1}:")
            parts.append(f"Question: {ex['prompt'][:300]}")
            for opt in OPTION_LABELS:
                parts.append(f"  {opt}) {ex['options'][opt][:150]}")
            parts.append(f"Correct Answer: {ex['answer']}\n")

    parts.append("Now answer the following question.\n")
    parts.append(f"Question: {str(question_row['prompt'])}")
    for opt in OPTION_LABELS:
        parts.append(f"  {opt}) {str(question_row[opt])}")
    parts.append(
        "\nReturn ONLY three capital letters (A, B, C, D, or E) in order of "
        "confidence, separated by spaces. For example: B D A\nYour answer:"
    )
    return "\n".join(parts)


def parse_llm_response(response_text):
    """Parse LLM output to extract exactly 3 valid option labels."""
    text = response_text.strip().upper()
    extracted = []
    for char in text:
        if char in OPTION_LABELS and char not in extracted:
            extracted.append(char)
        if len(extracted) == 3:
            break
    for label in OPTION_LABELS:
        if len(extracted) >= 3:
            break
        if label not in extracted:
            extracted.append(label)
    return extracted

"""PyTorch Dataset classes for BiLSTM and transformer MCQ models."""

import torch
from torch.utils.data import Dataset

OPTION_LABELS = ['A', 'B', 'C', 'D', 'E']


class MCQDataset(Dataset):
    """Dataset for BiLSTM-based models using token-index sequences."""

    def __init__(self, df, word2idx, max_prompt_len=128, max_option_len=128, has_labels=True):
        self.df = df.reset_index(drop=True)
        self.word2idx = word2idx
        self.max_prompt_len = max_prompt_len
        self.max_option_len = max_option_len
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def _tokens_to_ids(self, tokens, max_len):
        ids = [self.word2idx.get(t, 1) for t in tokens[:max_len]]
        return ids + [0] * (max_len - len(ids))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prompt = torch.tensor(self._tokens_to_ids(row['prompt_tokens'], self.max_prompt_len), dtype=torch.long)
        options = torch.tensor([self._tokens_to_ids(row[f'{l}_tokens'], self.max_option_len) for l in OPTION_LABELS], dtype=torch.long)
        if self.has_labels:
            label = torch.tensor(OPTION_LABELS.index(row['answer']), dtype=torch.long)
            return prompt, options, label
        return prompt, options


class MCQTransformerDataset(Dataset):
    """Dataset for transformer models (DeBERTa/RoBERTa) using pre-tokenized tensors."""

    def __init__(self, encoded_data):
        self.input_ids = encoded_data['input_ids']
        self.attention_mask = encoded_data['attention_mask']
        self.labels = encoded_data.get('labels', None)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {'input_ids': self.input_ids[idx], 'attention_mask': self.attention_mask[idx]}
        if self.labels is not None:
            item['labels'] = self.labels[idx]
        return item

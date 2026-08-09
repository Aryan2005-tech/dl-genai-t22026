"""RoBERTa/RoBERTa fine-tuning utilities for multiple-choice QA."""

import torch
import numpy as np
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForMultipleChoice, TrainingArguments, Trainer, EarlyStoppingCallback
from .metrics import OPTION_LABELS, mean_average_precision_at_k, compute_accuracy, compute_top3_accuracy


def preprocess_mcq(df, tokenizer, max_length=256, has_labels=True):
    """Tokenize MCQ data for transformer multiple-choice format. Returns dict with input_ids, attention_mask, labels."""
    all_input_ids, all_attention_masks, all_labels = [], [], []
    label_map = {label: idx for idx, label in enumerate(OPTION_LABELS)}

    for _, row in df.iterrows():
        prompt_text = str(row['prompt'])
        choices_ids, choices_mask = [], []

        for opt_label in OPTION_LABELS:
            encoded = tokenizer(
                prompt_text, str(row[opt_label]),
                max_length=max_length, padding='max_length',
                truncation=True, return_tensors='pt',
            )
            choices_ids.append(encoded['input_ids'].squeeze(0))
            choices_mask.append(encoded['attention_mask'].squeeze(0))

        all_input_ids.append(torch.stack(choices_ids))
        all_attention_masks.append(torch.stack(choices_mask))
        if has_labels:
            all_labels.append(label_map[row['answer']])

    result = {'input_ids': torch.stack(all_input_ids), 'attention_mask': torch.stack(all_attention_masks)}
    if has_labels:
        result['labels'] = torch.tensor(all_labels, dtype=torch.long)
    return result


def compute_metrics_roberta(eval_pred):
    """Custom metrics function for HuggingFace Trainer."""
    logits, labels = eval_pred
    pred_indices = np.argsort(-logits, axis=1)
    true_labels = [OPTION_LABELS[l] for l in labels]
    pred_top3 = [[OPTION_LABELS[i] for i in row[:3]] for row in pred_indices]
    return {
        'accuracy': compute_accuracy(true_labels, pred_top3),
        'top3_accuracy': compute_top3_accuracy(true_labels, pred_top3),
        'f1_macro': f1_score(true_labels, [p[0] for p in pred_top3], average='macro', zero_division=0),
        'map3': mean_average_precision_at_k(true_labels, pred_top3, k=3),
    }


def build_trainer(model, train_ds, val_ds, config, output_dir):
    """Build a HuggingFace Trainer with the given config."""
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['batch_size'] * 2,
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        warmup_ratio=config['warmup_ratio'],
        lr_scheduler_type='linear',
        fp16=config.get('fp16', True) and torch.cuda.is_available(),
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='map3',
        greater_is_better=True,
        save_total_limit=2,
        logging_dir=f'{output_dir}/logs',
        logging_strategy='steps',
        logging_steps=10,
        report_to='wandb',
        seed=config.get('seed', 42),
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    return Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=compute_metrics_roberta,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

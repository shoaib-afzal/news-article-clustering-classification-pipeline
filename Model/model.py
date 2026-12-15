"""
Model/model.py  (Stage 8: Classification model)
================================================
Transformer architecture and checkpoint IO for the news-category
classifier. A pre-trained ``distilbert-base-uncased`` encoder with a
sequence-classification head is fine-tuned on title+summary inputs with
cluster labels as targets (PRD Stage 8). DistilBERT is chosen over
BERT-base for CPU feasibility (about 40% fewer parameters, similar
classification quality) -- an explicit, documented trade-off for this
CPU-only environment.

Model/training hyperparameters live here as the single source of truth
(the PRD folder tree has no Model/config.json) and are recorded in
Model_Result/train.log and test_report.txt by the training/testing code.
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_CONFIG = {
    "base_model": "distilbert-base-uncased",
    "num_attention_heads_note": "distilbert-base-uncased: 6 layers, 768 hidden, 12 heads",
    "max_length": 64,
    "batch_size": 32,
    "learning_rate": 1.5e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "epochs_max": 3,
    "early_stopping_patience_epochs": 1,
    "seed": 42,
    "optimizer": "AdamW",
    "schedule": "linear decay with warmup",
    "input_format": "tokenizer(title, summary) pair encoding, dynamic padding, truncation to max_length",
    "output": "predicted label, predicted label id, confidence (max softmax probability)",
}


def build_tokenizer(base_model: str = None):
    return AutoTokenizer.from_pretrained(base_model or MODEL_CONFIG["base_model"])


def build_model(num_labels: int, base_model: str = None):
    return AutoModelForSequenceClassification.from_pretrained(
        base_model or MODEL_CONFIG["base_model"], num_labels=int(num_labels)
    )


def save_checkpoint(path, model, meta: dict):
    """Save a .pt checkpoint containing the state_dict plus label/config metadata."""
    payload = {"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}
    torch.save(payload, str(path))


def load_checkpoint(path):
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    meta = payload["meta"]
    model = build_model(int(meta["num_labels"]), meta["base_model"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, meta

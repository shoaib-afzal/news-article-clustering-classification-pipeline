"""
Model/dataset.py  (Stage 8: Dataset preparation)
=================================================
Loads Train-Test_Data CSVs (produced by Preprocessing/split.py), builds a
stable label<->id mapping from the training split, and encodes
(title, summary) pairs with the DistilBERT tokenizer (dynamic padding,
max_length truncation). Capping/balancing and the stratified split are
already applied in the CSVs themselves, so every row here is used.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset


def build_label_maps(train_csv: str):
    df = pd.read_csv(train_csv, low_memory=False, usecols=["label"])
    labels = sorted(df["label"].astype(str).unique().tolist())
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


class NewsTextDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer, label2id: dict, max_length: int = 64):
        self.df = pd.read_csv(csv_path, low_memory=False).fillna("")
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = int(max_length)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        enc = self.tokenizer(
            str(row["title"]), str(row["summary"]),
            truncation=True, max_length=self.max_length,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": int(self.label2id[str(row["label"])]),
            "title": str(row["title"]),
            "summary": str(row["summary"]),
            "true_label": str(row["label"]),
        }


def collate_batch(batch, pad_token_id: int):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, attention_mask, labels = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(b["attention_mask"] + [0] * pad)
        labels.append(b["labels"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "meta": batch,
    }

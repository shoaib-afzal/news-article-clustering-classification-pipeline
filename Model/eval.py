"""
Model/eval.py  (Stage 9: Evaluation helpers)
=============================================
Computes accuracy, per-class and macro precision/recall/F1, the
confusion matrix, most-confused class pairs, and inspected
misclassification examples for a fine-tuned checkpoint. Used for
validation during training (metrics only) and for the final held-out
test evaluation in test.py.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


@torch.no_grad()
def evaluate(model, loader, id2label: dict, max_errors: int = 30):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    errors = []
    for batch in loader:
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        for j, meta in enumerate(batch["meta"]):
            t, p = int(batch["labels"][j]), int(preds[j])
            y_true.append(t)
            y_pred.append(p)
            y_prob.append(probs[j])
            if t != p and len(errors) < max_errors:
                errors.append({
                    "title": meta["title"][:200],
                    "summary": meta["summary"][:300],
                    "true_label": id2label[t],
                    "predicted_label": id2label[p],
                    "confidence": round(float(probs[j][p]), 4),
                })
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    labels_sorted = sorted(id2label.keys())
    report = classification_report(y_true, y_pred, target_names=[id2label[i] for i in labels_sorted],
                                   labels=labels_sorted, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    confused = []
    for i in range(len(labels_sorted)):
        for j in range(len(labels_sorted)):
            if i != j and cm[i][j] > 0:
                confused.append({"true": id2label[i], "predicted_as": id2label[j], "count": int(cm[i][j])})
    confused.sort(key=lambda d: -d["count"])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4) if len(y_true) else 0.0,
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": {
            id2label[i]: {
                "precision": round(float(report[id2label[i]]["precision"]), 4),
                "recall": round(float(report[id2label[i]]["recall"]), 4),
                "f1": round(float(report[id2label[i]]["f1-score"]), 4),
                "support": int(report[id2label[i]]["support"]),
            } for i in labels_sorted
        },
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_labels": [id2label[i] for i in labels_sorted],
        "most_confused_pairs": confused[:15],
        "error_examples": errors,
        "n_evaluated": int(len(y_true)),
    }

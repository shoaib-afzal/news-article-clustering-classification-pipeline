"""
Model/test.py  (Stage 9: Final evaluation on the held-out test set)
====================================================================
Loads Model_Result/best_model.pt, evaluates on Train-Test_Data/test.csv
(never used in training or validation), and writes Model_Result/test.log
plus Model_Result/test_report.txt containing overall and per-class
metrics, the confusion matrix (text table), most-confused pairs,
inspected errors, training history, and embedded chart images
(confusion-matrix heatmap, per-class F1 bars, training curves) as
base64 PNGs inside the report -- no extra visual files are created.

Also provides predict_one(title, summary) for single-article
demonstration (predicted label, label id, confidence).

Run:  python Model/test.py        (or: python Model/main.py test)
"""

import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dataset import NewsTextDataset, collate_batch  # noqa: E402
from eval import evaluate  # noqa: E402
from model import MODEL_CONFIG, build_tokenizer, load_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "Model_Result"
TEST_CSV = ROOT / "Train-Test_Data" / "test.csv"
BEST_MODEL = RESULT_DIR / "best_model.pt"


def fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def visual_confusion(cm: np.ndarray, labels: list):
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.55), max(6, len(labels) * 0.5)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (held-out test set)")
    thresh = cm.max() / 2 if cm.size and cm.max() > 0 else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    return {
        "title": "Confusion matrix heatmap (test set)",
        "format": "png;base64",
        "image_png_base64": fig_b64(fig),
    }


def visual_per_class_f1(per_class: dict):
    labels = list(per_class.keys())
    f1s = [per_class[l]["f1"] * 100 for l in labels]
    order = np.argsort(f1s)
    fig, ax = plt.subplots(figsize=(9, max(4.0, len(labels) * 0.42)))
    bars = ax.barh([labels[i] for i in order], [f1s[i] for i in order], color="#4C72B0")
    ax.set_xlabel("F1-score (%)")
    ax.set_title("Per-class F1-score (test set)")
    for bar, v in zip(bars, [f1s[i] for i in order]):
        ax.text(v + 1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center")
    ax.set_xlim(0, 112)
    ax.grid(axis="x", alpha=0.3)
    return {"title": "Per-class F1-score (test set)", "format": "png;base64", "image_png_base64": fig_b64(fig)}


def visual_training_curves(history: list):
    if not history:
        return None
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", color="#C44E52", label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#C44E52")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], marker="s", color="#4C72B0", label="Val macro-F1")
    ax2.plot(epochs, [h["val_accuracy"] for h in history], marker="^", color="#55A868", label="Val accuracy")
    ax2.set_ylabel("Validation metric")
    ax1.set_title("Training curves: loss and validation metrics per epoch")
    ax1.grid(alpha=0.3)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="best")
    return {"title": "Training curves (train loss, val accuracy, val macro-F1)", "format": "png;base64", "image_png_base64": fig_b64(fig)}


def format_confusion_text(cm: list, labels: list) -> str:
    width = max(12, max(len(l) for l in labels) + 2)
    header = "true\\pred".ljust(width) + "".join(l[:width].rjust(width) for l in labels)
    lines = [header]
    for i, lab in enumerate(labels):
        lines.append(lab[:width].ljust(width) + "".join(str(cm[i][j]).rjust(width) for j in range(len(labels))))
    return "\n".join(lines)


def predict_one(title: str, summary: str, model=None, tokenizer=None, meta=None):
    """Single-article demonstration: returns label, id and confidence."""
    if model is None:
        model, meta = load_checkpoint(BEST_MODEL)
        tokenizer = build_tokenizer(meta["base_model"])
    max_len = int(meta.get("model_config", MODEL_CONFIG).get("max_length", 64))
    enc = tokenizer(str(title), str(summary), return_tensors="pt", truncation=True, max_length=max_len)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    pid = int(probs.argmax())
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    return {"predicted_label": id2label[pid], "predicted_label_id": pid, "confidence": round(float(probs[pid]), 4)}


def main():
    log_path = RESULT_DIR / "test.log"
    report_path = RESULT_DIR / "test_report.txt"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if log_path.exists():
        log_path.unlink()
    model, meta = load_checkpoint(BEST_MODEL)
    label2id = meta["label2id"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    tokenizer = build_tokenizer(meta["base_model"])
    max_len = int(meta.get("model_config", MODEL_CONFIG).get("max_length", 64))
    test_ds = NewsTextDataset(str(TEST_CSV), tokenizer, label2id, max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    loader = DataLoader(test_ds, batch_size=int(MODEL_CONFIG["batch_size"]), shuffle=False,
                        collate_fn=lambda b: collate_batch(b, pad_id))
    metrics = evaluate(model, loader, id2label)
    cm = np.array(metrics["confusion_matrix"])

    log("=" * 80)
    log("Final test evaluation (Stage 9) - held-out test set")
    log(f"best_model={BEST_MODEL} test_rows={len(test_ds)} evaluated={metrics['n_evaluated']}")
    log(f"accuracy={metrics['accuracy']} macro_precision={metrics['macro_precision']} "
        f"macro_recall={metrics['macro_recall']} macro_f1={metrics['macro_f1']} weighted_f1={metrics['weighted_f1']}")
    log(f"labels: {json.dumps(label2id)}")
    log("per-class metrics:")
    for lab, m in metrics["per_class"].items():
        log(f"  {lab}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} support={m['support']}")
    log("most confused pairs (true -> predicted_as):")
    for c in metrics["most_confused_pairs"]:
        log(f"  {c['true']} -> {c['predicted_as']}: {c['count']}")
    log(f"history={json.dumps(meta.get('history', []))}")
    log("TEST EVALUATION COMPLETE")

    lines = []
    lines.append("=" * 100)
    lines.append("NEWS CLASSIFICATION MODEL - FINAL TEST REPORT (Stage 9)")
    lines.append("=" * 100)
    lines.append(f"Best model file : {BEST_MODEL.name} (checkpoint epoch {meta.get('epoch')})")
    lines.append(f"Base model      : {meta['base_model']}  (MODEL_CONFIG in Model/model.py)")
    lines.append(f"Model config    : {json.dumps(meta.get('model_config', MODEL_CONFIG))}")
    lines.append(f"Test set        : {TEST_CSV} ({metrics['n_evaluated']} articles, held out from training/validation)")
    lines.append(f"Label mapping   : {json.dumps(label2id)}")
    lines.append("")
    lines.append("OVERALL METRICS (test set)")
    lines.append(f"  Accuracy       : {metrics['accuracy']:.4f}")
    lines.append(f"  Macro precision: {metrics['macro_precision']:.4f}")
    lines.append(f"  Macro recall   : {metrics['macro_recall']:.4f}")
    lines.append(f"  Macro F1       : {metrics['macro_f1']:.4f}")
    lines.append(f"  Weighted F1    : {metrics['weighted_f1']:.4f}")
    lines.append("")
    lines.append("PER-CLASS METRICS (test set)")
    lines.append(f"  {'label':<28} {'precision':>10} {'recall':>10} {'F1':>10} {'support':>10}")
    for lab, m in metrics["per_class"].items():
        lines.append(f"  {lab:<28} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {m['support']:>10}")
    lines.append("")
    lines.append("CONFUSION MATRIX (rows=true label, columns=predicted label)")
    lines.append(format_confusion_text(metrics["confusion_matrix"], metrics["confusion_labels"]))
    lines.append("")
    lines.append("MOST CONFUSED PAIRS")
    for c in metrics["most_confused_pairs"]:
        lines.append(f"  {c['true']} -> {c['predicted_as']}: {c['count']}")
    lines.append("")
    lines.append("TRAINING HISTORY (from best checkpoint metadata)")
    for h in meta.get("history", []):
        lines.append(f"  epoch {h['epoch']}: train_loss={h['train_loss']} train_acc={h['train_accuracy']} "
                     f"val_acc={h['val_accuracy']} val_macroF1={h['val_macro_f1']} ({h['epoch_seconds']}s)")
    lines.append("")
    lines.append("INSPECTED MISCLASSIFICATIONS (sample from test predictions)")
    for e in metrics["error_examples"]:
        lines.append(f"  true={e['true_label']!r} pred={e['predicted_label']!r} conf={e['confidence']}")
        lines.append(f"    title  : {e['title']}")
        lines.append(f"    summary: {e['summary']}")
    lines.append("")
    lines.append("ERROR ANALYSIS NOTES")
    lines.append("  - Confused pairs above are typically semantically adjacent clusters (label noise from")
    lines.append("    unsupervised cluster boundaries) or classes with small support; see per-class recall.")
    lines.append("  - Because training labels are LLM/keyword-labeled clusters derived from the same")
    lines.append("    title+summary embeddings, test performance measures consistency with the discovered")
    lines.append("    topic structure; absolute accuracy should be read together with cluster quality.")
    lines.append("")
    lines.append("EMBEDDED FIGURES (PNG images encoded as base64; decode to view - no extra files created)")
    visuals = [visual_confusion(cm, metrics["confusion_labels"]), visual_per_class_f1(metrics["per_class"])]
    curves = visual_training_curves(meta.get("history", []))
    if curves:
        visuals.append(curves)
    for v in visuals:
        lines.append("")
        lines.append(f"--- FIGURE: {v['title']} [{v['format']}] ---")
        lines.append(v["image_png_base64"])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[test] wrote {report_path} and {log_path}")
    print(f"[test] accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']}")


if __name__ == "__main__":
    main()

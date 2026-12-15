"""
Model/train.py  (Stage 8: Transformer fine-tuning)
===================================================
Fine-tunes DistilBERT (see model.py MODEL_CONFIG) on Train-Test_Data,
monitoring validation macro-F1 each epoch. Saves one checkpoint per
epoch to Model_Result/checkpoint/ckpkt_00N.pt, preserves the best
checkpoint as Model_Result/best_model.pt, writes Model_Result/train.log,
and stops early if validation F1 stops improving.

Run:  python Model/train.py        (or: python Model/main.py train)
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dataset import NewsTextDataset, build_label_maps, collate_batch  # noqa: E402
from eval import evaluate  # noqa: E402
from model import MODEL_CONFIG, build_model, build_tokenizer, save_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "Train-Test_Data" / "train.csv"
VAL_CSV = ROOT / "Train-Test_Data" / "val.csv"
RESULT_DIR = ROOT / "Model_Result"
CKPT_DIR = RESULT_DIR / "checkpoint"


def main():
    cfg = MODEL_CONFIG
    torch.manual_seed(int(cfg["seed"]))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULT_DIR / "train.log"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if log_path.exists():
        log_path.unlink()
    label2id, id2label = build_label_maps(str(TRAIN_CSV))
    tokenizer = build_tokenizer()
    train_ds = NewsTextDataset(str(TRAIN_CSV), tokenizer, label2id, cfg["max_length"])
    val_ds = NewsTextDataset(str(VAL_CSV), tokenizer, label2id, cfg["max_length"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collate = lambda b: collate_batch(b, pad_id)  # noqa: E731
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, collate_fn=collate, generator=g)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False, collate_fn=collate)

    model = build_model(len(label2id))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    total_steps = len(train_loader) * int(cfg["epochs_max"])
    warmup_steps = int(total_steps * float(cfg["warmup_ratio"]))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    log("=" * 80)
    log("Model training (Stage 8) - DistilBERT fine-tuning")
    log(f"config: {json.dumps(cfg, indent=2)}")
    log(f"labels ({len(label2id)}): {json.dumps(label2id)}")
    log(f"train rows={len(train_ds)} val rows={len(val_ds)} steps/epoch={len(train_loader)} total_steps={total_steps}")
    log(f"train_csv={TRAIN_CSV} val_csv={VAL_CSV}")
    log("=" * 80)

    meta_base = {
        "base_model": cfg["base_model"],
        "num_labels": len(label2id),
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "model_config": cfg,
    }
    history = []
    best_f1 = -1.0
    patience_left = int(cfg["early_stopping_patience_epochs"])

    for epoch in range(1, int(cfg["epochs_max"]) + 1):
        model.train()
        t0 = time.time()
        running_loss, correct, seen = 0.0, 0, 0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(out.loss)
            correct += int((out.logits.argmax(-1) == batch["labels"]).sum())
            seen += len(batch["labels"])
            if step % 100 == 0 or step == len(train_loader):
                log(f"epoch {epoch} step {step}/{len(train_loader)} loss={running_loss/step:.4f} "
                    f"train_acc={correct/max(seen,1):.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s")
        train_loss = running_loss / max(len(train_loader), 1)
        train_acc = correct / max(seen, 1)
        val_metrics = evaluate(model, val_loader, id2label)
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(float(train_acc), 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_seconds": round(time.time() - t0, 1),
        }
        history.append(entry)
        log(f"EPOCH {epoch} DONE train_loss={entry['train_loss']} train_acc={entry['train_accuracy']} "
            f"val_acc={entry['val_accuracy']} val_macroF1={entry['val_macro_f1']} ({entry['epoch_seconds']}s)")

        meta = dict(meta_base)
        meta["history"] = history
        meta["epoch"] = epoch
        ckpt_path = CKPT_DIR / f"ckpkt_{epoch:03d}.pt"
        save_checkpoint(ckpt_path, model, meta)
        log(f"saved checkpoint {ckpt_path}")

        if val_metrics["macro_f1"] > best_f1 + 1e-4:
            best_f1 = val_metrics["macro_f1"]
            patience_left = int(cfg["early_stopping_patience_epochs"])
            best_path = RESULT_DIR / "best_model.pt"
            save_checkpoint(best_path, model, meta)
            log(f"new best val_macroF1={best_f1:.4f} -> saved {best_path}")
        else:
            patience_left -= 1
            log(f"no improvement (best={best_f1:.4f}); patience left={patience_left}")
            if patience_left < 0:
                log("early stopping triggered")
                break

    log(f"TRAINING COMPLETE best_val_macro_f1={best_f1:.4f} epochs={len(history)}")
    log(f"history={json.dumps(history)}")
    print(f"[train] done. best val macro-F1={best_f1:.4f}; see {log_path} and {RESULT_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
